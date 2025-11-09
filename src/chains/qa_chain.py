# src/chains/qa_chain.py
"""
Version-tolerant QA chain that does NOT rely on langchain.chains.
It:
  - uses a retriever to fetch relevant documents,
  - constructs a strict prompt (only answer from context),
  - calls the LLM in a best-effort way (generate -> __call__ -> predict),
  - returns a dict similar to RetrievalQA's outputs.
"""

from typing import Any, List
from ..llm.llm_factory import create_chat_llm
from ..config import load_settings

PROMPT_TEMPLATE = (
    "You are a helpful assistant. Use ONLY the provided context to answer the user. "
    "If the answer cannot be found in the context, reply: \"I don't know based on the provided document.\""
    "\n\nContext:\n{context}\n\nQuestion: {question}"
)

class QAChainFallback:
    def __init__(self, settings=None, retriever=None):
        self.settings = settings or load_settings()
        self.retriever = retriever
        # Do not instantiate LLM here, we'll create per-call to pick up runtime settings
        # (headers, base_url) changes in env if user edits .env between calls.

    def _build_prompt(self, context: str, question: str) -> str:
        return PROMPT_TEMPLATE.format(context=context, question=question)

    def _call_llm_flex(self, llm: Any, prompt: str) -> str:
        """
        Try multiple calling conventions to be compatible with various LLM wrappers:
          1) llm.generate([prompt]) -> extract .generations[0][0].text (LangChain style)
          2) llm.__call__(prompt) -> return value might be str or dict-like
          3) llm.predict(prompt)
        """
        # 1) try generate
        if hasattr(llm, "generate"):
            try:
                # some wrappers expect a list of prompts
                out = llm.generate([prompt])
                # attempt to extract generated text using common LangChain structure
                # out.generations -> List[List[Generation]]
                gens = getattr(out, "generations", None)
                if gens:
                    # try gens[0][0].text
                    try:
                        return gens[0][0].text  # type: ignore
                    except Exception:
                        # fallback: convert first generation to string
                        return str(gens[0][0])
                # fallback to str(out)
                return str(out)
            except Exception:
                # continue to next method
                pass

        # 2) try direct call
        if hasattr(llm, "__call__"):
            try:
                resp = llm(prompt)
                # If it returns a string: done
                if isinstance(resp, str):
                    return resp
                # If it's a dict-like: search for likely fields
                if isinstance(resp, dict):
                    for k in ("content", "text", "answer", "result"):
                        if k in resp:
                            return resp[k]
                    # maybe nested
                    if "choices" in resp and isinstance(resp["choices"], list):
                        # e.g. OpenAI-like response
                        c0 = resp["choices"][0]
                        if isinstance(c0, dict):
                            return c0.get("text") or c0.get("message", {}).get("content", "")
                    return str(resp)
                # Fallback to string
                return str(resp)
            except Exception:
                pass

        # 3) try predict
        if hasattr(llm, "predict"):
            try:
                return llm.predict(prompt)
            except Exception:
                pass

        raise RuntimeError("Unable to call the LLM: no supported method found (generate/__call__/predict failed).")

    def run(self, question: str) -> dict:
        """
        Retrieve docs, call LLM, and return a dict:
          { 'result': answer_text, 'source_documents': [doc1, doc2, ...] }
        The source documents are the raw objects returned by the retriever (must have .page_content / .metadata or similar).
        """
        if self.retriever is None:
            raise ValueError("Retriever not set for QAChainFallback")

        # 1) get documents
        docs = self.retriever.get_relevant_documents(question)

        # 2) create context (concatenate top docs)
        # Limit total context: join safely
        pieces: List[str] = []
        for d in docs:
            if hasattr(d, "page_content"):
                pieces.append(d.page_content)
            elif isinstance(d, dict) and "page_content" in d:
                pieces.append(d["page_content"])
            elif isinstance(d, dict) and "text" in d:
                pieces.append(d["text"])
            else:
                # try metadata/text fallback
                pieces.append(str(getattr(d, "text", getattr(d, "page_content", d))))

        context = "\\n\\n---\\n\\n".join(pieces)

        prompt = self._build_prompt(context=context, question=question)

        # 3) instantiate LLM and call in flexible ways
        llm = create_chat_llm(self.settings)

        answer = self._call_llm_flex(llm, prompt)

        return {"result": answer, "source_documents": docs}


def create_qa_chain(settings=None, retriever=None):
    """
    Factory convenience to match previous usage in main.py:
      create_qa_chain(settings, retriever=retriever)
    Returns an object with .run(question=...) method.
    """
    return QAChainFallback(settings=settings, retriever=retriever)
