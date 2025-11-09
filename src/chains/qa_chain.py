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

    def _build_prompt(self, context: str, question: str) -> str:
        return PROMPT_TEMPLATE.format(context=context, question=question)

    def _call_llm_flex(self, llm: Any, prompt: str) -> str:
        # Try to call as callable (our LMStudioAdapter implements __call__)
        if hasattr(llm, '__call__'):
            try:
                resp = llm(prompt)
                if isinstance(resp, str):
                    return resp
                if isinstance(resp, dict):
                    # try common keys
                    for k in ('text','result','answer'):
                        if k in resp:
                            return resp[k]
                    return str(resp)
            except Exception:
                pass
        raise RuntimeError('Unable to call the LLM: no supported method found (expected __call__)')

    def run(self, question: str) -> dict:
        if self.retriever is None:
            raise ValueError('Retriever not set for QAChainFallback')
        docs = self.retriever.get_relevant_documents(question)
        pieces: List[str] = []
        for d in docs:
            if hasattr(d, 'page_content'):
                pieces.append(d.page_content)
            elif isinstance(d, dict) and 'page_content' in d:
                pieces.append(d['page_content'])
            elif isinstance(d, dict) and 'text' in d:
                pieces.append(d['text'])
            else:
                pieces.append(str(getattr(d, 'text', getattr(d, 'page_content', d))))
        context = '\n\n---\n\n'.join(pieces)
        prompt = self._build_prompt(context=context, question=question)
        llm = create_chat_llm(self.settings)
        answer = self._call_llm_flex(llm, prompt)
        return {'result': answer, 'source_documents': docs}

def create_qa_chain(settings=None, retriever=None):
    return QAChainFallback(settings=settings, retriever=retriever)
