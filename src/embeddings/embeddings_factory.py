# src/embeddings/embeddings_factory.py
from typing import Sequence
from ..config import Settings

# Try preferred LangChain embedding class first (works on some langchain versions)
try:
    # modern path may expose HuggingFaceEmbeddings here
    from langchain.embeddings import HuggingFaceEmbeddings  # type: ignore
    _LC_HF_AVAILABLE = True
except Exception:
    _LC_HF_AVAILABLE = False

# Fallback: local wrapper using sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    SentenceTransformer = None  # we'll check later

class SentenceTransformersWrapper:
    """
    Minimal wrapper that exposes the same two methods LangChain expects:
      - embed_documents(list[str]) -> list[list[float]]
      - embed_query(str) -> list[float]
    Uses sentence-transformers under the hood.
    """
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required for the local embeddings fallback. "
                "Install it in your venv: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        embs = self.model.encode(list(texts), show_progress_bar=False, convert_to_numpy=True)
        # convert to python lists of floats (LangChain expects plain lists)
        return [emb.tolist() for emb in embs]

    def embed_query(self, text: str) -> list[float]:
        emb = self.model.encode(text, show_progress_bar=False, convert_to_numpy=True)
        return emb.tolist()

def create_embeddings(settings: Settings):
    """
    Create embeddings object.
    Priority:
      1) Use LangChain's HuggingFaceEmbeddings if available (keeps native integration).
      2) Otherwise use a local sentence-transformers wrapper.
    """
    # If user explicitly requested an OpenAI embedding model name, user probably meant a cloud provider.
    # But you told me you don't want OpenAI; default to local HF-based embeddings.
    model_name = getattr(settings, "EMBEDDING_MODEL", None) or "all-mpnet-base-v2"

    if _LC_HF_AVAILABLE:
        try:
            # Some versions accept model_name argument; others accept different keys.
            return HuggingFaceEmbeddings(model_name=model_name)
        except Exception:
            # If the LC wrapper couldn't be instantiated for any reason, fall back
            pass

    # Fallback to local wrapper
    return SentenceTransformersWrapper(model_name=model_name)
