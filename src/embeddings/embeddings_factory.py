from ..config import Settings
try:
    from langchain.embeddings import HuggingFaceEmbeddings  # type: ignore
    _LC_HF_AVAILABLE = True
except Exception:
    _LC_HF_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

class SentenceTransformersWrapper:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required. pip install sentence-transformers")
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        embs = self.model.encode(list(texts), show_progress_bar=False, convert_to_numpy=True)
        return [e.tolist() for e in embs]

    def embed_query(self, text):
        emb = self.model.encode(text, show_progress_bar=False, convert_to_numpy=True)
        return emb.tolist()

def create_embeddings(settings: Settings):
    model_name = getattr(settings, 'EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
    if _LC_HF_AVAILABLE:
        try:
            return HuggingFaceEmbeddings(model_name=model_name)
        except Exception:
            pass
    return SentenceTransformersWrapper(model_name=model_name)
