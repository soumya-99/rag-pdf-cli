import os, json
import faiss, numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class SimpleDoc:
    page_content: str
    metadata: Dict

class SimpleRetriever:
    def __init__(self, store: 'SimpleFAISSStore', k: int = 4):
        self.store = store
        self.k = k
    def get_relevant_documents(self, query: str):
        return self.store.search(query, k=self.k)

class SimpleFAISSStore:
    def __init__(self, embeddings, index: Optional[faiss.Index] = None, metadatas: Optional[List[Dict]] = None, texts: Optional[List[str]] = None):
        self.embeddings = embeddings
        self.index = index
        self.metadatas = metadatas or []
        self.texts = texts or []

    @classmethod
    def create_from_documents(cls, embeddings, docs: List[Dict], use_cosine: bool = True):
        texts = [d['text'] for d in docs]
        metadatas = [d.get('metadata', {}) for d in docs]
        embs = embeddings.embed_documents(texts)
        arr = np.array(embs, dtype='float32')
        if use_cosine:
            faiss.normalize_L2(arr)
        dim = arr.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(arr)
        return cls(embeddings=embeddings, index=index, metadatas=metadatas, texts=texts)

    def as_retriever(self, search_kwargs=None):
        k = 4
        if search_kwargs and 'k' in search_kwargs:
            try:
                k = int(search_kwargs['k'])
            except Exception:
                pass
        return SimpleRetriever(self, k=k)

    def _ensure_index(self):
        if self.index is None:
            raise RuntimeError('FAISS index not initialized')

    def search(self, query: str, k: int = 4):
        self._ensure_index()
        q_emb = self.embeddings.embed_query(query)
        arr = np.array([q_emb], dtype='float32')
        try:
            if arr.shape[1] == self.index.d:
                faiss.normalize_L2(arr)
        except Exception:
            pass
        D, I = self.index.search(arr, k)
        idxs = I[0].tolist()
        docs = []
        for idx in idxs:
            if idx < 0 or idx >= len(self.texts):
                continue
            docs.append(SimpleDoc(page_content=self.texts[idx], metadata=self.metadatas[idx]))
        return docs

    def save(self, base_dir: str, store_name: str):
        path = os.path.join(base_dir, store_name)
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, 'index.faiss'))
        with open(os.path.join(path, 'metadatas.jsonl'), 'w', encoding='utf8') as f:
            for m in self.metadatas:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')
        with open(os.path.join(path, 'texts.jsonl'), 'w', encoding='utf8') as f:
            for t in self.texts:
                f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')

    @classmethod
    def load(cls, embeddings, base_dir: str, store_name: str):
        path = os.path.join(base_dir, store_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f'Store directory not found: {path}')
        index = faiss.read_index(os.path.join(path, 'index.faiss'))
        metadatas = []
        with open(os.path.join(path, 'metadatas.jsonl'), 'r', encoding='utf8') as f:
            for line in f:
                if line.strip():
                    metadatas.append(json.loads(line))
        texts = []
        with open(os.path.join(path, 'texts.jsonl'), 'r', encoding='utf8') as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)['text'])
        return cls(embeddings=embeddings, index=index, metadatas=metadatas, texts=texts)

class VectorStoreFactory:
    def __init__(self, settings: Any, embeddings: Any):
        self.settings = settings
        self.embeddings = embeddings
        os.makedirs(self.settings.VECTOR_STORE_DIR, exist_ok=True)
    def store_path(self, store_name: str) -> str:
        return os.path.join(self.settings.VECTOR_STORE_DIR, store_name)
    def exists(self, store_name: str) -> bool:
        return os.path.exists(self.store_path(store_name))
    def create_from_documents(self, docs, store_name: str):
        return SimpleFAISSStore.create_from_documents(self.embeddings, docs)
    def save(self, vs, store_name: str):
        vs.save(self.settings.VECTOR_STORE_DIR, store_name)
    def load(self, store_name: str):
        return SimpleFAISSStore.load(self.embeddings, self.settings.VECTOR_STORE_DIR, store_name)
