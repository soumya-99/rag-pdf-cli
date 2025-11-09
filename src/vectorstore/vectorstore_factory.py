# src/vectorstore/vectorstore_factory.py
"""
Pure-FAISS vectorstore implementation with minimal Document objects and a Retriever.
Does NOT depend on LangChain's FAISS wrapper or langchain.docstore.
Persists:
  - faiss index -> index.faiss
  - metadata list -> metadatas.jsonl  (one JSON per line)
  - texts list -> texts.jsonl        (one JSON per line)
"""

from __future__ import annotations
import os
import json
import faiss
import numpy as np
from typing import Any, List, Dict, Optional
from dataclasses import dataclass, asdict

# Small local Document-like object used across the project
@dataclass
class SimpleDoc:
    page_content: str
    metadata: Dict[str, Any]


class SimpleRetriever:
    def __init__(self, store: "SimpleFAISSStore", k: int = 4):
        self.store = store
        self.k = k

    def get_relevant_documents(self, query: str) -> List[SimpleDoc]:
        """
        Return top-k SimpleDoc for the query.
        """
        return self.store.search(query, k=self.k)


class SimpleFAISSStore:
    def __init__(self, embeddings, index: Optional[faiss.Index] = None,
                 metadatas: Optional[List[Dict]] = None,
                 texts: Optional[List[str]] = None):
        """
        embeddings: object exposing embed_documents(list[str]) -> list[list[float]]
                    and embed_query(str) -> list[float]
        index: a faiss.Index (or None)
        metadatas: list of metadata dicts (same length as index.ntotal)
        texts: list of original chunk texts (same length as index.ntotal)
        """
        self.embeddings = embeddings
        self.index = index
        self.metadatas = metadatas or []
        self.texts = texts or []

    @classmethod
    def create_from_documents(cls, embeddings, docs: List[Dict], use_cosine: bool = True):
        """
        docs: list of {'text': str, 'metadata': {...}}
        This builds embeddings for all docs and constructs a FAISS index.
        """
        texts = [d["text"] for d in docs]
        metadatas = [d.get("metadata", {}) for d in docs]

        # compute embeddings in one batch (if memory allows)
        embs = embeddings.embed_documents(texts)
        arr = np.array(embs, dtype="float32")

        if use_cosine:
            # L2-normalize for cosine similarity with inner product
            faiss.normalize_L2(arr)

        dim = arr.shape[1]
        # Use IndexFlatIP (inner product) on normalized vectors for cosine similarity
        index = faiss.IndexFlatIP(dim)
        index.add(arr)

        return cls(embeddings=embeddings, index=index, metadatas=metadatas, texts=texts)

    def as_retriever(self, search_kwargs: Optional[Dict] = None):
        k = 4
        if search_kwargs and "k" in search_kwargs:
            try:
                k = int(search_kwargs["k"])
            except Exception:
                pass
        return SimpleRetriever(self, k=k)

    def _ensure_index(self):
        if self.index is None:
            raise RuntimeError("FAISS index is not initialized. Did you create or load it?")

    def search(self, query: str, k: int = 4) -> List[SimpleDoc]:
        """
        Search top-k documents for the query and return SimpleDoc objects (page_content + metadata).
        """
        self._ensure_index()
        q_emb = self.embeddings.embed_query(query)
        arr = np.array([q_emb], dtype="float32")
        # if index was normalized for cosine similarity, ensure query is normalized too
        try:
            # check dimension
            if arr.shape[1] == self.index.d:
                faiss.normalize_L2(arr)
        except Exception:
            # safe fallback: ignore normalization if something unexpected occurs
            pass

        D, I = self.index.search(arr, k)
        idxs = I[0].tolist()
        docs: List[SimpleDoc] = []
        for idx in idxs:
            if idx < 0 or idx >= len(self.texts):
                continue
            docs.append(SimpleDoc(page_content=self.texts[idx], metadata=self.metadatas[idx]))
        return docs

    # Persistence helpers
    def _store_dir(self, base_dir: str, store_name: str) -> str:
        return os.path.join(base_dir, store_name)

    def save(self, base_dir: str, store_name: str):
        """
        Persist the FAISS index and metadata/texts to the store folder.
        """
        path = self._store_dir(base_dir, store_name)
        os.makedirs(path, exist_ok=True)

        # index
        index_path = os.path.join(path, "index.faiss")
        try:
            faiss.write_index(self.index, index_path)
        except Exception as e:
            raise RuntimeError(f"Failed to write faiss index to {index_path}: {e}") from e

        # metadatas: one JSON object per line to avoid memory issues on load
        meta_path = os.path.join(path, "metadatas.jsonl")
        with open(meta_path, "w", encoding="utf8") as f:
            for m in self.metadatas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

        # texts: store chunk texts similarly
        texts_path = os.path.join(path, "texts.jsonl")
        with open(texts_path, "w", encoding="utf8") as f:
            for t in self.texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, embeddings, base_dir: str, store_name: str) -> "SimpleFAISSStore":
        path = os.path.join(base_dir, store_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Store directory not found: {path}")

        index_path = os.path.join(path, "index.faiss")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")

        # read index
        index = faiss.read_index(index_path)

        # read metadatas
        meta_path = os.path.join(path, "metadatas.jsonl")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadatas file not found at {meta_path}")
        metadatas = []
        with open(meta_path, "r", encoding="utf8") as f:
            for line in f:
                if line.strip():
                    metadatas.append(json.loads(line))

        # read texts
        texts_path = os.path.join(path, "texts.jsonl")
        if not os.path.exists(texts_path):
            raise FileNotFoundError(f"Texts file not found at {texts_path}")
        texts = []
        with open(texts_path, "r", encoding="utf8") as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)["text"])

        if len(metadatas) != len(texts):
            raise RuntimeError("Loaded metadatas and texts length mismatch.")

        return cls(embeddings=embeddings, index=index, metadatas=metadatas, texts=texts)


# High-level factory object used by the rest of the app (keeps API compatibility)
class VectorStoreFactory:
    def __init__(self, settings: Any, embeddings: Any):
        self.settings = settings
        self.embeddings = embeddings
        os.makedirs(self.settings.VECTOR_STORE_DIR, exist_ok=True)

    def store_path(self, store_name: str) -> str:
        return os.path.join(self.settings.VECTOR_STORE_DIR, store_name)

    def exists(self, store_name: str) -> bool:
        return os.path.exists(self.store_path(store_name))

    def create_from_documents(self, docs: List[dict], store_name: str):
        """
        Build and return a SimpleFAISSStore instance using provided docs list.
        """
        return SimpleFAISSStore.create_from_documents(self.embeddings, docs)

    def save(self, vs: SimpleFAISSStore, store_name: str):
        vs.save(self.settings.VECTOR_STORE_DIR, store_name)

    def load(self, store_name: str) -> SimpleFAISSStore:
        return SimpleFAISSStore.load(self.embeddings, self.settings.VECTOR_STORE_DIR, store_name)
