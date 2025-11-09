from pypdf import PdfReader
from dataclasses import dataclass
from typing import List, Dict
import os

@dataclass
class DocumentChunk:
    page: int
    text: str
    metadata: Dict

class PDFLoader:
    def __init__(self, path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.path = path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _extract_text(self) -> str:
        reader = PdfReader(self.path)
        pages = [p.extract_text() or '' for p in reader.pages]
        return '\n'.join(pages)

    def _chunk_text(self, text: str):
        chunks = []
        start = 0
        L = len(text)
        while start < L:
            end = min(L, start + self.chunk_size)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append((start, chunk))
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def load(self) -> List[dict]:
        text = self._extract_text()
        chunks = self._chunk_text(text)
        docs = []
        for i, (offset, chunk) in enumerate(chunks):
            docs.append({
                'page': None,
                'text': chunk,
                'metadata': {
                    'source': os.path.basename(self.path),
                    'chunk_index': i,
                    'char_offset': offset
                }
            })
        return docs
