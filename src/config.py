from dataclasses import dataclass
from dotenv import load_dotenv
import os

load_dotenv()

@dataclass
class Settings:
    LMSTUDIO_API_URL: str | None = os.getenv('LMSTUDIO_API_URL')
    LMSTUDIO_API_KEY: str | None = os.getenv('LMSTUDIO_API_KEY')
    CHUNK_SIZE: int = int(os.getenv('CHUNK_SIZE', '1000'))
    CHUNK_OVERLAP: int = int(os.getenv('CHUNK_OVERLAP', '200'))
    VECTOR_STORE_DIR: str = os.getenv('VECTOR_STORE_DIR', './data/vectorstores')
    RETRIEVER_K: int = int(os.getenv('RETRIEVER_K', '4'))
    EMBEDDING_MODEL: str = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')

def load_settings() -> Settings:
    return Settings()
