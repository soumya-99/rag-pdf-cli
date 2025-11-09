        # rag-pdf-cli (Ollama)

Terminal RAG app to chat with PDF contents using Ollama cloud/local models via LangChain.

Quick start:

1. python -m venv .venv
2. source .venv/bin/activate  # or Windows equivalent
3. pip install -r requirements.txt
4. copy .env.example to .env and set OLLAMA_API_KEY and OLLAMA_MODEL
5. python -m src --ingest path/to/book.pdf --store-name my_book
6. python -m src --chat --store-name my_book

Note: This uses LangChain's Ollama integration. For Ollama Cloud, set OLLAMA_BASE_URL to https://api.ollama.com and provide a valid OLLAMA_API_KEY. For local Ollama, omit OLLAMA_BASE_URL and ensure Ollama is running (default localhost:11434).
