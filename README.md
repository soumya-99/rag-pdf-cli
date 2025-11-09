        # rag-pdf-cli-lmstudio

Terminal RAG app to chat with PDFs using a local LMStudio endpoint.

Quick start:

1. python -m venv .venv
2. source .venv/bin/activate  # or Windows equivalent
3. pip install -r requirements.txt
4. copy .env.example to .env and set LMSTUDIO_API_URL (and LMSTUDIO_API_KEY if needed)
5. python -m src --ingest path/to/book.pdf --store-name my_book
6. python -m src --chat --store-name my_book

LMStudio endpoint compatibility:
This project calls the configured LMSTUDIO_API_URL with a JSON payload containing `messages`.
The adapter is flexible and will try to extract text from common response shapes (choices[0].message.content, output, or text).
If your LMStudio serving uses a different shape, update src/llm/llm_factory.py accordingly.
