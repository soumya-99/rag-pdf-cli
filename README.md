# rag-pdf-cli-lmstudio

Terminal RAG app to chat with PDFs using a local LMStudio endpoint.

## Quick Start

1. `python -m venv .venv`
2. `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\activate` (Windows)
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and set `LMSTUDIO_API_URL` (and `LMSTUDIO_API_KEY` if needed)

## 🖥️ TUI (Terminal User Interface)

Launch the full interactive TUI — no flags needed:

```bash
py -m src --tui
```

or simply:

```bash
py -m src
```

### Features

- **Sidebar** — Browse and select ingested document workspaces
- **Chat tab** — Ask questions with a thinking animation and source citations
- **Config tab** — View current settings at a glance
- **Audit Log tab** — Review past Q&A history
- **Modals** — Ingest PDFs, edit settings, and delete stores inline

### Keyboard Shortcuts

| Key | Action |
|-------------|----------------------|
| `Ctrl+N` | Ingest a new PDF |
| `Ctrl+S` | Open settings |
| `Ctrl+D` | Delete selected store |
| `Ctrl+R` | Refresh workspace list |
| `Ctrl+L` | Clear chat history |
| `Ctrl+A` | About / help |
| `Ctrl+Q` | Quit |

## 📟 CLI Mode

You can still use the original CLI for scripting:

```bash
# Ingest a PDF
py -m src --ingest path/to/book.pdf --store-name my_book

# Chat with an ingested store
py -m src --chat --store-name my_book
```

## LMStudio Endpoint Compatibility

This project calls the configured `LMSTUDIO_API_URL` with a JSON payload containing `messages`.
The adapter is flexible and will try to extract text from common response shapes (`choices[0].message.content`, `output`, or `text`).
If your LMStudio serving uses a different shape, update `src/llm/llm_factory.py` accordingly.
