# src/llm/llm_factory.py
"""
Create a small adapter that uses the official `ollama` Python client.
It exposes a callable object that returns the model text for a single prompt.
This is robust and uses the exact Ollama chat API (messages list).
"""

from typing import Any, Optional
from ..config import Settings
import os

# Try to import ollama.Client; raise helpful error if missing
try:
    from ollama import Client as OllamaClient  # type: ignore
except Exception as e:
    OllamaClient = None  # we check and raise a clear error below

class OllamaAdapter:
    def __init__(self, settings: Settings):
        if OllamaClient is None:
            raise ImportError(
                "The `ollama` python package is required. Install it in your venv: pip install ollama"
            )
        # determine host/base URL - ollama.Client wants `host` (no trailing /api)
        base = settings.OLLAMA_BASE_URL or None
        # Accept either 'https://ollama.com/api' or 'http://localhost:11434/api' values.
        # Ollama Client expects host without trailing '/api', so strip if provided.
        if base and base.endswith("/api"):
            host = base[:-4]
        else:
            host = base

        # For cloud you can provide API key via headers or env var by default Ollama client checks env.
        headers = None
        if getattr(settings, "OLLAMA_API_KEY", None):
            headers = {"Authorization": f"Bearer {settings.OLLAMA_API_KEY}"}

        # instantiate client
        # Ollama Client signature: Client(host='http://localhost:11434', headers={...})
        # If host is None it defaults to localhost
        self.client = OllamaClient(host=host, headers=headers) if host or headers else OllamaClient()

        self.model = settings.OLLAMA_MODEL

    def __call__(self, prompt: str) -> str:
        """
        Send a single-user message to Ollama chat endpoint and return the assistant text.
        Uses non-streaming response (simpler).
        """
        # Ollama chat expects messages list of dicts: {'role':'user','content':...}
        messages = [{"role": "user", "content": prompt}]
        # call client.chat (it returns a dict or object; handle common return shapes)
        resp = self.client.chat(model=self.model, messages=messages, stream=False)
        # The client may return a generator if stream=True; with stream=False it returns a response
        # The response shape is usually a dict containing 'choices' or 'message' fields or nested structure.
        # Attempt to extract text in a few safe ways:
        try:
            # if resp is string-like
            if isinstance(resp, str):
                return resp
            # if resp is dict-like
            if isinstance(resp, dict):
                # Check common shapes
                if "message" in resp and isinstance(resp["message"], dict):
                    return resp["message"].get("content") or str(resp["message"])
                if "choices" in resp and isinstance(resp["choices"], list) and resp["choices"]:
                    c0 = resp["choices"][0]
                    if isinstance(c0, dict):
                        return c0.get("message", {}).get("content") or c0.get("text") or str(c0)
                # fallback to converting response to string
                return str(resp)
            # if it's an object (e.g. Pydantic), try common attributes
            if hasattr(resp, "message"):
                try:
                    return getattr(resp.message, "content", str(resp.message))
                except Exception:
                    pass
            # last resort
            return str(resp)
        except Exception as e:
            raise RuntimeError(f"Ollama client returned an unexpected response format: {e}") from e


def create_chat_llm(settings: Settings) -> OllamaAdapter:
    """
    Factory returning a simple callable object that takes a prompt string and returns text.
    """
    if settings.OLLAMA_BASE_URL is None and settings.OLLAMA_API_KEY is None:
        # no cloud credentials and no base URL — client will assume local Ollama
        # that's okay; OllamaAdapter will handle defaults via ollama.Client
        pass

    return OllamaAdapter(settings)
