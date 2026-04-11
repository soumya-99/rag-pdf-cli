"""
RAG PDF CLI — Textual TUI Application
A full-featured Terminal User Interface for chatting with PDFs via local LLMs.
"""

from __future__ import annotations

import os
import sys
import time
import json
import threading
from pathlib import Path
from typing import Optional

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import (
    Container,
    Horizontal,
    Vertical,
    VerticalScroll,
    ScrollableContainer,
)
from textual.css.query import NoMatches
from textual.reactive import reactive
from textual.widgets import (
    Header,
    Footer,
    Static,
    Input,
    Button,
    Label,
    ListView,
    ListItem,
    DirectoryTree,
    LoadingIndicator,
    ProgressBar,
    Markdown,
    Select,
    RichLog,
    Rule,
    TabbedContent,
    TabPane,
)
from textual.screen import ModalScreen
from textual.timer import Timer
from rich.text import Text
from rich.panel import Panel
from rich.table import Table
from rich.syntax import Syntax

# ── project imports (lazy, so TUI can load even if deps are missing) ──────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def _load_project_modules():
    """Lazy loader so the TUI can draw its splash even if heavy deps take time."""
    from src.config import Settings, load_settings
    from src.loaders.pdf_loader import PDFLoader
    from src.embeddings.embeddings_factory import create_embeddings
    from src.vectorstore.vectorstore_factory import VectorStoreFactory
    from src.retriever.retriever_factory import RetrieverFactory
    from src.chains.qa_chain import create_qa_chain

    return {
        "Settings": Settings,
        "load_settings": load_settings,
        "PDFLoader": PDFLoader,
        "create_embeddings": create_embeddings,
        "VectorStoreFactory": VectorStoreFactory,
        "RetrieverFactory": RetrieverFactory,
        "create_qa_chain": create_qa_chain,
    }


# ── Constants ─────────────────────────────────────────────────────────────────
APP_TITLE = "RAG PDF CLI"
APP_SUBTITLE = "Chat with your PDFs using local LLMs"
LOGO = r"""
  ╦═╗ ╔═╗ ╔═╗    ╔═╗ ╔╦╗ ╔═╗
  ╠╦╝ ╠═╣ ║ ╦    ╠═╝  ║║ ╠╣
  ╩╚═ ╩ ╩ ╚═╝    ╩   ═╩╝ ╩
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  TCSS  (Textual CSS)
# ═══════════════════════════════════════════════════════════════════════════════
APP_CSS = """
/* ── Global ───────────────────────────────────────────────────────────────── */
Screen {
    background: $surface;
}

Header {
    dock: top;
    background: $boost;
    color: $text;
}
Footer {
    dock: bottom;
}

/* ── Splash ───────────────────────────────────────────────────────────────── */
#splash-screen {
    layout: vertical;
    align: center middle;
    width: 100%;
    height: 100%;
    background: $surface;
}
#splash-logo {
    text-align: center;
    color: $success;
    text-style: bold;
    width: 100%;
    content-align: center middle;
    padding: 1 0;
}
#splash-title {
    text-align: center;
    color: $text;
    text-style: bold;
    width: 100%;
    content-align: center middle;
}
#splash-subtitle {
    text-align: center;
    color: $text-muted;
    width: 100%;
    content-align: center middle;
    margin-bottom: 1;
}
#splash-status {
    text-align: center;
    color: $warning;
    width: 100%;
    content-align: center middle;
    margin-top: 1;
}
#splash-progress {
    width: 40;
    margin: 1 0;
    align: center middle;
    content-align: center middle;
}

/* ── Main layout ──────────────────────────────────────────────────────────── */
#main-container {
    layout: horizontal;
    width: 100%;
    height: 100%;
}

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
#sidebar {
    width: 32;
    background: $panel;
    border-right: thick $accent;
    padding: 0;
}
#sidebar-title {
    width: 100%;
    text-align: center;
    color: $success;
    text-style: bold;
    padding: 1 0;
    background: $boost;
}
#store-list {
    height: auto;
    max-height: 60%;
    padding: 0 1;
}
#store-list ListItem {
    padding: 0 1;
    height: 3;
}
#store-list ListItem:hover {
    background: $accent 30%;
}
#store-list ListItem.-selected {
    background: $accent 50%;
}
#sidebar-actions {
    padding: 1;
    height: auto;
    align: center middle;
}
#sidebar-actions Button {
    width: 100%;
    margin: 1 0 0 0;
}
#sidebar-info {
    padding: 1;
    height: auto;
    border-top: heavy $surface-lighten-2;
}
#sidebar-info-label {
    color: $text-muted;
    text-style: italic;
}

/* ── Content area ─────────────────────────────────────────────────────────── */
#content-area {
    width: 1fr;
    height: 100%;
}

/* ── Chat panel ───────────────────────────────────────────────────────────── */
#chat-panel {
    height: 1fr;
    width: 100%;
    border: none;
    padding: 0;
}
#chat-header {
    height: 3;
    background: $boost;
    padding: 0 2;
    content-align: left middle;
}
#chat-header-text {
    color: $text;
    text-style: bold;
}
#chat-messages {
    height: 1fr;
    padding: 1 2;
    background: $surface;
    scrollbar-size: 1 1;
}
.chat-message-user {
    margin: 1 0 1 8;
    padding: 1 2;
    background: $primary 25%;
    border: round $primary;
    text-align: left;
}
.chat-message-user .msg-role {
    color: $primary-lighten-2;
    text-style: bold;
}
.chat-message-ai {
    margin: 1 8 1 0;
    padding: 1 2;
    background: $success 10%;
    border: round $success 50%;
    text-align: left;
}
.chat-message-ai .msg-role {
    color: $success-lighten-2;
    text-style: bold;
}
.chat-message-system {
    margin: 1 4;
    padding: 1 2;
    text-align: center;
    color: $text-muted;
    text-style: italic;
}
.chat-message-error {
    margin: 1 4;
    padding: 1 2;
    background: $error 15%;
    border: round $error;
    color: $error;
}
.msg-sources {
    color: $text-muted;
    text-style: italic;
    margin-top: 1;
}

/* ── Input bar ────────────────────────────────────────────────────────────── */
#input-bar {
    dock: bottom;
    height: auto;
    padding: 1 2;
    background: $panel;
    border-top: thick $accent;
}
#input-bar Horizontal {
    height: auto;
}
#chat-input {
    width: 1fr;
}
#send-btn {
    width: 12;
    margin-left: 1;
    min-width: 10;
}

/* ── Welcome pane ─────────────────────────────────────────────────────────── */
#welcome-pane {
    align: center middle;
    width: 100%;
    height: 100%;
    padding: 2 4;
}
#welcome-content {
    width: 80;
    height: auto;
    padding: 2 4;
    background: $panel;
    border: round $success 50%;
    text-align: center;
}
#welcome-logo {
    color: $success;
    text-style: bold;
    text-align: center;
    width: 100%;
    content-align: center middle;
}
#welcome-desc {
    color: $text;
    text-align: center;
    width: 100%;
    content-align: center middle;
    margin: 1 0;
}
#welcome-hint {
    color: $text-muted;
    text-style: italic;
    text-align: center;
    width: 100%;
    content-align: center middle;
}

/* ── Settings / Config tab ────────────────────────────────────────────────── */
#config-panel {
    padding: 2;
    height: 1fr;
    width: 100%;
}
.config-row {
    layout: horizontal;
    height: 3;
    margin: 0 0 1 0;
}
.config-label {
    width: 25;
    padding: 1 1;
    color: $text;
    text-style: bold;
}
.config-value {
    width: 1fr;
    padding: 1 1;
    color: $success;
}

/* ── Ingest modal ─────────────────────────────────────────────────────────── */
IngestModal {
    align: center middle;
}
#ingest-dialog {
    width: 70;
    height: auto;
    max-height: 80%;
    background: $surface;
    border: round $accent;
    padding: 2;
}
#ingest-dialog Label {
    margin: 1 0 0 0;
}
#ingest-dialog Input {
    margin: 0 0 1 0;
}
#ingest-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: center middle;
    margin-top: 1;
}
#ingest-dialog .btn-row Button {
    margin: 0 1;
}

/* ── Settings modal ───────────────────────────────────────────────────────── */
SettingsModal {
    align: center middle;
}
#settings-dialog {
    width: 75;
    height: auto;
    max-height: 85%;
    background: $surface;
    border: round $accent;
    padding: 2;
}
#settings-dialog Label {
    margin: 1 0 0 0;
}
#settings-dialog Input {
    margin: 0 0 1 0;
}
#settings-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: center middle;
    margin-top: 1;
}
#settings-dialog .btn-row Button {
    margin: 0 1;
}

/* ── Delete confirm modal ─────────────────────────────────────────────────── */
DeleteConfirmModal {
    align: center middle;
}
#delete-dialog {
    width: 50;
    height: auto;
    background: $surface;
    border: round $error;
    padding: 2;
}
#delete-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: center middle;
    margin-top: 2;
}
#delete-dialog .btn-row Button {
    margin: 0 1;
}

/* ── About modal ──────────────────────────────────────────────────────────── */
AboutModal {
    align: center middle;
}
#about-dialog {
    width: 65;
    height: auto;
    background: $surface;
    border: round $success;
    padding: 2 3;
}
#about-logo {
    color: $success;
    text-style: bold;
    text-align: center;
    width: 100%;
    content-align: center middle;
}
#about-text {
    margin: 1 0;
    text-align: center;
    width: 100%;
    color: $text;
}
#about-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: center middle;
    margin-top: 1;
}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
TabbedContent {
    height: 1fr;
}
TabPane {
    padding: 0;
}

/* ── Loading overlay ──────────────────────────────────────────────────────── */
#loading-overlay {
    layer: overlay;
    align: center middle;
    width: 100%;
    height: 100%;
    background: $surface 80%;
    display: none;
}
#loading-overlay.visible {
    display: block;
}
#loading-box {
    width: 40;
    height: 7;
    background: $panel;
    border: round $warning;
    padding: 1 2;
    text-align: center;
    content-align: center middle;
}

/* ── Audit log ────────────────────────────────────────────────────────────── */
#audit-panel {
    height: 1fr;
    padding: 1;
}
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  Widgets
# ═══════════════════════════════════════════════════════════════════════════════


class ChatMessage(Static):
    """A single chat bubble."""

    def __init__(self, role: str, content: str, sources: list | None = None, **kw):
        super().__init__(**kw)
        self.role = role
        self.msg_content = content
        self.sources = sources or []

    def compose(self) -> ComposeResult:
        if self.role == "user":
            self.add_class("chat-message-user")
            yield Static("🧑  You", classes="msg-role")
            yield Static(self.msg_content)
        elif self.role == "ai":
            self.add_class("chat-message-ai")
            yield Static("🤖  AI Assistant", classes="msg-role")
            yield Static(self.msg_content)
            if self.sources:
                src_lines = []
                for s in self.sources:
                    md = s.metadata if hasattr(s, "metadata") else s.get("metadata", {})
                    src_lines.append(
                        f"  📄 {md.get('source', '<unknown>')} "
                        f"(chunk {md.get('chunk_index', '?')}, offset {md.get('char_offset', '?')})"
                    )
                yield Static("\n".join(["📚 Sources:"] + src_lines), classes="msg-sources")
        elif self.role == "error":
            self.add_class("chat-message-error")
            yield Static(f"⚠  Error: {self.msg_content}")
        else:
            self.add_class("chat-message-system")
            yield Static(self.msg_content)


class StoreListItem(ListItem):
    """A vectorstore entry in the sidebar."""

    def __init__(self, store_name: str, **kw):
        super().__init__(**kw)
        self.store_name = store_name

    def compose(self) -> ComposeResult:
        yield Static(f"📦  {self.store_name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Modal screens
# ═══════════════════════════════════════════════════════════════════════════════


class IngestModal(ModalScreen[Optional[tuple]]):
    """Modal for ingesting a new PDF."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="ingest-dialog"):
            yield Static("📥  Ingest New PDF", id="ingest-title")
            yield Rule()
            yield Label("PDF File Path:")
            yield Input(placeholder="/path/to/your/document.pdf", id="pdf-path-input")
            yield Label("Store Name:")
            yield Input(placeholder="my_document", id="store-name-input")
            with Horizontal(classes="btn-row"):
                yield Button("Ingest", variant="success", id="ingest-confirm-btn")
                yield Button("Cancel", variant="default", id="ingest-cancel-btn")

    @on(Button.Pressed, "#ingest-confirm-btn")
    def _confirm(self) -> None:
        pdf_path = self.query_one("#pdf-path-input", Input).value.strip()
        store_name = self.query_one("#store-name-input", Input).value.strip()
        if not pdf_path or not store_name:
            self.notify("Both fields are required!", severity="error")
            return
        if not os.path.exists(pdf_path):
            self.notify(f"File not found: {pdf_path}", severity="error")
            return
        self.dismiss((pdf_path, store_name))

    @on(Button.Pressed, "#ingest-cancel-btn")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class DeleteConfirmModal(ModalScreen[bool]):
    """Confirm deletion of a vectorstore."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, store_name: str, **kw):
        super().__init__(**kw)
        self.store_name = store_name

    def compose(self) -> ComposeResult:
        with Vertical(id="delete-dialog"):
            yield Static(f"🗑️  Delete Store: [bold]{self.store_name}[/bold]?")
            yield Static("This action cannot be undone. All vectors and data will be removed.")
            with Horizontal(classes="btn-row"):
                yield Button("Delete", variant="error", id="delete-yes-btn")
                yield Button("Cancel", variant="default", id="delete-no-btn")

    @on(Button.Pressed, "#delete-yes-btn")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#delete-no-btn")
    def _no(self) -> None:
        self.dismiss(False)

    def action_cancel(self) -> None:
        self.dismiss(False)


class SettingsModal(ModalScreen[Optional[dict]]):
    """Modal for viewing/editing settings."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, settings, **kw):
        super().__init__(**kw)
        self.settings = settings

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static("⚙️  Settings", id="settings-title")
            yield Rule()
            yield Label("LMStudio API URL:")
            yield Input(
                value=self.settings.LMSTUDIO_API_URL or "",
                placeholder="http://127.0.0.1:1234/v1/chat/completions",
                id="settings-url",
            )
            yield Label("LMStudio API Key:")
            yield Input(
                value=self.settings.LMSTUDIO_API_KEY or "",
                placeholder="(optional)",
                id="settings-key",
                password=True,
            )
            yield Label("Embedding Model:")
            yield Input(
                value=self.settings.EMBEDDING_MODEL,
                id="settings-embed-model",
            )
            yield Label("Chunk Size:")
            yield Input(value=str(self.settings.CHUNK_SIZE), id="settings-chunk-size")
            yield Label("Chunk Overlap:")
            yield Input(value=str(self.settings.CHUNK_OVERLAP), id="settings-chunk-overlap")
            yield Label("Retriever K:")
            yield Input(value=str(self.settings.RETRIEVER_K), id="settings-k")
            with Horizontal(classes="btn-row"):
                yield Button("Save", variant="success", id="settings-save-btn")
                yield Button("Cancel", variant="default", id="settings-cancel-btn")

    @on(Button.Pressed, "#settings-save-btn")
    def _save(self) -> None:
        try:
            result = {
                "LMSTUDIO_API_URL": self.query_one("#settings-url", Input).value.strip(),
                "LMSTUDIO_API_KEY": self.query_one("#settings-key", Input).value.strip(),
                "EMBEDDING_MODEL": self.query_one("#settings-embed-model", Input).value.strip(),
                "CHUNK_SIZE": int(self.query_one("#settings-chunk-size", Input).value.strip()),
                "CHUNK_OVERLAP": int(self.query_one("#settings-chunk-overlap", Input).value.strip()),
                "RETRIEVER_K": int(self.query_one("#settings-k", Input).value.strip()),
            }
            self.dismiss(result)
        except ValueError:
            self.notify("Chunk Size, Overlap, and K must be integers!", severity="error")

    @on(Button.Pressed, "#settings-cancel-btn")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class AboutModal(ModalScreen):
    """About / help screen."""

    BINDINGS = [Binding("escape", "close", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="about-dialog"):
            yield Static(LOGO, id="about-logo")
            yield Static(
                "[bold]RAG PDF CLI[/bold]  v0.1.0\n\n"
                "A powerful Terminal User Interface for chatting\n"
                "with your PDF documents using local LLMs.\n\n"
                "[dim]Built with Textual • FAISS • Sentence-Transformers[/dim]\n\n"
                "[bold]Keybindings:[/bold]\n"
                "  [bold cyan]Ctrl+N[/bold cyan]  Ingest new PDF\n"
                "  [bold cyan]Ctrl+S[/bold cyan]  Settings\n"
                "  [bold cyan]Ctrl+D[/bold cyan]  Delete selected store\n"
                "  [bold cyan]Ctrl+R[/bold cyan]  Refresh store list\n"
                "  [bold cyan]Ctrl+L[/bold cyan]  Clear chat history\n"
                "  [bold cyan]Ctrl+A[/bold cyan]  About / Help\n"
                "  [bold cyan]Ctrl+Q[/bold cyan]  Quit",
                id="about-text",
            )
            with Horizontal(classes="btn-row"):
                yield Button("Close", variant="primary", id="about-close-btn")

    @on(Button.Pressed, "#about-close-btn")
    def _close(self) -> None:
        self.dismiss()

    def action_close(self) -> None:
        self.dismiss()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main application
# ═══════════════════════════════════════════════════════════════════════════════


class RAGApp(App):
    """The main RAG PDF CLI TUI application."""

    TITLE = APP_TITLE
    SUB_TITLE = APP_SUBTITLE
    CSS = APP_CSS

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+n", "ingest", "Ingest PDF"),
        Binding("ctrl+s", "settings", "Settings"),
        Binding("ctrl+d", "delete_store", "Delete Store"),
        Binding("ctrl+r", "refresh_stores", "Refresh"),
        Binding("ctrl+l", "clear_chat", "Clear Chat"),
        Binding("ctrl+a", "about", "About"),
    ]

    # ── reactive state ────────────────────────────────────────────────────────
    active_store: reactive[str | None] = reactive(None)
    is_loading: reactive[bool] = reactive(False)
    modules_loaded: reactive[bool] = reactive(False)

    def __init__(self, **kw):
        super().__init__(**kw)
        self._mods = None
        self._settings = None
        self._embeddings = None
        self._vs_factory = None
        self._retriever = None
        self._qa_chain = None
        self._chat_history: list[dict] = []

    # ── compose ───────────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        # Splash screen (shown during initialization)
        with Container(id="splash-screen"):
            yield Static(LOGO, id="splash-logo")
            yield Static("RAG PDF CLI", id="splash-title")
            yield Static("Initializing components...", id="splash-subtitle")
            yield LoadingIndicator(id="splash-progress")
            yield Static("Loading embedding model & settings...", id="splash-status")

        # Main layout (hidden until ready)
        with Container(id="main-container"):
            # Sidebar
            with Vertical(id="sidebar"):
                yield Static("📚  STORES", id="sidebar-title")
                yield ListView(id="store-list")
                with Vertical(id="sidebar-actions"):
                    yield Button("📥  Ingest PDF", variant="success", id="btn-ingest")
                    yield Button("⚙️  Settings", variant="primary", id="btn-settings")
                    yield Button("ℹ️  About", variant="default", id="btn-about")
                with Vertical(id="sidebar-info"):
                    yield Static("No store selected", id="sidebar-info-label")

            # Content area
            with Vertical(id="content-area"):
                with TabbedContent(id="tabs"):
                    with TabPane("💬 Chat", id="tab-chat"):
                        with Vertical(id="chat-panel"):
                            with Horizontal(id="chat-header"):
                                yield Static("Select a store to begin chatting", id="chat-header-text")
                            yield VerticalScroll(id="chat-messages")
                            with Vertical(id="input-bar"):
                                with Horizontal():
                                    yield Input(
                                        placeholder="Type your question here...",
                                        id="chat-input",
                                        disabled=True,
                                    )
                                    yield Button("Send ➤", variant="success", id="send-btn", disabled=True)

                    with TabPane("📋 Config", id="tab-config"):
                        yield VerticalScroll(id="config-panel")

                    with TabPane("📜 Audit Log", id="tab-audit"):
                        yield RichLog(id="audit-panel", highlight=True, markup=True)

            # Loading overlay
            with Container(id="loading-overlay"):
                yield Static("⏳  Processing...", id="loading-box")

        yield Footer()

    # ── lifecycle ──────────────────────────────────────────────────────────────
    def on_mount(self) -> None:
        # Hide main container, show splash
        self.query_one("#main-container").display = False
        self._init_modules()

    @work(thread=True)
    def _init_modules(self) -> None:
        """Load heavy modules on a background thread."""
        try:
            self._mods = _load_project_modules()
            self._settings = self._mods["load_settings"]()
            self._embeddings = self._mods["create_embeddings"](self._settings)
            self._vs_factory = self._mods["VectorStoreFactory"](self._settings, self._embeddings)
            self.call_from_thread(self._finish_init)
        except Exception as exc:
            self.call_from_thread(self._init_error, str(exc))

    def _finish_init(self) -> None:
        self.query_one("#splash-screen").display = False
        self.query_one("#main-container").display = True
        self.modules_loaded = True
        self._refresh_store_list()
        self._refresh_config_panel()
        self._load_audit_log()
        self.notify("🚀 RAG PDF CLI ready!", severity="information")

    def _init_error(self, msg: str) -> None:
        splash_status = self.query_one("#splash-status", Static)
        splash_status.update(f"[bold red]Error:[/bold red] {msg}")
        self.notify(f"Initialization failed: {msg}", severity="error")

    # ── store list ────────────────────────────────────────────────────────────
    def _refresh_store_list(self) -> None:
        store_list = self.query_one("#store-list", ListView)
        store_list.clear()
        if self._vs_factory is None:
            return
        store_dir = self._settings.VECTOR_STORE_DIR
        if not os.path.exists(store_dir):
            return
        stores = sorted(
            d
            for d in os.listdir(store_dir)
            if os.path.isdir(os.path.join(store_dir, d))
        )
        for name in stores:
            store_list.append(StoreListItem(name))
        if not stores:
            self.query_one("#sidebar-info-label", Static).update("No stores found. Ingest a PDF!")

    def _refresh_config_panel(self) -> None:
        panel = self.query_one("#config-panel", VerticalScroll)
        panel.remove_children()
        if self._settings is None:
            return
        rows = [
            ("LLM API URL", self._settings.LMSTUDIO_API_URL or "(not set)"),
            ("API Key", "••••••" if self._settings.LMSTUDIO_API_KEY else "(not set)"),
            ("Embedding Model", self._settings.EMBEDDING_MODEL),
            ("Chunk Size", str(self._settings.CHUNK_SIZE)),
            ("Chunk Overlap", str(self._settings.CHUNK_OVERLAP)),
            ("Vector Store Dir", self._settings.VECTOR_STORE_DIR),
            ("Retriever K", str(self._settings.RETRIEVER_K)),
        ]
        panel.mount(Static("⚙️  [bold]Current Configuration[/bold]", classes="config-label"))
        panel.mount(Rule())
        for label, value in rows:
            with panel.batch():
                row = Horizontal(classes="config-row")
                row.mount(Static(f"[bold]{label}[/bold]", classes="config-label"))
                row.mount(Static(f"[green]{value}[/green]", classes="config-value"))
                panel.mount(row)

    def _load_audit_log(self) -> None:
        log_widget = self.query_one("#audit-panel", RichLog)
        log_widget.clear()
        audit_dir = os.path.join(".", "data", "audits")
        if not os.path.exists(audit_dir):
            log_widget.write("[dim]No audit logs found yet. Start chatting![/dim]")
            return
        files = sorted(
            (f for f in os.listdir(audit_dir) if f.endswith(".json")),
            reverse=True,
        )[:50]  # last 50
        if not files:
            log_widget.write("[dim]No audit logs found yet. Start chatting![/dim]")
            return
        for fname in files:
            try:
                with open(os.path.join(audit_dir, fname), "r") as f:
                    entry = json.load(f)
                ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(entry.get("ts", 0)))
                log_widget.write(f"[bold cyan]─── {ts} ───[/bold cyan]")
                log_widget.write(f"[bold]Q:[/bold] {entry.get('question', '?')}")
                answer_preview = (entry.get("answer", ""))[:200]
                log_widget.write(f"[bold]A:[/bold] {answer_preview}")
                log_widget.write("")
            except Exception:
                pass

    # ── watchers ──────────────────────────────────────────────────────────────
    def watch_active_store(self, value: str | None) -> None:
        header = self.query_one("#chat-header-text", Static)
        info = self.query_one("#sidebar-info-label", Static)
        chat_input = self.query_one("#chat-input", Input)
        send_btn = self.query_one("#send-btn", Button)

        if value:
            header.update(f"💬  Chatting with: [bold green]{value}[/bold green]")
            info.update(f"[bold]{value}[/bold]\n📦 Active")
            chat_input.disabled = False
            send_btn.disabled = False
            self._setup_qa_for_store(value)
        else:
            header.update("Select a store to begin chatting")
            info.update("No store selected")
            chat_input.disabled = True
            send_btn.disabled = True

    def watch_is_loading(self, value: bool) -> None:
        overlay = self.query_one("#loading-overlay")
        if value:
            overlay.add_class("visible")
        else:
            overlay.remove_class("visible")

    # ── store activation ──────────────────────────────────────────────────────
    def _setup_qa_for_store(self, store_name: str) -> None:
        """Load vectorstore and set up QA chain."""
        try:
            vs = self._vs_factory.load(store_name=store_name)
            self._retriever = self._mods["RetrieverFactory"](vs, k=self._settings.RETRIEVER_K).create()
            self._qa_chain = self._mods["create_qa_chain"](self._settings, retriever=self._retriever)
            # System message
            messages_container = self.query_one("#chat-messages", VerticalScroll)
            messages_container.remove_children()
            self._chat_history.clear()
            messages_container.mount(
                ChatMessage(
                    "system",
                    f"✨ Connected to store '{store_name}'. Ask me anything about your document!",
                )
            )
        except Exception as exc:
            self.notify(f"Failed to load store: {exc}", severity="error")

    # ── event handlers ────────────────────────────────────────────────────────
    @on(ListView.Selected, "#store-list")
    def _store_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, StoreListItem):
            self.active_store = item.store_name

    @on(Button.Pressed, "#btn-ingest")
    def _ingest_pressed(self) -> None:
        self.action_ingest()

    @on(Button.Pressed, "#btn-settings")
    def _settings_pressed(self) -> None:
        self.action_settings()

    @on(Button.Pressed, "#btn-about")
    def _about_pressed(self) -> None:
        self.action_about()

    @on(Button.Pressed, "#send-btn")
    def _send_pressed(self) -> None:
        self._submit_question()

    @on(Input.Submitted, "#chat-input")
    def _input_submitted(self) -> None:
        self._submit_question()

    # ── chat logic ────────────────────────────────────────────────────────────
    def _submit_question(self) -> None:
        chat_input = self.query_one("#chat-input", Input)
        question = chat_input.value.strip()
        if not question:
            return
        if not self._qa_chain:
            self.notify("Select a store first!", severity="warning")
            return
        chat_input.value = ""
        # Add user message
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.mount(ChatMessage("user", question))
        messages.scroll_end()
        # Disable input while processing
        chat_input.disabled = True
        self.query_one("#send-btn", Button).disabled = True
        # Run query in background
        self._run_query(question)

    @work(thread=True)
    def _run_query(self, question: str) -> None:
        """Execute the QA chain in a background thread."""
        try:
            res = self._qa_chain.run(question=question)
            if isinstance(res, dict) and "result" in res:
                answer = res["result"]
                sources = res.get("source_documents", [])
            else:
                answer = str(res)
                sources = []
            # Save audit
            try:
                from src.utils import save_audit
                save_audit(question, answer, sources)
            except Exception:
                pass
            self.call_from_thread(self._display_answer, answer, sources)
        except Exception as exc:
            self.call_from_thread(self._display_error, str(exc))

    def _display_answer(self, answer: str, sources: list) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.mount(ChatMessage("ai", answer, sources=sources))
        messages.scroll_end()
        # Re-enable input
        self.query_one("#chat-input", Input).disabled = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#chat-input", Input).focus()
        # Refresh audit log
        self._load_audit_log()

    def _display_error(self, msg: str) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.mount(ChatMessage("error", msg))
        messages.scroll_end()
        # Re-enable input
        self.query_one("#chat-input", Input).disabled = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#chat-input", Input).focus()

    # ── actions ───────────────────────────────────────────────────────────────
    def action_ingest(self) -> None:
        if not self.modules_loaded:
            self.notify("Still loading... please wait.", severity="warning")
            return

        def on_result(result: tuple | None) -> None:
            if result is None:
                return
            pdf_path, store_name = result
            self._do_ingest(pdf_path, store_name)

        self.push_screen(IngestModal(), callback=on_result)

    @work(thread=True)
    def _do_ingest(self, pdf_path: str, store_name: str) -> None:
        """Ingest PDF in background."""
        self.call_from_thread(setattr, self, "is_loading", True)
        try:
            loader = self._mods["PDFLoader"](
                pdf_path,
                chunk_size=self._settings.CHUNK_SIZE,
                chunk_overlap=self._settings.CHUNK_OVERLAP,
            )
            docs = loader.load()
            vs = self._vs_factory.create_from_documents(docs, store_name=store_name)
            self._vs_factory.save(vs, store_name=store_name)
            self.call_from_thread(self._ingest_done, store_name, len(docs))
        except Exception as exc:
            self.call_from_thread(self._ingest_error, str(exc))

    def _ingest_done(self, store_name: str, num_chunks: int) -> None:
        self.is_loading = False
        self._refresh_store_list()
        self.notify(
            f"✅ Ingested '{store_name}' — {num_chunks} chunks indexed!",
            severity="information",
        )

    def _ingest_error(self, msg: str) -> None:
        self.is_loading = False
        self.notify(f"❌ Ingest failed: {msg}", severity="error")

    def action_settings(self) -> None:
        if not self.modules_loaded or self._settings is None:
            self.notify("Still loading...", severity="warning")
            return

        def on_result(result: dict | None) -> None:
            if result is None:
                return
            # Apply settings
            for key, val in result.items():
                setattr(self._settings, key, val)
            self._refresh_config_panel()
            self.notify("✅ Settings updated!", severity="information")

        self.push_screen(SettingsModal(self._settings), callback=on_result)

    def action_delete_store(self) -> None:
        if not self.active_store:
            self.notify("No store selected to delete.", severity="warning")
            return
        store_name = self.active_store

        def on_result(confirmed: bool) -> None:
            if not confirmed:
                return
            import shutil

            store_path = self._vs_factory.store_path(store_name)
            try:
                shutil.rmtree(store_path)
                self.active_store = None
                self._refresh_store_list()
                self.notify(f"🗑️ Deleted store '{store_name}'", severity="information")
            except Exception as exc:
                self.notify(f"Delete failed: {exc}", severity="error")

        self.push_screen(DeleteConfirmModal(store_name), callback=on_result)

    def action_refresh_stores(self) -> None:
        self._refresh_store_list()
        self._load_audit_log()
        self.notify("🔄 Refreshed!", severity="information")

    def action_clear_chat(self) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.remove_children()
        self._chat_history.clear()
        self.notify("🧹 Chat cleared", severity="information")

    def action_about(self) -> None:
        self.push_screen(AboutModal())


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════


def run_tui():
    """Launch the TUI application."""
    app = RAGApp()
    app.run()


if __name__ == "__main__":
    run_tui()
