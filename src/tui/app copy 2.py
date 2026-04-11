"""
RAG PDF CLI — Textual TUI Application
Minimalist redesign: soothing material colors, UTF-8 box chars, no emojis.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def _load_project_modules():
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


APP_TITLE = "rag-pdf"
APP_SUBTITLE = "chat with documents"

LOGO = """\
  ┬─┐┌─┐┌─┐
  ├┬┘├─┤│ ┬
  ┴└─┴ ┴└─┘  pdf"""

# ── Thinking animation frames (like Claude Code) ──────────────────────────────
THINKING_FRAMES = [
    "  thinking   ",
    "  thinking.  ",
    "  thinking.. ",
    "  thinking...",
]

# ═══════════════════════════════════════════════════════════════════════════════
#  TCSS
# ═══════════════════════════════════════════════════════════════════════════════
APP_CSS = """
/* ── Global ─────────────────────────────────────────────────────────────── */
Screen {
    background: $surface;
}
Header {
    dock: top;
    background: $surface;
    color: $text-muted;
    border-bottom: tall $background;
}
Footer {
    dock: bottom;
    background: $surface;
    color: $text-muted;
}

/* ── Splash ──────────────────────────────────────────────────────────────── */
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
    width: 100%;
    content-align: center middle;
    padding: 1 0;
}
#splash-subtitle {
    text-align: center;
    color: $text-muted;
    width: 100%;
    content-align: center middle;
    margin-bottom: 1;
}
#splash-progress {
    width: 30;
    margin: 1 0;
    align: center middle;
    content-align: center middle;
}
#splash-status {
    text-align: center;
    color: $text-muted;
    width: 100%;
    content-align: center middle;
    margin-top: 1;
}

/* ── Main layout ─────────────────────────────────────────────────────────── */
#main-container {
    layout: horizontal;
    width: 100%;
    height: 100%;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
#sidebar {
    width: 28;
    background: $panel;
    border-right: tall $background;
    padding: 0;
}
#sidebar-title {
    width: 100%;
    text-align: left;
    color: $text-muted;
    padding: 1 2;
    background: $panel;
}
#store-list {
    height: 1fr;
    padding: 0;
}
#store-list ListItem {
    padding: 0 2;
    height: 2;
    border-bottom: tall $background;
}
#store-list ListItem:hover {
    background: $boost;
}
#store-list ListItem.-selected {
    background: $accent 20%;
}
#sidebar-actions {
    padding: 1 1;
    height: auto;
    border-top: tall $background;
}
#sidebar-actions Button {
    width: 100%;
    margin: 0 0 1 0;
    height: 2;
    border: none;
    background: transparent;
    color: $text-muted;
    text-align: left;
    padding: 0 1;
}
#sidebar-actions Button:hover {
    background: $boost;
    color: $text;
}
#sidebar-actions Button:focus {
    border: none;
    background: $boost;
}

/* ── Content area ────────────────────────────────────────────────────────── */
#content-area {
    width: 1fr;
    height: 100%;
}

/* ── Chat panel ──────────────────────────────────────────────────────────── */
#chat-panel {
    height: 1fr;
    width: 100%;
    padding: 0;
}
#chat-header {
    height: 3;
    background: $surface;
    padding: 0 3;
    content-align: left middle;
    border-bottom: tall $background;
}
#chat-header-text {
    color: $text-muted;
}
#chat-messages {
    height: 1fr;
    padding: 1 3;
    background: $surface;
    scrollbar-size: 1 1;
}
.chat-message-user {
    margin: 1 0 0 6;
    padding: 1 2;
    background: $primary 12%;
    border-left: tall $primary 60%;
}
.chat-message-user .msg-role {
    color: $primary-lighten-1;
    text-style: bold;
    margin-bottom: 1;
}
.chat-message-ai {
    margin: 1 6 0 0;
    padding: 1 2;
    background: $success 6%;
    border-left: tall $success 40%;
}
.chat-message-ai .msg-role {
    color: $success-lighten-1;
    text-style: bold;
    margin-bottom: 1;
}
.chat-message-system {
    margin: 1 0;
    padding: 0 1;
    color: $text-muted;
    text-style: italic;
}
.chat-message-error {
    margin: 1 0;
    padding: 1 2;
    background: $error 10%;
    border-left: tall $error;
    color: $error;
}
.msg-sources {
    color: $text-muted;
    margin-top: 1;
    border-top: tall $background;
    padding-top: 1;
}
.thinking-indicator {
    margin: 1 6 0 0;
    padding: 1 2;
    color: $text-muted;
    text-style: dim italic;
    border-left: tall $success 20%;
}

/* ── Input bar ───────────────────────────────────────────────────────────── */
#input-bar {
    dock: bottom;
    height: auto;
    padding: 1 3;
    background: $surface;
    border-top: tall $background;
}
#input-bar Horizontal {
    height: auto;
}
#chat-input {
    width: 1fr;
    border: tall $background;
    background: $panel;
    color: $text;
    padding: 0 1;
}
#chat-input:focus {
    border: tall $accent;
    background: $panel;
}
#send-btn {
    width: 8;
    margin-left: 1;
    height: 3;
    border: tall $background;
    background: $panel;
    color: $text-muted;
    min-width: 6;
}
#send-btn:hover {
    background: $boost;
    color: $text;
    border: tall $accent;
}

/* ── Config tab ──────────────────────────────────────────────────────────── */
#config-panel {
    padding: 2 3;
    height: 1fr;
    width: 100%;
}
.config-section-title {
    color: $text-muted;
    margin: 0 0 1 0;
}
.config-row {
    layout: horizontal;
    height: 2;
    margin: 0 0 0 0;
    border-bottom: tall $background;
}
.config-label {
    width: 28;
    padding: 0 0 0 0;
    color: $text-muted;
    content-align: left middle;
}
.config-value {
    width: 1fr;
    padding: 0 1;
    color: $success;
    content-align: left middle;
}

/* ── Modals ──────────────────────────────────────────────────────────────── */
IngestModal {
    align: center middle;
}
#ingest-dialog {
    width: 60;
    height: auto;
    max-height: 80%;
    background: $surface;
    border: tall $accent;
    padding: 2;
}
#ingest-dialog Label {
    margin: 1 0 0 0;
    color: $text-muted;
}
#ingest-dialog Input {
    margin: 0 0 1 0;
    border: tall $background;
    background: $panel;
}
#ingest-dialog Input:focus {
    border: tall $accent;
}
#ingest-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: right middle;
    margin-top: 1;
}
#ingest-dialog .btn-row Button {
    margin: 0 0 0 1;
    height: 2;
    border: tall $background;
    background: $panel;
}
#ingest-dialog .btn-row Button:hover {
    background: $boost;
}

SettingsModal {
    align: center middle;
}
#settings-dialog {
    width: 65;
    height: auto;
    max-height: 85%;
    background: $surface;
    border: tall $accent;
    padding: 2;
}
#settings-dialog Label {
    margin: 1 0 0 0;
    color: $text-muted;
}
#settings-dialog Input {
    margin: 0 0 1 0;
    border: tall $background;
    background: $panel;
}
#settings-dialog Input:focus {
    border: tall $accent;
}
#settings-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: right middle;
    margin-top: 1;
}
#settings-dialog .btn-row Button {
    margin: 0 0 0 1;
    height: 2;
    border: tall $background;
    background: $panel;
}
#settings-dialog .btn-row Button:hover {
    background: $boost;
}

DeleteConfirmModal {
    align: center middle;
}
#delete-dialog {
    width: 48;
    height: auto;
    background: $surface;
    border: tall $error;
    padding: 2;
}
#delete-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: right middle;
    margin-top: 2;
}
#delete-dialog .btn-row Button {
    margin: 0 0 0 1;
    height: 2;
    border: tall $background;
    background: $panel;
}
#delete-dialog .btn-row Button:hover {
    background: $boost;
}

AboutModal {
    align: center middle;
}
#about-dialog {
    width: 56;
    height: auto;
    background: $surface;
    border: tall $accent;
    padding: 2 3;
}
#about-logo {
    color: $success;
    text-align: center;
    width: 100%;
    content-align: center middle;
    margin-bottom: 1;
}
#about-text {
    margin: 1 0;
    color: $text;
}
#about-dialog .btn-row {
    layout: horizontal;
    height: auto;
    align: right middle;
    margin-top: 1;
}
#about-dialog .btn-row Button {
    height: 2;
    border: tall $background;
    background: $panel;
}
#about-dialog .btn-row Button:hover {
    background: $boost;
}

/* ── Tabs ────────────────────────────────────────────────────────────────── */
TabbedContent {
    height: 1fr;
}
TabPane {
    padding: 0;
}
TabbedContent ContentSwitcher {
    border: none;
}

/* ── Loading overlay ─────────────────────────────────────────────────────── */
#loading-overlay {
    layer: overlay;
    align: center middle;
    width: 100%;
    height: 100%;
    background: $surface 70%;
    display: none;
}
#loading-overlay.visible {
    display: block;
}
#loading-box {
    width: 36;
    height: 5;
    background: $panel;
    border: tall $accent;
    padding: 1 2;
    text-align: center;
    content-align: center middle;
    color: $text-muted;
}

/* ── Audit log ───────────────────────────────────────────────────────────── */
#audit-panel {
    height: 1fr;
    padding: 1 2;
}

/* ── Dialog titles ───────────────────────────────────────────────────────── */
.dialog-title {
    color: $text;
    text-style: bold;
    margin-bottom: 1;
    border-bottom: tall $background;
    padding-bottom: 1;
}
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  Widgets
# ═══════════════════════════════════════════════════════════════════════════════


class ThinkingIndicator(Static):
    """Animated 'thinking...' indicator shown while the LLM responds."""

    DEFAULT_CSS = ""
    _frame_index: reactive[int] = reactive(0)
    _timer: Timer | None = None

    def on_mount(self) -> None:
        self.add_class("thinking-indicator")
        self._timer = self.set_interval(0.4, self._tick)

    def _tick(self) -> None:
        self._frame_index = (self._frame_index + 1) % len(THINKING_FRAMES)
        self.update(THINKING_FRAMES[self._frame_index])

    def watch__frame_index(self, value: int) -> None:
        self.update(THINKING_FRAMES[value])

    def stop(self) -> None:
        if self._timer:
            self._timer.stop()
            self._timer = None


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
            yield Static("you", classes="msg-role")
            yield Static(self.msg_content)
        elif self.role == "ai":
            self.add_class("chat-message-ai")
            yield Static("assistant", classes="msg-role")
            yield Static(self.msg_content)
            if self.sources:
                src_lines = []
                for s in self.sources:
                    md = s.metadata if hasattr(s, "metadata") else s.get("metadata", {})
                    src_lines.append(
                        f"  \u2192 {md.get('source', 'unknown')} "
                        f"(chunk {md.get('chunk_index', '?')})"
                    )
                yield Static(
                    "\u250c sources\n" + "\n".join(src_lines),
                    classes="msg-sources",
                )
        elif self.role == "error":
            self.add_class("chat-message-error")
            yield Static(f"\u2715  {self.msg_content}")
        else:
            self.add_class("chat-message-system")
            yield Static(f"\u2500 {self.msg_content} \u2500")


class StoreListItem(ListItem):
    """A vectorstore entry in the sidebar."""

    def __init__(self, store_name: str, **kw):
        super().__init__(**kw)
        self.store_name = store_name

    def compose(self) -> ComposeResult:
        yield Static(f"  {self.store_name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Modals
# ═══════════════════════════════════════════════════════════════════════════════


class IngestModal(ModalScreen[Optional[tuple]]):
    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="ingest-dialog"):
            yield Static("ingest document", classes="dialog-title")
            yield Label("pdf path")
            yield Input(placeholder="/path/to/document.pdf", id="pdf-path-input")
            yield Label("store name")
            yield Input(placeholder="my_document", id="store-name-input")
            with Horizontal(classes="btn-row"):
                yield Button("ingest", variant="success", id="ingest-confirm-btn")
                yield Button("cancel", id="ingest-cancel-btn")

    @on(Button.Pressed, "#ingest-confirm-btn")
    def _confirm(self) -> None:
        pdf_path = self.query_one("#pdf-path-input", Input).value.strip()
        store_name = self.query_one("#store-name-input", Input).value.strip()
        if not pdf_path or not store_name:
            self.notify("both fields are required", severity="error")
            return
        if not os.path.exists(pdf_path):
            self.notify(f"file not found: {pdf_path}", severity="error")
            return
        self.dismiss((pdf_path, store_name))

    @on(Button.Pressed, "#ingest-cancel-btn")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class DeleteConfirmModal(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def __init__(self, store_name: str, **kw):
        super().__init__(**kw)
        self.store_name = store_name

    def compose(self) -> ComposeResult:
        with Vertical(id="delete-dialog"):
            yield Static(f"delete [bold]{self.store_name}[/bold]?", classes="dialog-title")
            yield Static("this cannot be undone.", classes="chat-message-system")
            with Horizontal(classes="btn-row"):
                yield Button("delete", variant="error", id="delete-yes-btn")
                yield Button("cancel", id="delete-no-btn")

    @on(Button.Pressed, "#delete-yes-btn")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#delete-no-btn")
    def _no(self) -> None:
        self.dismiss(False)

    def action_cancel(self) -> None:
        self.dismiss(False)


class SettingsModal(ModalScreen[Optional[dict]]):
    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def __init__(self, settings, **kw):
        super().__init__(**kw)
        self.settings = settings

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static("settings", classes="dialog-title")
            yield Label("api url")
            yield Input(
                value=self.settings.LMSTUDIO_API_URL or "",
                placeholder="http://127.0.0.1:1234/v1/chat/completions",
                id="settings-url",
            )
            yield Label("api key")
            yield Input(
                value=self.settings.LMSTUDIO_API_KEY or "",
                placeholder="optional",
                id="settings-key",
                password=True,
            )
            yield Label("embedding model")
            yield Input(value=self.settings.EMBEDDING_MODEL, id="settings-embed-model")
            yield Label("chunk size")
            yield Input(value=str(self.settings.CHUNK_SIZE), id="settings-chunk-size")
            yield Label("chunk overlap")
            yield Input(value=str(self.settings.CHUNK_OVERLAP), id="settings-chunk-overlap")
            yield Label("retriever k")
            yield Input(value=str(self.settings.RETRIEVER_K), id="settings-k")
            with Horizontal(classes="btn-row"):
                yield Button("save", variant="success", id="settings-save-btn")
                yield Button("cancel", id="settings-cancel-btn")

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
            self.notify("chunk size, overlap, and k must be integers", severity="error")

    @on(Button.Pressed, "#settings-cancel-btn")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class AboutModal(ModalScreen):
    BINDINGS = [Binding("escape", "close", "close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="about-dialog"):
            yield Static(LOGO, id="about-logo")
            yield Static(
                "[dim]v0.1.0  \u2014  chat with your PDFs using local LLMs\n"
                "built with Textual \u00b7 FAISS \u00b7 Sentence-Transformers[/dim]\n\n"
                "[bold]bindings[/bold]\n"
                "  [cyan]ctrl+n[/cyan]   ingest pdf\n"
                "  [cyan]ctrl+s[/cyan]   settings\n"
                "  [cyan]ctrl+d[/cyan]   delete store\n"
                "  [cyan]ctrl+r[/cyan]   refresh\n"
                "  [cyan]ctrl+l[/cyan]   clear chat\n"
                "  [cyan]ctrl+a[/cyan]   about\n"
                "  [cyan]ctrl+q[/cyan]   quit",
                id="about-text",
            )
            with Horizontal(classes="btn-row"):
                yield Button("close", id="about-close-btn")

    @on(Button.Pressed, "#about-close-btn")
    def _close(self) -> None:
        self.dismiss()

    def action_close(self) -> None:
        self.dismiss()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main application
# ═══════════════════════════════════════════════════════════════════════════════


class RAGApp(App):
    TITLE = APP_TITLE
    SUB_TITLE = APP_SUBTITLE
    CSS = APP_CSS

    BINDINGS = [
        Binding("ctrl+q", "quit", "quit", priority=True),
        Binding("ctrl+n", "ingest", "ingest"),
        Binding("ctrl+s", "settings", "settings"),
        Binding("ctrl+d", "delete_store", "delete"),
        Binding("ctrl+r", "refresh_stores", "refresh"),
        Binding("ctrl+l", "clear_chat", "clear"),
        Binding("ctrl+a", "about", "about"),
    ]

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
        self._thinking_widget: ThinkingIndicator | None = None

    # ── compose ───────────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Container(id="splash-screen"):
            yield Static(LOGO, id="splash-logo")
            yield Static("initializing...", id="splash-subtitle")
            yield LoadingIndicator(id="splash-progress")
            yield Static("loading models and settings", id="splash-status")

        with Container(id="main-container"):
            with Vertical(id="sidebar"):
                yield Static("stores", id="sidebar-title")
                yield ListView(id="store-list")
                with Vertical(id="sidebar-actions"):
                    yield Button("\u253c ingest", id="btn-ingest")
                    yield Button("\u25a6 settings", id="btn-settings")
                    yield Button("\u2139 about", id="btn-about")

            with Vertical(id="content-area"):
                with TabbedContent(id="tabs"):
                    with TabPane("chat", id="tab-chat"):
                        with Vertical(id="chat-panel"):
                            with Horizontal(id="chat-header"):
                                yield Static("no store selected", id="chat-header-text")
                            yield VerticalScroll(id="chat-messages")
                            with Vertical(id="input-bar"):
                                with Horizontal():
                                    yield Input(
                                        placeholder="ask something...",
                                        id="chat-input",
                                        disabled=True,
                                    )
                                    yield Button("send", id="send-btn", disabled=True)

                    with TabPane("config", id="tab-config"):
                        yield VerticalScroll(id="config-panel")

                    with TabPane("log", id="tab-audit"):
                        yield RichLog(id="audit-panel", highlight=True, markup=True)

            with Container(id="loading-overlay"):
                yield Static("\u22ef  processing", id="loading-box")

        yield Footer()

    # ── lifecycle ──────────────────────────────────────────────────────────────
    def on_mount(self) -> None:
        self.query_one("#main-container").display = False
        self._init_modules()

    @work(thread=True)
    def _init_modules(self) -> None:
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
        self.notify("ready", severity="information")

    def _init_error(self, msg: str) -> None:
        self.query_one("#splash-status", Static).update(f"[red]error:[/red] {msg}")
        self.notify(f"init failed: {msg}", severity="error")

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
            d for d in os.listdir(store_dir)
            if os.path.isdir(os.path.join(store_dir, d))
        )
        for name in stores:
            store_list.append(StoreListItem(name))

    def _refresh_config_panel(self) -> None:
        panel = self.query_one("#config-panel", VerticalScroll)
        panel.remove_children()
        if self._settings is None:
            return
        rows = [
            ("api url", self._settings.LMSTUDIO_API_URL or "(not set)"),
            ("api key", "\u2022\u2022\u2022\u2022\u2022\u2022" if self._settings.LMSTUDIO_API_KEY else "(not set)"),
            ("embedding model", self._settings.EMBEDDING_MODEL),
            ("chunk size", str(self._settings.CHUNK_SIZE)),
            ("chunk overlap", str(self._settings.CHUNK_OVERLAP)),
            ("vector store dir", self._settings.VECTOR_STORE_DIR),
            ("retriever k", str(self._settings.RETRIEVER_K)),
        ]
        panel.mount(Static("[dim]configuration[/dim]", classes="config-section-title"))
        for label, value in rows:
            row = Horizontal(classes="config-row")
            panel.mount(row)
            row.mount(Static(f"[dim]{label}[/dim]", classes="config-label"))
            row.mount(Static(f"[green]{value}[/green]", classes="config-value"))

    def _load_audit_log(self) -> None:
        log_widget = self.query_one("#audit-panel", RichLog)
        log_widget.clear()
        audit_dir = os.path.join(".", "data", "audits")
        if not os.path.exists(audit_dir):
            log_widget.write("[dim]no audit logs yet[/dim]")
            return
        files = sorted(
            (f for f in os.listdir(audit_dir) if f.endswith(".json")),
            reverse=True,
        )[:50]
        if not files:
            log_widget.write("[dim]no audit logs yet[/dim]")
            return
        for fname in files:
            try:
                with open(os.path.join(audit_dir, fname), "r") as f:
                    entry = json.load(f)
                ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.get("ts", 0)))
                log_widget.write(f"[dim]\u2500\u2500 {ts}[/dim]")
                log_widget.write(f"[bold]q[/bold]  {entry.get('question', '?')}")
                preview = (entry.get("answer", ""))[:180]
                log_widget.write(f"[dim]a[/dim]  {preview}")
                log_widget.write("")
            except Exception:
                pass

    # ── watchers ──────────────────────────────────────────────────────────────
    def watch_active_store(self, value: str | None) -> None:
        header = self.query_one("#chat-header-text", Static)
        chat_input = self.query_one("#chat-input", Input)
        send_btn = self.query_one("#send-btn", Button)

        if value:
            header.update(f"[bold]{value}[/bold]  [dim]\u2500 active[/dim]")
            chat_input.disabled = False
            send_btn.disabled = False
            self._setup_qa_for_store(value)
        else:
            header.update("no store selected")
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
        try:
            vs = self._vs_factory.load(store_name=store_name)
            self._retriever = self._mods["RetrieverFactory"](
                vs, k=self._settings.RETRIEVER_K
            ).create()
            self._qa_chain = self._mods["create_qa_chain"](
                self._settings, retriever=self._retriever
            )
            messages_container = self.query_one("#chat-messages", VerticalScroll)
            messages_container.remove_children()
            self._chat_history.clear()
            messages_container.mount(
                ChatMessage("system", f"connected to \u2018{store_name}\u2019")
            )
        except Exception as exc:
            self.notify(f"failed to load store: {exc}", severity="error")

    # ── events ────────────────────────────────────────────────────────────────
    @on(ListView.Selected, "#store-list")
    def _store_selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, StoreListItem):
            self.active_store = event.item.store_name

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
            self.notify("select a store first", severity="warning")
            return
        chat_input.value = ""
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.mount(ChatMessage("user", question))

        # Show thinking indicator
        self._thinking_widget = ThinkingIndicator(THINKING_FRAMES[0])
        messages.mount(self._thinking_widget)
        messages.scroll_end()

        chat_input.disabled = True
        self.query_one("#send-btn", Button).disabled = True
        self._run_query(question)

    @work(thread=True)
    def _run_query(self, question: str) -> None:
        try:
            res = self._qa_chain.run(question=question)
            if isinstance(res, dict) and "result" in res:
                answer = res["result"]
                sources = res.get("source_documents", [])
            else:
                answer = str(res)
                sources = []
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
        # Remove thinking indicator
        if self._thinking_widget is not None:
            self._thinking_widget.stop()
            self._thinking_widget.remove()
            self._thinking_widget = None
        messages.mount(ChatMessage("ai", answer, sources=sources))
        messages.scroll_end()
        self.query_one("#chat-input", Input).disabled = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#chat-input", Input).focus()
        self._load_audit_log()

    def _display_error(self, msg: str) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        if self._thinking_widget is not None:
            self._thinking_widget.stop()
            self._thinking_widget.remove()
            self._thinking_widget = None
        messages.mount(ChatMessage("error", msg))
        messages.scroll_end()
        self.query_one("#chat-input", Input).disabled = False
        self.query_one("#send-btn", Button).disabled = False
        self.query_one("#chat-input", Input).focus()

    # ── actions ───────────────────────────────────────────────────────────────
    def action_ingest(self) -> None:
        if not self.modules_loaded:
            self.notify("still loading...", severity="warning")
            return

        def on_result(result: tuple | None) -> None:
            if result is None:
                return
            pdf_path, store_name = result
            self._do_ingest(pdf_path, store_name)

        self.push_screen(IngestModal(), callback=on_result)

    @work(thread=True)
    def _do_ingest(self, pdf_path: str, store_name: str) -> None:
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
        self.notify(f"ingested \u2018{store_name}\u2019 \u2014 {num_chunks} chunks", severity="information")

    def _ingest_error(self, msg: str) -> None:
        self.is_loading = False
        self.notify(f"ingest failed: {msg}", severity="error")

    def action_settings(self) -> None:
        if not self.modules_loaded or self._settings is None:
            self.notify("still loading...", severity="warning")
            return

        def on_result(result: dict | None) -> None:
            if result is None:
                return
            for key, val in result.items():
                setattr(self._settings, key, val)
            self._refresh_config_panel()
            self.notify("settings saved", severity="information")

        self.push_screen(SettingsModal(self._settings), callback=on_result)

    def action_delete_store(self) -> None:
        if not self.active_store:
            self.notify("no store selected", severity="warning")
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
                self.notify(f"deleted \u2018{store_name}\u2019", severity="information")
            except Exception as exc:
                self.notify(f"delete failed: {exc}", severity="error")

        self.push_screen(DeleteConfirmModal(store_name), callback=on_result)

    def action_refresh_stores(self) -> None:
        self._refresh_store_list()
        self._load_audit_log()
        self.notify("refreshed", severity="information")

    def action_clear_chat(self) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.remove_children()
        self._chat_history.clear()
        self.notify("chat cleared", severity="information")

    def action_about(self) -> None:
        self.push_screen(AboutModal())


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════


def run_tui():
    app = RAGApp()
    app.run()


if __name__ == "__main__":
    run_tui()
    