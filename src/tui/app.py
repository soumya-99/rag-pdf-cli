"""
RAG PDF CLI — Textual TUI Application
Material You Redesign: Soothing colors, engaging emojis, and rounded UI elements.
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
)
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
    LoadingIndicator,
    RichLog,
    TabbedContent,
    TabPane,
)
from textual.screen import ModalScreen
from textual.timer import Timer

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


APP_TITLE = "RAG PDF"
APP_SUBTITLE = "Chat with your documents ✨"

LOGO = """\
 📚 ✨ 🧠
 RAG PDF
 Workspace"""

# ── Thinking animation frames ────────────────────────────────────────────────
THINKING_FRAMES = [
    "✨ thinking   ",
    "✨ thinking.  ",
    "✨ thinking.. ",
    "✨ thinking...",
]

# ═══════════════════════════════════════════════════════════════════════════════
#  TCSS (Material You / Rounded Aesthetic)
# ═══════════════════════════════════════════════════════════════════════════════
APP_CSS = """
/* ── Global ─────────────────────────────────────────────────────────────── */
Screen {
    background: $surface;
}
Header {
    dock: top;
    background: $primary 15%;
    color: $text;
    text-style: bold;
}
Footer {
    dock: bottom;
    background: $surface-darken-1;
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
    color: $primary;
    text-style: bold;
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
    color: $secondary;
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
    width: 32;
    background: $secondary 10%;
    border-right: round $secondary 30%;
    padding: 0;
}
#sidebar-title {
    width: 100%;
    text-align: left;
    color: $primary;
    text-style: bold;
    padding: 1 2;
    background: transparent;
}
#store-list {
    height: 1fr;
    padding: 0 1;
    background: transparent;
}
#store-list ListItem {
    padding: 0 1;
    height: 3;
    content-align: left middle;
    margin-bottom: 1;
}
#store-list ListItem:hover {
    background: $primary 20%;
}
#store-list ListItem.-selected {
    background: $primary;
    color: $text;
    text-style: bold;
}
#sidebar-actions {
    padding: 1 2;
    height: auto;
    border-top: round $secondary 30%;
}
#sidebar-actions Button {
    width: 100%;
    margin: 0 0 1 0;
    height: 3;
    border: none;
    background: $surface;
    color: $text;
    text-align: left;
    padding: 0 2;
}
#sidebar-actions Button:hover {
    background: $accent;
    color: $background;
}
#sidebar-actions Button:focus {
    background: $accent-darken-1;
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
    border-bottom: round $background;
}
#chat-header-text {
    color: $primary;
    text-style: bold;
}
#chat-messages {
    height: 1fr;
    padding: 1 3;
    background: $surface;
    scrollbar-size: 1 1;
}
.chat-message-user {
    margin: 1 0 1 8;
    padding: 1 2;
    background: $primary 15%;
    border: round $primary 15%;
}
.chat-message-user .msg-role {
    color: $primary;
    text-style: bold;
    margin-bottom: 1;
}
.chat-message-ai {
    margin: 1 8 1 0;
    padding: 1 2;
    background: $success 15%;
    border: round $success 15%;
}
.chat-message-ai .msg-role {
    color: $success;
    text-style: bold;
    margin-bottom: 1;
}
.chat-message-system {
    margin: 1 0;
    padding: 0 1;
    color: $text-muted;
    text-style: italic;
    text-align: center;
}
.chat-message-error {
    margin: 1 0;
    padding: 1 2;
    background: $error 20%;
    border: round $error 20%;
    color: $error;
}
.msg-sources {
    color: $text-muted;
    margin-top: 1;
    border-top: dashed $success 40%;
    padding-top: 1;
    text-style: dim;
}
.thinking-indicator {
    margin: 1 8 1 0;
    padding: 1 2;
    color: $accent;
    text-style: italic bold;
    background: transparent;
}

/* ── Input bar ───────────────────────────────────────────────────────────── */
#input-bar {
    dock: bottom;
    height: auto;
    padding: 1 3 2 3;
    background: $surface;
}
#input-bar Horizontal {
    height: auto;
    align: center middle;
}
#chat-input {
    width: 1fr;
    border: round $primary 40%;
    background: $surface-lighten-1;
    color: $text;
    padding: 0 1;
}
#chat-input:focus {
    border: round $primary;
    background: $surface;
}
#send-btn {
    width: 8;
    margin-left: 2;
    height: 3;
    border: none;
    background: $primary;
    color: $background;
    min-width: 8;
}
#send-btn:hover {
    background: $primary-lighten-1;
}

/* ── Config tab ──────────────────────────────────────────────────────────── */
#config-panel {
    padding: 2 4;
    height: 1fr;
    width: 100%;
}
.config-section-title {
    color: $primary;
    text-style: bold;
    margin: 0 0 1 0;
}
.config-row {
    layout: horizontal;
    height: 3;
    margin: 0 0 1 0;
    border-bottom: dashed $background;
    align: left middle;
}
.config-label {
    width: 30;
    color: $text-muted;
    content-align: left middle;
}
.config-value {
    width: 1fr;
    color: $success;
    text-style: bold;
    content-align: left middle;
}

/* ── Modals ──────────────────────────────────────────────────────────────── */
ModalScreen {
    align: center middle;
    background: $background 60%;
}
#ingest-dialog, #settings-dialog, #delete-dialog, #about-dialog {
    width: 60;
    height: auto;
    max-height: 85%;
    background: $surface;
    border: round $primary;
    padding: 2 3;
}
.dialog-title {
    color: $primary;
    text-style: bold;
    margin-bottom: 2;
    border-bottom: solid $primary 30%;
    padding-bottom: 1;
    text-align: center;
}
ModalScreen Label {
    margin: 1 0 0 1;
    color: $text-muted;
}
ModalScreen Input {
    margin: 0 0 1 0;
    border: round $primary 40%;
    background: $surface-lighten-1;
}
ModalScreen Input:focus {
    border: round $primary;
}
ModalScreen .btn-row {
    layout: horizontal;
    height: auto;
    align: right middle;
    margin-top: 2;
}
ModalScreen .btn-row Button {
    margin: 0 0 0 2;
    height: 3;
    border: none;
}

#ingest-confirm-btn, #settings-save-btn {
    background: $success;
    color: $background;
}
#delete-yes-btn {
    background: $error;
    color: $background;
}
ModalScreen .btn-row Button:hover {
    background: $accent;
    color: $background;
}

#about-logo {
    color: $primary;
    text-align: center;
    width: 100%;
    content-align: center middle;
    margin-bottom: 1;
    text-style: bold;
}
#about-text {
    margin: 1 0;
    color: $text;
    text-align: center;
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
Tabs {
    border-bottom: solid $primary 20%;
}

/* ── Loading overlay ─────────────────────────────────────────────────────── */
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
    border: round $accent;
    padding: 2;
    text-align: center;
    content-align: center middle;
    color: $primary;
    text-style: bold;
}

/* ── Audit log ───────────────────────────────────────────────────────────── */
#audit-panel {
    height: 1fr;
    padding: 2 4;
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
        self._timer = self.set_interval(0.3, self._tick)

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
            yield Static("👤 You", classes="msg-role")
            yield Static(self.msg_content)
        elif self.role == "ai":
            self.add_class("chat-message-ai")
            yield Static("🤖 Assistant", classes="msg-role")
            yield Static(self.msg_content)
            if self.sources:
                src_lines = []
                for s in self.sources:
                    md = s.metadata if hasattr(s, "metadata") else s.get("metadata", {})
                    src_lines.append(
                        f"  🔗 {md.get('source', 'unknown')} "
                        f"(chunk {md.get('chunk_index', '?')})"
                    )
                yield Static(
                    "📚 Sources\n" + "\n".join(src_lines),
                    classes="msg-sources",
                )
        elif self.role == "error":
            self.add_class("chat-message-error")
            yield Static(f"⚠️  {self.msg_content}")
        else:
            self.add_class("chat-message-system")
            yield Static(f"✨ {self.msg_content} ✨")


class StoreListItem(ListItem):
    """A vectorstore entry in the sidebar."""

    def __init__(self, store_name: str, **kw):
        super().__init__(**kw)
        self.store_name = store_name

    def compose(self) -> ComposeResult:
        yield Static(f"📂 {self.store_name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Modals
# ═══════════════════════════════════════════════════════════════════════════════


class IngestModal(ModalScreen[Optional[tuple]]):
    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="ingest-dialog"):
            yield Static("📄 Ingest Document", classes="dialog-title")
            yield Label("PDF Path")
            yield Input(placeholder="/path/to/document.pdf", id="pdf-path-input")
            yield Label("Store Name")
            yield Input(placeholder="my_document", id="store-name-input")
            with Horizontal(classes="btn-row"):
                yield Button("Ingest", id="ingest-confirm-btn")
                yield Button("Cancel", id="ingest-cancel-btn")

    @on(Button.Pressed, "#ingest-confirm-btn")
    def _confirm(self) -> None:
        pdf_path = self.query_one("#pdf-path-input", Input).value.strip()
        store_name = self.query_one("#store-name-input", Input).value.strip()
        if not pdf_path or not store_name:
            self.notify("Both fields are required 🛑", severity="error")
            return
        if not os.path.exists(pdf_path):
            self.notify(f"File not found: {pdf_path} 🔍", severity="error")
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
            yield Static(f"🗑️ Delete [bold]{self.store_name}[/bold]?", classes="dialog-title")
            yield Static("This cannot be undone. Are you sure?", classes="chat-message-system")
            with Horizontal(classes="btn-row"):
                yield Button("Delete", id="delete-yes-btn")
                yield Button("Cancel", id="delete-no-btn")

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
            yield Static("⚙️ Settings", classes="dialog-title")
            yield Label("API URL")
            yield Input(
                value=self.settings.LMSTUDIO_API_URL or "",
                placeholder="http://127.0.0.1:1234/v1/chat/completions",
                id="settings-url",
            )
            yield Label("API Key")
            yield Input(
                value=self.settings.LMSTUDIO_API_KEY or "",
                placeholder="Optional",
                id="settings-key",
                password=True,
            )
            yield Label("Embedding Model")
            yield Input(value=self.settings.EMBEDDING_MODEL, id="settings-embed-model")
            yield Label("Chunk Size")
            yield Input(value=str(self.settings.CHUNK_SIZE), id="settings-chunk-size")
            yield Label("Chunk Overlap")
            yield Input(value=str(self.settings.CHUNK_OVERLAP), id="settings-chunk-overlap")
            yield Label("Retriever K")
            yield Input(value=str(self.settings.RETRIEVER_K), id="settings-k")
            with Horizontal(classes="btn-row"):
                yield Button("Save", id="settings-save-btn")
                yield Button("Cancel", id="settings-cancel-btn")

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
            self.notify("Chunk size, overlap, and K must be integers 🔢", severity="error")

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
                "[dim]v0.1.0  \u2014  Chat with your PDFs using local LLMs 🚀\n"
                "Built with Textual \u00b7 FAISS \u00b7 Sentence-Transformers[/dim]\n\n"
                "[bold]Bindings[/bold]\n"
                "  [cyan]ctrl+n[/cyan]   ➕ Ingest PDF\n"
                "  [cyan]ctrl+s[/cyan]   ⚙️ Settings\n"
                "  [cyan]ctrl+d[/cyan]   🗑️ Delete Store\n"
                "  [cyan]ctrl+r[/cyan]   🔄 Refresh\n"
                "  [cyan]ctrl+l[/cyan]   🧹 Clear Chat\n"
                "  [cyan]ctrl+a[/cyan]   ℹ️ About\n"
                "  [cyan]ctrl+q[/cyan]   🚪 Quit",
                id="about-text",
            )
            with Horizontal(classes="btn-row"):
                yield Button("Awesome!", id="about-close-btn")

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
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+n", "ingest", "Ingest"),
        Binding("ctrl+s", "settings", "Settings"),
        Binding("ctrl+d", "delete_store", "Delete"),
        Binding("ctrl+r", "refresh_stores", "Refresh"),
        Binding("ctrl+l", "clear_chat", "Clear"),
        Binding("ctrl+a", "about", "About"),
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
            yield Static("Initializing workspace...", id="splash-subtitle")
            yield LoadingIndicator(id="splash-progress")
            yield Static("Loading models and settings ⚙️", id="splash-status")

        with Container(id="main-container"):
            with Vertical(id="sidebar"):
                yield Static("📚 Workspaces", id="sidebar-title")
                yield ListView(id="store-list")
                with Vertical(id="sidebar-actions"):
                    yield Button("➕  Ingest Document", id="btn-ingest")
                    yield Button("⚙️  Settings", id="btn-settings")
                    yield Button("ℹ️  About App", id="btn-about")

            with Vertical(id="content-area"):
                with TabbedContent(id="tabs"):
                    with TabPane("💬 Chat", id="tab-chat"):
                        with Vertical(id="chat-panel"):
                            with Horizontal(id="chat-header"):
                                yield Static("No workspace selected 🛑", id="chat-header-text")
                            yield VerticalScroll(id="chat-messages")
                            with Vertical(id="input-bar"):
                                with Horizontal():
                                    yield Input(
                                        placeholder="Ask a question about your documents...",
                                        id="chat-input",
                                        disabled=True,
                                    )
                                    yield Button("Send", id="send-btn", disabled=True)

                    with TabPane("🛠️ Config", id="tab-config"):
                        yield VerticalScroll(id="config-panel")

                    with TabPane("📜 Audit Log", id="tab-audit"):
                        yield RichLog(id="audit-panel", highlight=True, markup=True)

            with Container(id="loading-overlay"):
                yield Static("⏳ Processing Document...", id="loading-box")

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
        self.notify("Workspace Ready ✨", severity="information")

    def _init_error(self, msg: str) -> None:
        self.query_one("#splash-status", Static).update(f"[red]Error:[/red] {msg} 🛑")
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
            ("API URL", self._settings.LMSTUDIO_API_URL or "(Not Set)"),
            ("API Key", "••••••" if self._settings.LMSTUDIO_API_KEY else "(Not Set)"),
            ("Embedding Model", self._settings.EMBEDDING_MODEL),
            ("Chunk Size", str(self._settings.CHUNK_SIZE)),
            ("Chunk Overlap", str(self._settings.CHUNK_OVERLAP)),
            ("Vector Store Dir", self._settings.VECTOR_STORE_DIR),
            ("Retriever K", str(self._settings.RETRIEVER_K)),
        ]
        panel.mount(Static("[dim]Current Configuration[/dim]", classes="config-section-title"))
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
            log_widget.write("[dim]No audit logs yet 🛑[/dim]")
            return
        files = sorted(
            (f for f in os.listdir(audit_dir) if f.endswith(".json")),
            reverse=True,
        )[:50]
        if not files:
            log_widget.write("[dim]No audit logs yet 🛑[/dim]")
            return
        for fname in files:
            try:
                with open(os.path.join(audit_dir, fname), "r") as f:
                    entry = json.load(f)
                ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.get("ts", 0)))
                log_widget.write(f"[dim]── {ts}[/dim]")
                log_widget.write(f"[bold]Q:[/bold]  {entry.get('question', '?')}")
                preview = (entry.get("answer", ""))[:180]
                log_widget.write(f"[dim]A:[/dim]  {preview}")
                log_widget.write("")
            except Exception:
                pass

    # ── watchers ──────────────────────────────────────────────────────────────
    def watch_active_store(self, value: str | None) -> None:
        header = self.query_one("#chat-header-text", Static)
        chat_input = self.query_one("#chat-input", Input)
        send_btn = self.query_one("#send-btn", Button)

        if value:
            header.update(f"📂 [bold]{value}[/bold]  [dim]— Active[/dim]")
            chat_input.disabled = False
            send_btn.disabled = False
            self._setup_qa_for_store(value)
        else:
            header.update("No workspace selected 🛑")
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
                ChatMessage("system", f"Connected to workspace: {store_name}")
            )
        except Exception as exc:
            self.notify(f"Failed to load workspace: {exc} 🛑", severity="error")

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
            self.notify("Select a workspace first 🛑", severity="warning")
            return
        chat_input.value = ""
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.mount(ChatMessage("user", question))

        # Show thinking indicator
        self._thinking_widget = ThinkingIndicator(THINKING_FRAMES)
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
            self.notify("Still loading... ⏳", severity="warning")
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
        self.notify(f"Ingested '{store_name}' ✨ — {num_chunks} chunks", severity="information")

    def _ingest_error(self, msg: str) -> None:
        self.is_loading = False
        self.notify(f"Ingest failed: {msg} 🛑", severity="error")

    def action_settings(self) -> None:
        if not self.modules_loaded or self._settings is None:
            self.notify("Still loading... ⏳", severity="warning")
            return

        def on_result(result: dict | None) -> None:
            if result is None:
                return
            for key, val in result.items():
                setattr(self._settings, key, val)
            self._refresh_config_panel()
            self.notify("Settings saved ✅", severity="information")

        self.push_screen(SettingsModal(self._settings), callback=on_result)

    def action_delete_store(self) -> None:
        if not self.active_store:
            self.notify("No workspace selected 🛑", severity="warning")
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
                self.notify(f"Deleted '{store_name}' 🗑️", severity="information")
            except Exception as exc:
                self.notify(f"Delete failed: {exc} 🛑", severity="error")

        self.push_screen(DeleteConfirmModal(store_name), callback=on_result)

    def action_refresh_stores(self) -> None:
        self._refresh_store_list()
        self._load_audit_log()
        self.notify("Workspaces refreshed 🔄", severity="information")

    def action_clear_chat(self) -> None:
        messages = self.query_one("#chat-messages", VerticalScroll)
        messages.remove_children()
        self._chat_history.clear()
        self.notify("Chat cleared 🧹", severity="information")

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