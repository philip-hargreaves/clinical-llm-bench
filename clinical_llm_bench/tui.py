""" Textual TUI - browse discovered OpenVINO models and manage model_dirs """

from pathlib import Path

from textual.app import App, ComposeResult
from textual.screen import ModalScreen
from textual.widgets import (
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
)

from clinical_llm_bench import config, discovery, state


class AddDirScreen(ModalScreen):
    """Pick a directory: type a path to jump drives, Enter on a folder to add it."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, start: str):
        super().__init__()
        self.start = start

    def compose(self) -> ComposeResult:
        yield Static("Type a path to jump drives, then Enter on a folder to add it. Esc cancels.")
        yield Input(value=self.start, id="root")
        yield DirectoryTree(self.start, id="tree")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if Path(event.value).is_dir():
            self.query_one("#tree", DirectoryTree).path = Path(event.value)

    def on_directory_tree_directory_selected(
        self, event: DirectoryTree.DirectorySelected
    ) -> None:
        self.dismiss(str(event.path))

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelBrowser(App):
    """Discovered-model table + an editable list of the directories that are scanned."""

    TITLE = "clinical-llm-bench"
    BINDINGS = [
        ("a", "add_dir", "Add dir"),
        ("d", "remove_dir", "Remove dir"),
        ("r", "rescan", "Rescan"),
        ("q", "quit", "Quit"),
    ]
    CSS = """
    #dirs { height: auto; max-height: 6; border: round $primary; }
    #status { padding: 0 1; color: $text-muted; }
    DataTable { height: 1fr; }
    AddDirScreen { align: center middle; }
    AddDirScreen > Static, AddDirScreen > Input { width: 80%; }
    AddDirScreen > DirectoryTree { width: 80%; height: 70%; border: round $primary; }
    """

    def __init__(self, config_path: str = "bench.yaml"):
        super().__init__()
        self.config_path = config_path
        self.dirs: list[str] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield ListView(id="dirs")
        yield Static(id="status")
        yield DataTable(id="models")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#models", DataTable)
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.add_columns("name", "vocab", "arch", "size (GiB)")
        self.action_rescan()

    def action_rescan(self) -> None:
        status = self.query_one("#status", Static)
        table = self.query_one("#models", DataTable)
        dirs_view = self.query_one("#dirs", ListView)
        table.clear()
        dirs_view.clear()
        try:
            cfg = config.load(self.config_path)
        except Exception as e:  # surface config errors instead of crashing the TUI
            status.update(f"[b red]config error:[/] {e}")
            return

        self.dirs = list(cfg.model_dirs)
        from_state = set(state.get_dirs(self.config_path))
        for d in self.dirs:
            notes = []
            if not Path(d).is_dir():
                notes.append("missing")
            if d not in from_state:
                notes.append("bench.yaml")
            tag = f"  ({', '.join(notes)})" if notes else ""
            dirs_view.append(ListItem(Label(f"{d}{tag}")))

        found = discovery.scan(cfg.model_dirs)
        for dm in found:
            arch = (dm.arch or "").replace("ForCausalLM", "") or "-"
            vocab = str(dm.vocab) if dm.vocab is not None else "?"
            size = f"{dm.size_bytes / 1024**3:.1f}" if dm.size_bytes else "?"
            table.add_row(dm.name, vocab, arch, size)

        status.update(f"{len(self.dirs)} dir(s)  |  {len(found)} models")

    def action_add_dir(self) -> None:
        start = next((d for d in self.dirs if Path(d).is_dir()), "C:\\")
        self.push_screen(AddDirScreen(start), self._added)

    def _added(self, path: str | None) -> None:
        if path:
            state.add_dir(self.config_path, path)
            self.action_rescan()

    def action_remove_dir(self) -> None:
        idx = self.query_one("#dirs", ListView).index
        if idx is None or idx >= len(self.dirs):
            return
        path = self.dirs[idx]
        if path not in state.get_dirs(self.config_path):
            self.query_one("#status", Static).update(
                f"'{path}' is set in bench.yaml - remove it there."
            )
            return
        state.remove_dir(self.config_path, path)
        self.action_rescan()
