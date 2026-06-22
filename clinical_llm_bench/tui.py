""" Textual TUI - browse discovered OpenVINO models (read-only) """

from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Static

from clinical_llm_bench import config, discovery


class ModelBrowser(App):
    """Full-width table of models discovered in model_dirs, annotated from bench.yaml."""

    TITLE = "clinical-llm-bench"
    BINDINGS = [
        ("r", "rescan", "Rescan"),
        ("q", "quit", "Quit"),
    ]
    CSS = """
    #dirs { padding: 0 1; color: $text-muted; }
    DataTable { height: 1fr; }
    """

    def __init__(self, config_path: str = "bench.yaml"):
        super().__init__()
        self.config_path = config_path

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="dirs")
        yield DataTable(id="models")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#models", DataTable)
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.add_columns("name", "vocab", "arch", "size (GiB)")
        self.action_rescan()

    def action_rescan(self) -> None:
        dirs = self.query_one("#dirs", Static)
        table = self.query_one("#models", DataTable)
        table.clear()
        try:
            cfg = config.load(self.config_path)
        except Exception as e:  # surface config errors instead of crashing the TUI
            dirs.update(f"[b red]config error:[/] {e}")
            return

        found = discovery.scan(cfg.model_dirs)
        for dm in found:
            arch = (dm.arch or "").replace("ForCausalLM", "") or "-"
            vocab = str(dm.vocab) if dm.vocab is not None else "?"
            size = f"{dm.size_bytes / 1024**3:.1f}" if dm.size_bytes else "?"
            table.add_row(dm.name, vocab, arch, size)

        dirs.update(f"Dirs: {', '.join(cfg.model_dirs) or '(none)'}   |   {len(found)} models")
