""" Textual TUI - Overview (discovery + jobs) and per-track config tabs (Knowledge, ...) """

import os
import subprocess
import time
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    OptionList,
    RichLog,
    Select,
    SelectionList,
    Static,
    TabbedContent,
    TabPane,
)
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from clinical_llm_bench import config, discovery, jobs, state

# OpenVINO-usable devices (the NVIDIA GPU.1 is not usable by OpenVINO).
DEVICES = [("GPU.0 (iGPU)", "GPU.0"), ("NPU", "NPU"), ("CPU", "CPU")]

_STATUS_GLYPH = {
    jobs.Status.QUEUED: "queued",
    jobs.Status.RUNNING: "* running",
    jobs.Status.DONE: "done",
    jobs.Status.FAILED: "FAILED",
    jobs.Status.CANCELLED: "cancelled",
    jobs.Status.INTERRUPTED: "interrupted",
}

_TASK_NAMES = {"medqa_4options": "MedQA", "medmcqa": "MedMCQA", "pubmedqa": "PubMedQA"}


def _task_label(task: str) -> str:
    if task in _TASK_NAMES:
        return _TASK_NAMES[task]
    if task.startswith("mmlu_"):
        return "MMLU " + task[5:]
    return task


def _elapsed(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


def _tasks_display(tasks: str) -> str:
    return ", ".join(_task_label(t) for t in tasks.split(","))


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
    """Overview tab (models + jobs) and a Knowledge tab to configure and queue runs."""

    TITLE = "clinical-llm-bench"
    BINDINGS = [
        ("a", "add_dir", "Add dir"),
        ("d", "remove_dir", "Remove dir"),
        ("c", "cancel_job", "Cancel job"),
        ("r", "rescan", "Rescan"),
        ("q", "quit", "Quit"),
    ]
    CSS = """
    #dirs { height: auto; max-height: 3; border: round $primary; }
    #status, #hint, .section { padding: 0 1; color: $text-muted; }
    #models_table { height: 1fr; }
    #jobs_table { height: 8; }
    #job_log { height: 8; border: round $primary; }
    #k_model { height: 8; border: round $primary; }
    #k_tasks { height: auto; max-height: 12; border: round $primary; }
    #k_row { height: auto; }
    #k_fewshot { width: 12; }
    #k_device { width: 22; }
    #k_batch { width: 16; }
    #queue { margin: 1 0; }
    AddDirScreen { align: center middle; }
    AddDirScreen > Static, AddDirScreen > Input { width: 80%; }
    AddDirScreen > DirectoryTree { width: 80%; height: 70%; border: round $primary; }
    """

    def __init__(self, config_path: str = "bench.yaml"):
        super().__init__()
        self.config_path = config_path
        self.dirs: list[str] = []
        self.model_names: list[str] = []  # parallel to the models table / model picker
        self.model_vocab: dict[str, int | None] = {}
        self._cfg: config.BenchConfig | None = None
        self.jobs: list[jobs.Job] = []
        self._job_id = 0
        self._worker_running = False
        self._proc: subprocess.Popen | None = None
        self.displayed_job_id: int | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="overview"):
            with TabPane("Overview", id="overview"):
                yield Label("Models", classes="section")
                yield ListView(id="dirs")
                yield DataTable(id="models_table")
                yield Label("Jobs", classes="section")
                yield DataTable(id="jobs_table")
                yield RichLog(id="job_log", markup=False, highlight=False, wrap=True)
                yield Static(id="status")
            with TabPane("Knowledge", id="knowledge"):
                yield Label("Model", classes="section")
                yield OptionList(id="k_model")
                yield Label("Tasks  (all selected = full suite; space toggles)", classes="section")
                yield SelectionList(id="k_tasks")
                with Horizontal(id="k_row"):
                    yield Label("Few-shot", classes="section")
                    yield Input("0", id="k_fewshot")
                    yield Label("Device", classes="section")
                    yield Select(DEVICES, value="GPU.0", id="k_device")
                    yield Label("Batch", classes="section")
                    yield Input(placeholder="auto", id="k_batch")
                yield Static("Batch: blank = auto-safe, or type a number to override.", id="hint")
                yield Button("Queue run", id="queue", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        mt = self.query_one("#models_table", DataTable)
        mt.cursor_type = "row"
        mt.zebra_stripes = True
        mt.add_columns("name", "vocab", "arch", "size (GiB)")
        jt = self.query_one("#jobs_table", DataTable)
        jt.cursor_type = "row"
        jt.add_columns("status", "model", "tasks", "detail")
        self.jobs = jobs.load_jobs(self.config_path)
        self._job_id = max((j.id for j in self.jobs), default=0)
        self.action_rescan()
        self._refresh_jobs()
        self.set_interval(1.0, self._tick)

    # -------------------------------------------------------------- Inventory
    def action_rescan(self) -> None:
        status = self.query_one("#status", Static)
        table = self.query_one("#models_table", DataTable)
        dirs_view = self.query_one("#dirs", ListView)
        table.clear()
        dirs_view.clear()
        try:
            cfg = config.load(self.config_path)
        except Exception as e:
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
        self.model_names = [dm.name for dm in found]
        self.model_vocab = {dm.name: dm.vocab for dm in found}
        self._cfg = cfg
        for dm in found:
            arch = (dm.arch or "").replace("ForCausalLM", "") or "-"
            vocab = str(dm.vocab) if dm.vocab is not None else "?"
            size = f"{dm.size_bytes / 1024**3:.1f}" if dm.size_bytes else "?"
            table.add_row(dm.name, vocab, arch, size)

        model_list = self.query_one("#k_model", OptionList)
        model_list.clear_options()
        model_list.add_options([Option(n) for n in self.model_names])
        if self.model_names:
            model_list.highlighted = 0
            self._update_batch_hint(0)

        task_list = self.query_one("#k_tasks", SelectionList)
        task_list.clear_options()
        tasks = cfg.task_presets.get("med9") or list(_TASK_NAMES)
        task_list.add_options([Selection(_task_label(t), t, True) for t in tasks])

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

    # ------------------------------------------------------------------ Launch
    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if event.option_list.id == "k_model":
            self._update_batch_hint(event.option_index)

    def _update_batch_hint(self, idx: int) -> None:
        hint = self.query_one("#hint", Static)
        if self._cfg is None or not (0 <= idx < len(self.model_names)):
            return
        vocab = self.model_vocab.get(self.model_names[idx])
        if not vocab:
            hint.update("Batch: blank = auto-safe, or type a number to override.")
            return
        cfg = self._cfg
        safe = config.safe_batch(vocab, cfg.max_seq, cfg.alloc_cap_bytes)
        cap_gb = cfg.alloc_cap_bytes / 1e9
        hint.update(
            f"Batch: blank = auto-safe = [b]{safe}[/] (largest under the "
            f"{cap_gb:.0f} GB cap at seq {cfg.max_seq}). Higher needs GPU large-allocations."
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "queue":
            self._queue_knowledge()

    def _queue_knowledge(self) -> None:
        idx = self.query_one("#k_model", OptionList).highlighted
        if idx is None or not (0 <= idx < len(self.model_names)):
            self.notify("select a model", severity="warning")
            return
        tasks = list(self.query_one("#k_tasks", SelectionList).selected)
        if not tasks:
            self.notify("select at least one task", severity="warning")
            return
        fewshot = self.query_one("#k_fewshot", Input).value.strip()
        device = self.query_one("#k_device", Select).value
        batch_raw = self.query_one("#k_batch", Input).value.strip()
        self._job_id += 1
        job = jobs.Job(
            id=self._job_id,
            model=self.model_names[idx],
            track="knowledge",
            tasks=",".join(tasks),
            num_fewshot=int(fewshot) if fewshot.isdigit() else 0,
            device=device if device is not Select.BLANK else "",
            batch=int(batch_raw) if batch_raw.isdigit() else None,
            detail="queued",
        )
        self.jobs.append(job)
        self._save()
        self._refresh_jobs()
        self.notify(f"queued {job.model} ({len(tasks)} tasks)")
        self.query_one(TabbedContent).active = "overview"
        self._ensure_worker()

    # -------------------------------------------------------------------- Jobs
    def _save(self) -> None:
        jobs.save_jobs(self.config_path, self.jobs)

    def _ensure_worker(self) -> None:
        if not self._worker_running:
            self._worker_running = True
            self._process_queue()

    @work(thread=True)
    def _process_queue(self) -> None:
        try:
            while True:
                job = next((j for j in self.jobs if j.status == jobs.Status.QUEUED), None)
                if job is None:
                    return
                self.call_from_thread(self._job_started, job)
                self._run_subprocess(job)
                self.call_from_thread(self._job_finished, job)
        finally:
            self._worker_running = False

    def _run_subprocess(self, job: jobs.Job) -> None:
        cmd = jobs.build_command(self.config_path, job)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        for line in self._proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if "Saved ->" in line:
                job.result_path = line.split("Saved ->", 1)[1].strip()
            self.call_from_thread(self._job_log, job, line)
        self._proc.wait()
        job._returncode = self._proc.returncode  # stash for _job_finished
        self._proc = None

    def _job_started(self, job: jobs.Job) -> None:
        job.status = jobs.Status.RUNNING
        job.started_at = time.time()
        job.detail = "running"
        self.displayed_job_id = job.id
        self.query_one("#job_log", RichLog).clear()
        self._save()
        self._refresh_jobs()

    def _job_finished(self, job: jobs.Job) -> None:
        job.ended_at = time.time()
        rc = getattr(job, "_returncode", 1)
        if job.status == jobs.Status.CANCELLED:
            pass  # cancel already set the status
        elif rc == 0:
            job.status = jobs.Status.DONE
            job.detail = f"saved -> {job.result_path}" if job.result_path else "done"
        else:
            job.status = jobs.Status.FAILED
            job.detail = f"exit {rc}"
        self._save()
        self._refresh_jobs()

    def action_cancel_job(self) -> None:
        idx = self.query_one("#jobs_table", DataTable).cursor_row
        if idx is None or not (0 <= idx < len(self.jobs)):
            return
        job = self.jobs[idx]
        if job.status == jobs.Status.QUEUED:
            job.status = jobs.Status.CANCELLED
            job.detail = "cancelled"
        elif job.status == jobs.Status.RUNNING:
            job.status = jobs.Status.CANCELLED
            job.detail = "cancelled"
            if self._proc is not None:
                self._proc.terminate()
        else:
            return
        self._save()
        self._refresh_jobs()

    def _job_log(self, job: jobs.Job, line: str) -> None:
        job.log.append(line)
        if job.id == self.displayed_job_id:
            self.query_one("#job_log", RichLog).write(line)

    def _tick(self) -> None:
        if any(j.status == jobs.Status.RUNNING for j in self.jobs):
            self._refresh_jobs()  # refresh the live elapsed time

    def _refresh_jobs(self) -> None:
        table = self.query_one("#jobs_table", DataTable)
        table.clear()
        for job in self.jobs:
            if job.status == jobs.Status.RUNNING and job.started_at:
                detail = f"running {_elapsed(time.time() - job.started_at)}"
            else:
                detail = job.detail
            table.add_row(_STATUS_GLYPH[job.status], job.model, _tasks_display(job.tasks), detail)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.control.id != "jobs_table":
            return
        idx = event.cursor_row
        if 0 <= idx < len(self.jobs):
            job = self.jobs[idx]
            self.displayed_job_id = job.id
            log = self.query_one("#job_log", RichLog)
            log.clear()
            for line in job.log:
                log.write(line)
