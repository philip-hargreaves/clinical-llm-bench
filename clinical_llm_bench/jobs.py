""" Benchmark job model and execution (UI-agnostic) """

import logging
from dataclasses import dataclass, field
from enum import Enum

import clinical_llm_bench.runners  # noqa: F401  (populate the runner registry)
from clinical_llm_bench import config, registry, results


class Status(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    id: int
    model: str
    track: str
    tasks: str
    num_fewshot: int
    device: str
    batch: int | None = None
    status: Status = Status.QUEUED
    detail: str = ""
    result_path: str | None = None
    log: list[str] = field(default_factory=list)


class _CallbackHandler(logging.Handler):
    """Forward each log record's message to a callback (for the live log pane)."""

    def __init__(self, cb):
        super().__init__()
        self.cb = cb

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.cb(record.getMessage())
        except Exception:
            pass


def run_job(config_path: str, job: Job, log_cb) -> None:
    """Execute one job end to end: resolve, run the track, save. Mutates `job`."""
    job.status = Status.RUNNING
    handler = _CallbackHandler(log_cb)
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    prev_level = root.level
    root.addHandler(handler)
    if prev_level > logging.INFO:
        root.setLevel(logging.INFO)
    try:
        cfg = config.load(config_path)
        model = config.get_model(cfg, job.model)
        spec = job.tasks.split(",") if "," in job.tasks else job.tasks
        tasks = config.resolve_tasks(cfg, spec)
        batch = config.resolve_batch(cfg, model, job.batch)
        device = job.device or cfg.device
        job.detail = f"batch {batch}, running..."
        res = registry.get(job.track).run(model, tasks, batch, device, job.num_fewshot)
        path = results.save(res, cfg.results_dir, model.name, job.track)
        job.result_path = str(path)
        job.status = Status.DONE
        job.detail = f"saved -> {path}"
    except Exception as e:
        job.status = Status.FAILED
        job.detail = f"{type(e).__name__}: {e}"
        log_cb(f"ERROR {e}")
    finally:
        root.removeHandler(handler)
        root.setLevel(prev_level)
