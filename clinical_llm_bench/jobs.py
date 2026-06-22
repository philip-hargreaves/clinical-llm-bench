""" Benchmark job model, persistence, and the subprocess command for one run.

A job runs as a child process (the `bench run` CLI), so it can be cancelled by
terminating the process and a native crash can't take the TUI down with it.
"""

import json
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

JOBS_NAME = ".bench-jobs.json"


class Status(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # was running/queued when the app last closed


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
    started_at: float | None = None
    ended_at: float | None = None
    log: list[str] = field(default_factory=list)


def build_command(config_path: str, job: Job) -> list[str]:
    """argv to run this job as a subprocess via the CLI."""
    cmd = [
        sys.executable, "-m", "clinical_llm_bench.cli", "run", job.model,
        "--track", job.track,
        "--tasks", job.tasks,
        "--num-fewshot", str(job.num_fewshot),
        "--config", config_path,
        "--verbose",
    ]
    if job.device:
        cmd += ["--device", job.device]
    if job.batch is not None:
        cmd += ["--batch", str(job.batch)]
    return cmd


def _jobs_path(config_path: str) -> Path:
    return Path(config_path).resolve().parent / JOBS_NAME


def save_jobs(config_path: str, jobs: list[Job]) -> None:
    data = []
    for j in jobs:
        d = asdict(j)
        d["status"] = j.status.value
        data.append(d)
    _jobs_path(config_path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_jobs(config_path: str) -> list[Job]:
    p = _jobs_path(config_path)
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    out = []
    for d in raw:
        status = Status(d.get("status", Status.INTERRUPTED.value))
        if status in (Status.RUNNING, Status.QUEUED):
            status = Status.INTERRUPTED  # the process didn't survive the restart
        d["status"] = status
        out.append(Job(**d))
    return out
