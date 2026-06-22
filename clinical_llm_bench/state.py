""" Local UI state (TUI-added model_dirs) in .bench-state.json next to the config.

Kept out of bench.yaml so the hand-written, commented config is never rewritten.
"""

import json
from pathlib import Path

STATE_NAME = ".bench-state.json"


def state_path(config_path: str | Path) -> Path:
    return Path(config_path).resolve().parent / STATE_NAME


def _read(config_path: str | Path) -> dict:
    p = state_path(config_path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _write(config_path: str | Path, data: dict) -> None:
    state_path(config_path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_dirs(config_path: str | Path) -> list[str]:
    return list(_read(config_path).get("model_dirs", []))


def add_dir(config_path: str | Path, path: str) -> None:
    data = _read(config_path)
    dirs = data.get("model_dirs", [])
    path = str(Path(path))
    if path not in dirs:
        dirs.append(path)
    data["model_dirs"] = dirs
    _write(config_path, data)


def remove_dir(config_path: str | Path, path: str) -> None:
    data = _read(config_path)
    data["model_dirs"] = [d for d in data.get("model_dirs", []) if d != path]
    _write(config_path, data)
