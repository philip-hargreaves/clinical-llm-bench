""" Save benchmark results to results/<model>-<track>.json """

import json
from pathlib import Path


def save(results: dict, results_dir: str, model_name: str, track: str) -> Path:
    """Write `results` to results_dir/<model>-<track>.json; return the path."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}-{track}.json"
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return path
