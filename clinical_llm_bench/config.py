""" Load bench.yaml into typed config and resolve batch/device """

import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from clinical_llm_bench import discovery, state

log = logging.getLogger(__name__)

AUTO_SAFE = "auto-safe"
BYTES_PER_FLOAT = 4  # logits are float32

_DEFAULTS = {
    "device": "GPU.0",
    "results_dir": "./results",
    "batch": AUTO_SAFE,
    "alloc_cap_bytes": 4_294_959_104,
    "gpu_large_allocations": False,
    "max_seq": 1100,
    "num_fewshot": 0,
}


class ModelConfig(BaseModel):
    """One model entry with defaults"""

    model_config = ConfigDict(extra="forbid")

    name: str
    path: str
    vocab: int | None = Field(default=None, gt=0)  # auto-read from config.json when omitted
    role: str = "candidate"
    contaminated: list[str] = []
    batch: int | str = AUTO_SAFE
    gpu_large_allocations: bool = False


class BenchConfig(BaseModel):
    """Parsed bench.yaml: global run settings plus every model and task preset"""

    device: str
    results_dir: str
    max_seq: int = Field(gt=0)
    alloc_cap_bytes: int = Field(gt=0)
    num_fewshot: int = Field(ge=0)
    default_batch: int | str
    default_large_alloc: bool
    models: dict[str, ModelConfig]
    task_presets: dict[str, list[str]] = {}
    model_dirs: list[str] = []  # directories scanned for OpenVINO models


def safe_batch(vocab: int, max_seq: int, alloc_cap_bytes: int) -> int:
    """Largest batch that keeps the logits tensor under the alloc cap"""

    per_item = max_seq * vocab * BYTES_PER_FLOAT
    return max(1, alloc_cap_bytes // per_item) # 1 may be a real fit or "nothing fits" (resolve_batch checks)


def load(path: str | Path = "bench.yaml") -> BenchConfig:
    """Read, parse, validate bench.yaml; load defaults into every model."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"bench config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(raw).__name__}")

    defaults = {**_DEFAULTS, **(raw.get("defaults") or {})}
    inherited = {  # the only defaults a model entry can inherit
        "batch": defaults["batch"],
        "gpu_large_allocations": defaults["gpu_large_allocations"],
    }

    models = {
        name: ModelConfig(name=name, **{**inherited, **entry})
        for name, entry in (raw.get("models") or {}).items()
    }
    # model_dirs = those in bench.yaml + those added via the TUI (state file), deduped
    yaml_dirs = [str(d) for d in (raw.get("model_dirs") or [])]
    model_dirs = list(dict.fromkeys(yaml_dirs + state.get_dirs(path)))
    if not models and not model_dirs:
        raise ValueError(f"{path}: need at least one of 'models' or 'model_dirs'")

    return BenchConfig(
        device=defaults["device"],
        results_dir=defaults["results_dir"],
        max_seq=defaults["max_seq"],
        alloc_cap_bytes=defaults["alloc_cap_bytes"],
        num_fewshot=defaults["num_fewshot"],
        default_batch=defaults["batch"],
        default_large_alloc=defaults["gpu_large_allocations"],
        models=models,
        task_presets=raw.get("task_presets") or {},
        model_dirs=model_dirs,
    )


def get_model(cfg: BenchConfig, name: str) -> ModelConfig:
    """Look up a model by name; fall back to discovery, and resolve vocab from disk."""
    if name in cfg.models:
        return _resolve_vocab(cfg.models[name])

    discovered = {dm.name: dm for dm in discovery.scan(cfg.model_dirs)}
    if name in discovered:
        dm = discovered[name]
        # if a bench.yaml entry points at the same folder, use it - it carries the
        # annotations (batch, gpu_large_allocations, contaminated) the bare folder lacks
        yaml_by_path = {str(Path(m.path)): m for m in cfg.models.values()}
        annotated = yaml_by_path.get(str(Path(dm.path)))
        if annotated is not None:
            return _resolve_vocab(annotated)
        return _resolve_vocab(
            ModelConfig(
                name=dm.name,
                path=dm.path,
                vocab=dm.vocab,
                batch=cfg.default_batch,
                gpu_large_allocations=cfg.default_large_alloc,
            )
        )

    available = ", ".join(sorted(set(cfg.models) | set(discovered))) or "(none)"
    raise KeyError(f"unknown model '{name}'. Available: {available}")


def _resolve_vocab(model: ModelConfig) -> ModelConfig:
    """Fill vocab from the model's config.json when not set in bench.yaml."""
    if model.vocab is not None:
        return model
    vocab = discovery.read_vocab(model.path)
    if vocab is None:
        raise ValueError(
            f"model '{model.name}': no vocab in bench.yaml and none readable from "
            f"{model.path}\\config.json"
        )
    return model.model_copy(update={"vocab": vocab})


def resolve_tasks(cfg: BenchConfig, spec: str | list[str]) -> list[str]:
    """Expand a preset name to its task list; pass through raw task names/lists."""
    if isinstance(spec, str):
        if spec in cfg.task_presets:
            return list(cfg.task_presets[spec])
        return [spec]  # a single raw task id
    # a list: expand any presets within it, keep raw ids
    out: list[str] = []
    for item in spec:
        out.extend(cfg.task_presets[item] if item in cfg.task_presets else [item])
    return out


def resolve_batch(
    cfg: BenchConfig, model: ModelConfig, cli_override: int | None = None
) -> int:
    """Precedence: CLI --batch > model.batch (if int) > auto-safe.

    Warns (but respects) a batch whose worst-case tensor exceeds the alloc cap
    while large allocations are off - the run may OOM.
    """
    if cli_override is not None:
        batch = int(cli_override)
    elif isinstance(model.batch, int):
        batch = model.batch
    else:  # "auto-safe" (or any non-int sentinel)
        batch = safe_batch(model.vocab, cfg.max_seq, cfg.alloc_cap_bytes)

    tensor_bytes = batch * cfg.max_seq * model.vocab * BYTES_PER_FLOAT
    if tensor_bytes > cfg.alloc_cap_bytes and not model.gpu_large_allocations:
        cap_gb = cfg.alloc_cap_bytes / 1e9
        need_gb = tensor_bytes / 1e9
        log.warning(
            "%s: batch %d needs ~%.1f GB (cap ~%.1f GB) at max_seq %d with "
            "gpu_large_allocations off - run may OOM. Lower the batch or set "
            "gpu_large_allocations: true.",
            model.name, batch, need_gb, cap_gb, cfg.max_seq,
        )
    return batch
