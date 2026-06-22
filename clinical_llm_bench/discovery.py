""" Discover OpenVINO models on disk - scan dirs, read vocab/arch from config.json """

import json
import logging
from pathlib import Path

from pydantic import BaseModel

log = logging.getLogger(__name__)

OV_MARKER = "openvino_model.xml"  # a folder with this is an OpenVINO model


class DiscoveredModel(BaseModel):
    """A model found on disk. vocab/arch are None if config.json is missing/unreadable."""

    name: str
    path: str
    vocab: int | None = None
    arch: str | None = None


def scan(dirs: list[str]) -> list[DiscoveredModel]:
    """Find OpenVINO model folders under each directory (deduped by folder name)."""
    found: dict[str, DiscoveredModel] = {}
    for d in dirs:
        root = Path(d)
        if not root.is_dir():
            log.warning("model dir not found: %s", d)
            continue
        for xml in root.rglob(OV_MARKER):
            folder = xml.parent
            if folder.name in found:
                continue  # first match wins
            vocab, arch = _read_config(folder)
            found[folder.name] = DiscoveredModel(
                name=folder.name, path=str(folder), vocab=vocab, arch=arch
            )
    return list(found.values())


def read_vocab(model_path: str | Path) -> int | None:
    """vocab_size from a model folder's config.json, or None if unavailable."""
    vocab, _ = _read_config(Path(model_path))
    return vocab


def _read_config(folder: Path) -> tuple[int | None, str | None]:
    """Pull vocab_size and architecture from a model's config.json, if present."""
    cfg = folder / "config.json"
    if not cfg.is_file():
        return None, None
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None
    arch = (data.get("architectures") or [None])[0]
    return data.get("vocab_size"), arch
