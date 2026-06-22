""" Runner registry - @runner(name) registers a track, get(name) returns it """

from clinical_llm_bench.runners.base import Runner

RUNNERS: dict[str, type[Runner]] = {}


def runner(name: str):
    """Class decorator: register a Runner subclass under `name`."""

    def deco(cls: type[Runner]) -> type[Runner]:
        cls.name = name
        RUNNERS[name] = cls
        return cls

    return deco


def get(name: str) -> Runner:
    """Instantiate the runner registered under `name`"""
    try:
        return RUNNERS[name]()
    except KeyError:
        available = ", ".join(sorted(RUNNERS)) or "(none)"
        raise KeyError(f"unknown track '{name}'. Available: {available}") from None
