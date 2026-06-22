""" Runner interface - one benchmark track implements run() """

from abc import ABC, abstractmethod

from clinical_llm_bench.config import ModelConfig


class Runner(ABC):
    """A benchmark track. Subclass it, register with @runner(name), implement run()"""

    name: str  # set by the @runner decorator

    @abstractmethod
    def run(self, model: ModelConfig, tasks: list[str], batch: int, device: str) -> dict:
        """Evaluate `model` on `tasks` at the given batch/device; return a results dict"""
        ...
