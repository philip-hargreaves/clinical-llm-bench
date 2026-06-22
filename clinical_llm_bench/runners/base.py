""" Runner interface - one benchmark track implements run() """

from abc import ABC, abstractmethod

from clinical_llm_bench.config import ModelConfig


class Runner(ABC):
    """Abstract base for a benchmark track - tracks implement run() and register with @runner(name)"""

    name: str  # set by the @runner decorator

    @abstractmethod
    def run(
        self,
        model: ModelConfig,
        tasks: list[str],
        batch: int,
        device: str,
        num_fewshot: int,
    ) -> dict:
        """Evaluate `model` on `tasks`; return a results dict"""
        ...
