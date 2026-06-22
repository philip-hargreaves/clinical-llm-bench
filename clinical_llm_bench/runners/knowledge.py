""" Knowledge track - multiple-choice medical QA via lm-eval on OpenVINO """

import json
import logging
import os
import tempfile

from clinical_llm_bench.config import ModelConfig
from clinical_llm_bench.registry import runner
from clinical_llm_bench.runners.base import Runner

log = logging.getLogger(__name__)


@runner("knowledge")
class KnowledgeRunner(Runner):
    """Log-likelihood MC scoring (MedQA, MedMCQA, PubMedQA, MMLU-medical, ...)."""

    def run(
        self,
        model: ModelConfig,
        tasks: list[str],
        batch: int,
        device: str,
        num_fewshot: int,
    ) -> dict:
        # lm-eval's medical tasks load via dataset scripts so needs to trust-remote-code
        os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        import lm_eval
        from lm_eval.models.optimum_lm import OptimumLM

        ov_config = self._large_alloc_config() if model.gpu_large_allocations else None

        log.info(
            "knowledge: %s on %s | tasks=%s batch=%d %d-shot%s",
            model.name, device, ",".join(tasks), batch, num_fewshot,
            " large-alloc" if ov_config else "",
        )

        lm = OptimumLM(
            pretrained=model.path,
            device=device,
            batch_size=batch,
            **({"ov_config": ov_config} if ov_config else {}),
        )
        res = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=num_fewshot)
        return res["results"]

    @staticmethod
    def _large_alloc_config() -> str:
        """Write the GPU large-allocations flag to a temp JSON as lm-eval requires a path."""
        fd, path = tempfile.mkstemp(prefix="ov_gpu_largealloc_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}, f)
        return path
