# clinical-llm-bench

Benchmark CLI for on-device clinical LLMs on Intel OpenVINO (iGPU / NPU).

Models, task presets, and defaults live in `bench.yaml`. Models can also be
auto-discovered from a directory. Results are saved as JSON.

## Install

```powershell
pip install -e .
```

## Usage

```powershell
bench run med42-8b --tasks med9        # run the knowledge suite, save results
bench run med42-8b --tasks quick       # one task (pubmedqa), for a quick check
bench list models                      # models in bench.yaml
bench list tasks                       # task presets
bench models scan                      # OpenVINO models found in model_dirs
bench tui                              # interactive UI
```

Flags: `--track`, `--batch`, `--device`, `--num-fewshot`, `--config`.

## Config (`bench.yaml`)

- `defaults` - device, batch, max_seq, num_fewshot, the iGPU alloc cap.
- `model_dirs` - directories scanned for OpenVINO models (`vocab` read from each
  `config.json`).
- `task_presets` - named task sets (`med9`, `mmlu_med`, `quick`).
- `models` - optional annotations (role, contaminated tasks, batch override) for
  discovered models.

Batch defaults to `auto-safe`: the largest batch whose logits tensor stays under
the GPU's ~4 GB single-allocation cap. Set a number to override; `gpu_large_allocations`
lifts the cap.

## Tracks

- Knowledge: MedQA, MedMCQA, PubMedQA, MMLU-medical (via lm-eval).
- Summarisation: not yet.

A new track is one file in `clinical_llm_bench/runners/`.
