# clinical-llm-bench

A configurable, extensible benchmark CLI for evaluating on-device clinical LLMs
running on Intel OpenVINO (iGPU / NPU).

You describe models, task sets, and defaults once in `bench.yaml`; the tool runs
the benchmarks and saves results. Adding a model or a task preset is a YAML edit;
adding a whole new benchmark *track* (knowledge, summarisation, ...) is one new
file, no changes to existing code.

## Status

Early development. Tracks are landing one at a time:

- [ ] Knowledge track (MedQA, MedMCQA, PubMedQA, MMLU-medical via lm-eval)
- [ ] Summarisation track (PriMock57, ACI-Bench, MTS-Dialog)

## Install

```powershell
pip install -e .
```

## Usage

Coming with the CLI commit. The headline command will be:

```powershell
bench run medgemma-27b --tasks med9
```
