# IoY Translator Research

Research framework for real-time Japanese–Vietnamese speech-to-text translation (SimulST).

## Research Objectives

- Compare streaming ASR plus machine translation with a direct speech translation model.
- Evaluate Japanese to Vietnamese and Vietnamese to Japanese separately.
- Measure quality, latency, stability and resource use to identify models and streaming policies for IoY meetings.

## Research Architecture

```mermaid
flowchart TD
    A[Audio stream or real-time replay] --> B[Streaming ASR]
    B --> C[Incremental MT]
    C --> E[Translation events]
    A --> D[Direct simultaneous ST model]
    D --> E
    E --> F[Shared evaluator]
    G[Reference translations and transcripts] --> F
    F --> H[Quality, latency, stability, resources]
```

| Pipeline | Input → output | Purpose |
|---|---|---|
| Cascade | Audio → source transcript → translation | Modular baseline for isolating ASR and MT errors |
| Direct | Audio → translated text | Single-model streaming benchmark |
| Offline | Complete audio or transcript → translation | Full-context quality reference |
| Hybrid (optional) | Audio → ASR-assisted direct ST | Investigate synchronized ASR and translation decoders after baselines |

Both streaming architectures use the same event contract and evaluation harness to compare speed and accuracy.

## Experiment Plan

| ID | Experiment | Purpose |
|---|---|---|
| [E01](docs/run-experiments.md#e01-asr-only) | ASR only | Compare Japanese and Vietnamese transcription accuracy and processing speed |
| [E01b](docs/run-experiments.md#e01b-code-switching-asr-planned) | Code-switching ASR (planned) | Evaluate bilingual utterances in Japanese–English and Vietnamese–English with WER, CER and LaBSE-based SAER |
| E02 | MT with gold source transcript | Isolate MT quality without ASR errors |
| E03 | Offline ASR → MT | Cascade reference |
| E04 | Offline direct ST | Direct reference |
| E05 | Streaming ASR → MT | Cascade baseline |
| E06 | Direct streaming ST | Single-model baseline |
| E07 | Policy/chunk sweep | Quality–latency–stability trade-off |
| E08 | IoY meeting domain | Robustness, terminology, critical errors |
| E09 | Concurrent sessions | Throughput, resources and deployment cost |

## Documentation

- [Environment setup](docs/run-experiments.md#environment-setup) covers creating the IoY and Haas environments with pip or uv.
- [Run experiments](docs/run-experiments.md#e01-asr-only) covers running and scoring E01.
- [Datasets](docs/datasets.md) lists data sources, splits and the planned meeting benchmark.
- [Metrics](docs/metrics.md) defines what to measure and how to compare runs.
- [Research roadmap](docs/research-roadmap.md) tracks phases, candidate models and the streaming contract.

## Repository Layout

- `configs/` holds experiment, dataset, model and policy settings.
- `src/ioy_research/` contains dataset loaders, model adapters, pipelines, benchmark runners and scorers.
- `scripts/` provides command-line entry points.
- `data/` holds raw data and generated manifests. `results/` holds local run artifacts.
- `docs/` contains experiment guides and research notes.
