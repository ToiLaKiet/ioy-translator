# IoY Translator Research

Research framework for real-time Japanese–Vietnamese speech-to-text translation (Simultaneous Speech Translation, SimulST).


## 1. Research Objectives

- Translate continuous audio into target-language text while the speaker is still speaking.
- Compare a streaming ASR + Machine Translation (MT) cascade against direct, single-model speech translation.
- Measure translation quality, latency, output stability, and resource consumption together.
- Evaluate both directions independently: `ja → vi` and `vi → ja`.
- Identify models and streaming policies suitable for IoY Translator meetings.

Word-by-word immediate translation is not guaranteed: Japanese and Vietnamese differ in word order, and critical meaning (e.g., negation) may arrive late. Output must distinguish provisional text from committed text.

## 2. Research Architecture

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
| Cascade | Audio → source transcript → translation | Modular baseline; isolate ASR and MT errors |
| Direct | Audio → translated text | Single-model streaming benchmark |
| Offline | Complete audio or transcript → translation | Quality reference, not a real-time competitor |
| Hybrid (optional) | Audio → ASR-assisted direct ST | Investigate synchronized ASR and translation decoders after baselines |

Both streaming architectures must use the same event contract and evaluation harness. Do not assume that direct ST is necessarily faster or more accurate.

## 3. Repository Structure

```text
ioy-translator/
├── configs/
│   ├── models/              # Model IDs, revisions, precision, device
│   ├── datasets/            # Dataset sources, versions, splits
│   ├── policies/            # Decoding and commit policies
│   └── experiments/         # Reproducible experiment configurations
├── data/
│   ├── raw/                 # Original data (not committed)
│   ├── processed/           # Normalized audio and references
│   └── manifests/           # Dataset records and split IDs
├── src/ioy_research/
│   ├── core/                # Interfaces, schemas, registry
│   ├── models/
│   │   ├── asr/             # Streaming ASR adapters
│   │   ├── mt/              # Text translation adapters
│   │   └── direct_st/       # Direct speech translation adapters
│   ├── pipelines/
│   │   ├── base.py
│   │   ├── cascade.py
│   │   ├── direct.py
│   │   └── offline.py
│   ├── streaming/           # Chunking, buffering, read/write, stability
│   ├── datasets/            # FLEURS, FLORES, IoY adapters
│   ├── evaluation/          # Quality, latency, stability, resources
│   └── benchmarking/        # Audio replay, experiment runner, profiling
├── scripts/                 # Prepare data, run experiments, summarize
├── notebooks/               # Exploratory analysis only
├── tests/                   # Unit and integration tests
├── results/                 # Run artifacts (not committed by default)
├── docs/                    # Experiment notes and findings
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## 4. Streaming Contract

Each adapter receives only audio available up to the current time and produces ordered translation events. Pipeline state is isolated per session.

```python
@dataclass
class TranslationEvent:
    session_id: str
    sequence_id: int
    source_audio_ms: float    # Audio consumed at emission
    elapsed_ms: float         # Monotonic wall time since stream start
    source_text: str | None   # Optional for direct ST
    committed_text: str       # Stable target-language prefix
    partial_text: str         # Revisable target-language suffix
    is_final: bool
```

Required lifecycle: `start()`, `stream(audio_chunks)`, `finalize()`, `reset()`.

- Never silently revise committed text.
- Preserve timestamps for all updates, including revisions.
- For models that return only final text or append-only deltas, record their actual behaviour rather than fabricating partial outputs.
- Maintain a canonical audio format (e.g., mono PCM at 16 kHz); resample to the model's required format inside each adapter.
- Test continuous input, silence, long utterances, and session reset.
- Benchmark fixed chunk sizes (250/500/1,000 ms), wait-k where supported, local agreement, and re-translation. Native streaming policies should remain intact unless the experiment explicitly changes them.

## 5. Candidate Models

| Model / system | Role | Notes |
|---|---|---|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | E01 Japanese ASR baseline | `verbatim`, offline or native streaming |
| Whisper + streaming wrapper (e.g., SimulStreaming) | ASR baseline | Transcribe Japanese/Vietnamese; native Whisper translation is into English |
| M2M100 | MT baseline | Evaluate direct JA–VI and VI–JA |
| NLLB-200 | MT research baseline | Non-commercial model license |
| Qwen3 | Optional MT comparison | Evaluate context handling and inference cost |
| SeamlessM4T v2 | Offline direct ST reference | Research checkpoint; verify license |
| SeamlessStreaming | Direct streaming ST | 2.5B; non-commercial model license |
| GPT-Realtime-Translate | Hosted direct-streaming API comparison | Japanese/Vietnamese support; measure network and API latency |

Verify checkpoint-specific language support, model revisions, license terms, and availability before implementation. Research-only models must not be assumed eligible for commercial deployment. Hosted APIs are evaluated as black boxes and are optional.

## 6. Datasets

| Dataset | Modality | Usage |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Speech + parallel text | Primary ASR and speech translation evaluation: `ja_jp`, `vi_vn` |
| [FLORES](https://github.com/facebookresearch/flores) | Parallel text | Isolate MT quality: `jpn_Jpan`, `vie_Latn` |
| [JaViCorpus](https://github.com/ngovinhtn/JaViCorpus) | Parallel text | Optional training / adaptation |
| [VNJPTranslate](https://huggingface.co/datasets/haiFrHust/VNJPTranslate) | Parallel text | Optional training after data quality and license review |
| IoY Meeting Benchmark (to collect) | Natural speech + transcript + translation | Product-domain evaluation |

For FLEURS, join verified parallel sentence IDs, not row positions. FLORES and FLEURS overlap in source content; do not treat them as independent evidence or let held-out content leak into training. Keep train/dev/test splits fixed, with speaker/session separation where possible.

Proposed internal benchmark: 500 held-out utterances across general conversation, IT/technical meetings, company terminology, names/numbers/dates, and negation/ambiguity; balance both directions. Extend with long-form meetings, background noise, pauses and code-switching. Collect recordings with consent and remove sensitive information.

Manifest fields (JSONL): `id`, `audio_path`, `duration_ms`, `source_lang`, `target_lang`, `source_text`, `target_text`, `split`, `speaker_id` (when available).

## 7. Evaluation

| Category | Metrics |
|---|---|
| ASR | Japanese CER; Vietnamese WER with documented segmentation; entity accuracy |
| Translation quality | SacreBLEU (JA target: ja-mecab), chrF, COMET (validate JA–VI suitability), terminology accuracy, critical error rate |
| Streaming latency | First meaningful text latency (TTFT), first commit latency, AL, LAAL, ATD, finalization delay |
| Stability | Normalized Erasure, revision rate, committed-prefix violations, update intervals |
| Performance | Computation-aware RTF, p50/p95 inference latency, peak VRAM/RAM, concurrency, API cost/minute |

Use [SimulEval](https://github.com/facebookresearch/SimulEval) for applicable standard simultaneous metrics. Document exact scoring versions, units, tokenization and alignment. For revisable outputs, compute stability from full event logs and explicitly define final/committed token timing for latency metrics; do not treat transient tokens as stable translations.

### Fair benchmarking protocol

1. Replay source audio at real-time pace; never reveal future samples.
2. Evaluate the same fixed test manifest and directions across equivalent audio pipelines.
3. Run on the same hardware for local models; document model precision, warm-up, batch size and network conditions for APIs.
4. Report computation-aware latency, and distinguish it from policy-only latency.
5. Report mean/p50/p95 where relevant, failure rates, and separate JA→VI / VI→JA results.
6. Compare quality–latency Pareto frontiers; use stability and resource metrics as additional constraints. Do not rank models by BLEU alone.

## 8. Experiment Plan

| ID | Experiment | Purpose |
|---|---|---|
| E01 | ASR only | Compare transcription quality |
| E02 | MT with gold source transcript | Isolate MT quality without ASR errors |
| E03 | Offline ASR → MT | Cascade reference |
| E04 | Offline direct ST | Direct reference |
| E05 | Streaming ASR → MT | Cascade baseline |
| E06 | Direct streaming ST | Single-model baseline |
| E07 | Policy/chunk sweep | Quality–latency–stability trade-off |
| E08 | IoY meeting domain | Robustness, terminology, critical errors |
| E09 | Concurrent sessions | Throughput, resources and deployment cost |

Example configuration (proposed schema):

```yaml
experiment: E05
dataset:
  name: fleurs
  split: test
  source_lang: ja
  target_lang: vi
pipeline:
  type: cascade
  asr: whisper_streaming
  mt: m2m100
streaming:
  chunk_ms: 500
  policy: local_agreement
  agreement_steps: 2
benchmark:
  realtime_replay: true
  concurrency: 1
```

Each run writes `config.yaml`, `events.jsonl`, `predictions.jsonl`, `metrics.json`, and `environment.json` to `results/<run_id>/`. Include model/dataset revisions, hardware, Git commit, and random seed. Store aggregate comparison tables and plots under `results/summary/`.

### E01 ASR benchmark

`datasets/fleurs/` contains the loader and the standalone reference export. The E01 runner saves the effective config, Parquet checksum, selected references, and predictions. Live runs also save their event log. Pass a run name to store its files under `results/E01/<run_name>/`.

To regenerate the standalone FLEURS reference manifest, run `uv run --group asr-run python -m ioy_research.datasets.fleurs.normalize_asr` from the repo root.

For an HTTP ASR endpoint, edit `configs/experiments/e01_openapi.toml` with its full URL, model and field names. The runner posts one PCM16 WAV per clip as multipart form data. It reads the transcript from the configured JSON field and reuses the same HTTP client. Set `token_env` to the name of an environment variable for a bearer token.

```bash
uv run --group asr-run python scripts/e01.py run configs/experiments/e01_openapi.toml api-validation --split validation --limit 10
uv run --group asr-eval python scripts/e01.py score api-validation
```

For Haas, place the checkpoint at the path in `configs/experiments/e01_haas.toml` and run the same entry point from the Haas environment. Use `--mode stream --split validation --limit 10` for a real-time smoke test and give its run name to `e01.py score`. The score command reads the run manifest and event log and writes `metrics.json` next to the predictions. [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) · [Checkpoint revision](https://huggingface.co/third-intelligence/Haas-ja-v1.5/tree/47249ad)

```bash
PYTHONPATH=src /path/to/haas-env/bin/python scripts/e01.py run configs/experiments/e01_haas.toml haas-offline-test
```

To use an existing Python callable, set `backend = "function"` and `entrypoint = "your_module:transcribe"` in `[asr]`. The callable takes mono float32 audio with keyword arguments `sample_rate` and `language`, and returns a transcript string. For live ASR, set `stream_entrypoint = "your_module:start_stream"` and use `--mode stream`. That callable receives `sample_rate` and `language` and returns a session. Its `push(samples)` yields `(committed_text, partial_text)` snapshots and its `finish()` returns the final snapshot. The runner controls when each audio block arrives.

## 9. Implementation Roadmap

- [x] Phase 1 — Python/uv project, typed adapter interfaces, dataset manifests, FLEURS ingestion.
- [ ] Phase 2 — Offline ASR, MT and ST baselines; quality evaluation.
- [ ] Phase 3 — Real-time replay, event logging, streaming cascade and direct ST.
- [ ] Phase 4 — Latency/stability metrics and matched comparisons in both directions.
- [ ] Phase 5 — Streaming policy ablations and IoY meeting benchmark.
- [ ] Phase 6 — Deployment profiling and production integration recommendation.

**Initial milestone:** A reproducible end-to-end run for E05 and E06 on matched FLEURS test samples, with both translation directions, complete event logs, quality and latency metrics, and no future-audio leakage.

Suggested stack: Python, uv, PyTorch, Transformers, Datasets, SimulEval, SacreBLEU, COMET, Hydra, pytest, FFmpeg, Matplotlib. Add MLflow and serving optimizations when needed. CLI commands and dependencies should be finalized during implementation.

## References

- [SeamlessStreaming](https://github.com/facebookresearch/seamless_communication/blob/main/docs/streaming/README.md)
- [IWSLT Simultaneous Translation](https://iwslt.org/2024/simultaneous)
- [SimulEval paper](https://arxiv.org/abs/2007.16193)
- [Re-translation vs. Streaming](https://arxiv.org/abs/2004.03643)
- [Length-Adaptive Average Lagging](https://arxiv.org/abs/2206.05807)
- [Direct ST with synchronized streaming ASR](https://arxiv.org/abs/2106.06636)
- [Realtime Translation API](https://developers.openai.com/api/docs/guides/realtime-translation)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)
