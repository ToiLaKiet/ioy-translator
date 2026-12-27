# Research Roadmap

- [x] Phase 1 — Python/uv project, typed adapter interfaces, dataset manifests, FLEURS ingestion.
- [ ] Phase 2 — Offline ASR, MT and ST baselines and quality evaluation.
- [ ] Phase 3 — Real-time replay, event logging, streaming cascade and direct ST.
- [ ] Phase 4 — Latency/stability metrics and matched comparisons in both directions.
- [ ] Phase 5 — Streaming policy ablations and IoY meeting benchmark.
- [ ] Phase 6 — Deployment profiling and production integration recommendation.

**Initial milestone.** Reproduce an end-to-end run for E05 and E06 on matched FLEURS test samples, with both translation directions, complete event logs, quality and latency metrics, and no future-audio leakage.

The proposed stack includes Python, uv, PyTorch, Transformers, Datasets, SimulEval, SacreBLEU, COMET, Hydra, pytest, FFmpeg and Matplotlib. Finalize CLI commands and dependencies during implementation. Add MLflow and serving optimizations as needed.

## Code-Switching ASR After E01

- [ ] E01b — Evaluate Japanese–English and Vietnamese–English utterances with the same scoring protocol. Start with an offline transcription baseline, then replay the same test clips for models with streaming support. [Experiment plan](run-experiments.md#e01b-code-switching-asr-planned)

## Candidate Models

| Model / system | Role | Notes |
|---|---|---|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | E01 Japanese ASR baseline | Japanese only. Supports `verbatim` offline and native streaming on `ja_jp`. |
| [Multilingual Whisper `small`](https://huggingface.co/Systran/faster-whisper-small) | Planned E01 Vietnamese ASR baseline | Offline Vietnamese transcription on `vi_vn`. CER and WER are pending. |
| Whisper with a streaming wrapper (e.g., SimulStreaming) | Streaming ASR candidate | Evaluate on the target language after establishing the offline baseline. |
| M2M100 | MT baseline | Evaluate direct JA–VI and VI–JA |
| NLLB-200 | MT research baseline | Non-commercial model license |
| Qwen3 | Optional MT comparison | Evaluate context handling and inference cost |
| SeamlessM4T v2 | Offline direct ST reference | Research checkpoint; verify license |
| SeamlessStreaming | Direct streaming ST | 2.5B; non-commercial model license |
| GPT-Realtime-Translate | Hosted direct-streaming API comparison | Japanese/Vietnamese support; measure network and API latency |

Verify checkpoint language support, revisions, licensing and availability. Confirm commercial rights before deployment. Evaluate optional hosted APIs as black boxes.

## Streaming Contract

Each adapter receives only audio available up to the current time and produces ordered translation events. Pipeline state is isolated per session. Japanese and Vietnamese word order can delay critical meaning, such as negation, so the event contract tracks both provisional and committed text.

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

Each streaming adapter implements `start()`, `stream(audio_chunks)`, `finalize()` and `reset()`.

- Never silently revise committed text.
- Preserve timestamps for all updates, including revisions.
- Record final text or append-only deltas as emitted by the model.
- Use a canonical audio format such as 16 kHz mono PCM. Resample inside the adapter as required.
- Test continuous input, silence, long utterances, and session reset.
- Benchmark fixed chunk sizes (250/500/1,000 ms), wait-k where supported, local agreement, and re-translation. Native streaming policies should remain intact unless the experiment explicitly changes them.

## Planned E05 Configuration

The configuration below is a proposed schema for the streaming cascade. See the [run guide](run-experiments.md) for commands available today.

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

Planned runs save `config.yaml`, `events.jsonl`, `predictions.jsonl`, `metrics.json` and `environment.json`. Record the model and dataset revisions, hardware, Git commit and random seed. Store aggregate tables and plots under `results/summary/`.

## References

- [SeamlessStreaming](https://github.com/facebookresearch/seamless_communication/blob/main/docs/streaming/README.md)
- [IWSLT Simultaneous Translation](https://iwslt.org/2024/simultaneous)
- [Direct ST with synchronized streaming ASR](https://arxiv.org/abs/2106.06636)
- [Realtime Translation API](https://developers.openai.com/api/docs/guides/realtime-translation)
