# Evaluation Metrics

| Category | Metrics |
|---|---|
| ASR (E01) | WER, CER, Word Accuracy, inverse real-time factor (RTFx), Processing Lag |
| Translation quality | SacreBLEU (`ja-mecab` for Japanese output), chrF, COMET (validate suitability for JA–VI), terminology accuracy, critical error rate |
| Streaming translation latency | First meaningful text latency (TTFT), first commit latency, AL, LAAL, ATD, finalization delay |
| Streaming translation stability | Normalized Erasure, revision rate, committed-prefix violations, update intervals |
| Translation performance | Computation-aware RTF, p50/p95 inference latency, peak VRAM/RAM, concurrency, API cost per minute |

## E01 Scoring

- **CER** uses JiWER to count character edits after the same normalization on reference and hypothesis, with spaces excluded in both languages.
- **WER** uses JiWER after word segmentation with fugashi/MeCab and UniDic Lite for Japanese or Underthesea for Vietnamese. [Fugashi](https://github.com/polm/fugashi)
- **Word Accuracy** is `1 - WER` as a fraction. It includes insertion penalties and can be negative when WER exceeds 100%. [Word Accuracy definition](https://www.csc.kth.se/utbildning/kth/kurser/DT2112/DT2112_ASR_2012.pdf#page=27)
- **RTFx** is total audio duration divided by total measured processing time. Offline timing covers each transcription batch. Streaming timing covers chunk submission, emitted events and finalization. Model loading, audio loading, explicit warm-up and deliberate replay waits are excluded. [RTFx definition](https://github.com/huggingface/audio-transformers-course/blob/main/chapters/en/chapter5/evaluation.mdx)
- **Processing Lag** is `elapsed_ms - source_audio_ms` for every logged event, including commits or final events with unchanged text. Average the valid event lags within each clip. The run-level mean, median (p50) and p95 use these per-clip means, with one value per clip. Run-level coverage counts clips and `by_sample` coverage counts events.

Use [the E01 run guide](run-experiments.md#e01-asr-only) to produce and score the artifacts.

## Benchmark Protocol

- Replay audio in real time and expose samples only once their playback time arrives.
- Reuse the same fixed test manifest and directions across comparable pipelines.
- Use the same hardware for local models and record precision, warm-up and batch size. Record network conditions for API runs.
- Report computation-aware and policy-only latency separately when both apply.
- Report mean, p50 and p95 where relevant, failure rates and separate JA→VI and VI→JA scores.
- Compare points on the quality–latency Pareto frontier. Include stability and resource usage in the comparison.
- Use SimulEval for applicable simultaneous translation metrics. Record scoring versions, units, tokenization and alignment. [SimulEval](https://github.com/facebookresearch/SimulEval)
- Use the full event log for stability and document which final or committed token timestamps contribute to latency.

## References

- [SimulEval paper](https://arxiv.org/abs/2007.16193)
- [Re-translation vs. Streaming](https://arxiv.org/abs/2004.03643)
- [Length-Adaptive Average Lagging](https://arxiv.org/abs/2206.05807)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)
