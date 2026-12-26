# Evaluation Metrics

| Category | Metrics |
|---|---|
| ASR | CER and WER for Japanese and Vietnamese, entity accuracy |
| Translation quality | SacreBLEU (`ja-mecab` for Japanese output), chrF, COMET (validate suitability for JA–VI), terminology accuracy, critical error rate |
| Streaming latency | First meaningful text latency (TTFT), first commit latency, AL, LAAL, ATD, finalization delay |
| Stability | Normalized Erasure, revision rate, committed-prefix violations, update intervals |
| Performance | Computation-aware RTF, p50/p95 inference latency, peak VRAM/RAM, concurrency, API cost per minute |

## E01 Scoring

- **CER** uses JiWER to count character edits after the same normalization on reference and hypothesis, with spaces excluded in both languages.
- **WER** uses JiWER after word segmentation with fugashi/MeCab and UniDic Lite for Japanese or Underthesea for Vietnamese. [Fugashi](https://github.com/polm/fugashi)
- `metrics.json` records both rates for each language and the reference-unit and edit counts for each rate under `edit_counts`.
- **Entity accuracy** counts annotated entity mentions recovered by exact normalized matching. Provide labels with `--entity-labels`.
- **TTFT and first commit latency** measure elapsed time from replay start to the first visible and committed letter or digit respectively. Report p50, p95 and the number of clips missing each event.
- **Average Lagging (AL)** compares the source audio consumed at each stable commit with an ideal schedule that spreads the reference characters evenly over the clip. E01 uses normalized characters without spaces. A reverted suffix gets a new timestamp when committed again. The average stops at the first committed character emitted after the full clip has been consumed, including that character. Report the mean of the per-clip scores, p50, p95 and coverage. This E01 measure uses the audio clock in milliseconds. [SimulEval AL](https://simuleval.readthedocs.io/en/v1.1.0/user_guide/evaluator.html#simuleval.evaluator.scorers.latency_scorer.ALScorer)
- **Revision rate** divides edits or deletions of visible text by the number of visible text changes after the first display. Appending text contributes to the denominator. A commit with identical visible text adds no update.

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
