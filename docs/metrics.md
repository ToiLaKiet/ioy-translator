# Evaluation Metrics

| Category | Metrics |
|---|---|
| ASR (E01) | WER, CER, Word Accuracy, inverse real-time factor (RTFx), Processing Lag |
| Code-switching ASR (E01b) | WER and CER on the same bilingual utterance, Semantic-Aware Error Rate (SAER), planned per-language breakdown |
| Translation quality | SacreBLEU (`ja-mecab` for Japanese output), chrF, COMET (validate suitability for JA–VI), terminology accuracy, critical error rate |
| Streaming translation latency | First meaningful text latency (TTFT), first commit latency, AL, LAAL, ATD, finalization delay |
| Streaming translation stability | Normalized Erasure, revision rate, committed-prefix violations, update intervals |
| Translation performance | Computation-aware RTF, p50/p95 inference latency, peak VRAM/RAM, concurrency, API cost per minute |

## E01 Scoring

- **CER** uses JiWER to count character edits after the same normalization on reference and hypothesis, with spaces excluded in both languages.
- **WER** uses JiWER after word segmentation with fugashi/MeCab and UniDic Lite for Japanese or Underthesea for Vietnamese. [Fugashi](https://github.com/polm/fugashi)
- **Word Accuracy** is `1 - WER` as a fraction. It includes insertion penalties and can be negative when WER exceeds 100%. [Word Accuracy definition](https://www.csc.kth.se/utbildning/kth/kurser/DT2112/DT2112_ASR_2012.pdf#page=27)
- **RTFx** is total audio duration divided by total measured processing time. Offline timing covers each transcription batch. Streaming timing covers chunk submission, emitted events and finalization. Model loading, audio loading, explicit warm-up and deliberate replay waits are excluded. [RTFx definition](https://github.com/huggingface/audio-transformers-course/blob/main/chapters/en/chapter5/evaluation.mdx)
- **Processing Lag** is `elapsed_ms - source_audio_ms` for every logged event, including commits or final events with unchanged text. Report mean, p50 and p95 over all events with valid timestamps across the run.

Use [the E01 run guide](run-experiments.md#e01-asr-only) to produce and score the artifacts.

## E01b Code-Switching Scoring

Use one reference and one ASR hypothesis per test clip, preserving both languages and their order. Report utterance-level scores and separate corpus summaries for Japanese–English and Vietnamese–English.

- **WER** aligns the full bilingual word sequences. For Japanese–English, segment Japanese spans with fugashi/MeCab and UniDic Lite and identify English tokens with a fixed regular expression. For Vietnamese–English, apply Underthesea to the full utterance. Apply the same normalization and tokenization to reference and hypothesis.
- **CER** aligns the full bilingual character sequences after normalization and space removal. Preserve Vietnamese diacritics and the original writing systems.
- **Per-language WER and CER (planned)** come from that same alignment when language spans can be labeled reliably. Count substitutions and deletions against the reference language and insertions against the inserted token or character's language. Track unassigned insertions separately and include them in the full-utterance score. For corpus WER and CER, divide summed edits by summed reference units at each reporting level.
- **SAER** embeds the full bilingual reference and hypothesis with LaBSE (Language-agnostic BERT Sentence Embedding). Use cosine distance `d = 1 - cosine(reference_embedding, hypothesis_embedding)` and compute `SAER = (1 - α) × d + α × form_error` per utterance. Use full-utterance CER for Japanese-matrix speech and full-utterance WER for Vietnamese-matrix speech. Report mean utterance SAER per track, with lower scores indicating less error. Record the LaBSE revision and fix `α` before test scoring. The proposed starting value is `0.5`. [SwitchLingua paper, §3.3](https://arxiv.org/html/2506.00087#S3.SS3) · [LaBSE model card](https://huggingface.co/sentence-transformers/LaBSE)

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
