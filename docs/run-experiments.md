# Run Experiments

Run the commands from the repository root. See the [experiment plan](../README.md#experiment-plan) for the full list of experiments.

## E01 ASR Only

- Prepare the [FLEURS data](datasets.md#prepare-the-public-data).
- Pick the language and backend below. Give each run a unique name and use `--split validation --limit 10` for a smoke test.

| Language | FLEURS subset | Baseline | Main metric |
|---|---|---|---|
| Japanese | `ja_jp` | Haas-ja-v1.5, available offline and with native streaming | CER |
| Vietnamese | `vi_vn` | Multilingual Whisper `small`, planned as an offline baseline. Use a Vietnamese-capable endpoint or Python function to run E01 today. | WER |

### HTTP Endpoint

- Start an ASR server that supports the target language. Edit the URL, model ID and request/response fields in [e01_openapi.toml](../configs/experiments/e01_openapi.toml). If the endpoint needs a bearer token, set `token_env` to the environment variable name.
- Run the smoke test. The runner sends one PCM16 WAV per clip as multipart form data. The server loads and runs the model.

  ```bash
  uv run --group asr-run python -m ioy_research.benchmarking.e01 run configs/experiments/e01_openapi.toml api-validation --split validation --limit 10
  ```

### Japanese with Local Haas-ja-v1.5

- Set up the Haas Python environment and place the checkpoint at the path in [e01_haas.toml](../configs/experiments/e01_haas.toml). [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) · [Checkpoint revision](https://huggingface.co/third-intelligence/Haas-ja-v1.5/tree/47249ad)
- Replace `/path/to/haas-env/bin/python` with the Haas Python path, then run the offline test.

  ```bash
  PYTHONPATH=src /path/to/haas-env/bin/python -m ioy_research.benchmarking.e01 run configs/experiments/e01_haas.toml haas-offline-test
  ```
- For a native streaming smoke test, use a new run name and append `--mode stream --split validation --limit 10`.

### Vietnamese with an HTTP Backend

- Copy [e01_openapi.toml](../configs/experiments/e01_openapi.toml) to `configs/experiments/e01_vi.toml`.
- Under `[dataset]`, set `subset = "vi_vn"`. Under `[asr]`, point `url` to your Vietnamese-capable endpoint and set `language_field = "language"` if it accepts that field. The runner sends `vi` in that field. Set `model` under `[asr.form]` to the model ID exposed by the server.
- Run and score the validation sample.

  ```bash
  uv run --group asr-run python -m ioy_research.benchmarking.e01 run \
    configs/experiments/e01_vi.toml vi-validation --split validation --limit 10
  uv run --group asr-eval python -m ioy_research.benchmarking.e01 score vi-validation
  ```
- For the full Vietnamese baseline, use a new run name, pass `--split test` and omit `--limit`. Check `text_quality.vi_vn.wer` in `metrics.json`.

### Python Function

- Set `backend = "function"` and `entrypoint = "your_module:transcribe"` in `[asr]`. The function takes mono float32 audio plus keyword arguments `sample_rate` and `language`, and returns a transcript string.
- For live ASR, set `stream_entrypoint = "your_module:start_stream"` and run with `--mode stream`. The function receives `sample_rate` and `language` and returns a session. Its `push(samples)` yields `(committed_text, partial_text)` snapshots and its `finish()` returns the final snapshot. The runner controls playback.

### Score and Inspect a Run

- Pass the run name to `score`. Add `--entity-labels <file.jsonl>` if annotated references are available.

  ```bash
  uv run --group asr-eval python -m ioy_research.benchmarking.e01 score api-validation
  ```
- Open `results/E01/<run_name>/metrics.json`. Scoring reads `references.jsonl`, `predictions.jsonl` and `events.jsonl` when present.
- Use `run.json` to recover the effective run config and Parquet checksum. See [E01 scoring](metrics.md#e01-scoring) for metric definitions.
