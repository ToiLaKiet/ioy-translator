# Run Experiments

Run the commands from the repository root. See the [experiment plan](../README.md#experiment-plan) for the full list of experiments.

## E01 ASR Only

- Prepare the [FLEURS data](datasets.md#prepare-the-public-data).
- Pick a backend below and give the run a unique name. For a smoke test, use `--split validation --limit 10`.

### HTTP Endpoint

- Edit the URL, model and request/response fields in [e01_openapi.toml](../configs/experiments/e01_openapi.toml). If the endpoint needs a bearer token, set `token_env` to the environment variable name.
- Run the smoke test. The runner sends one PCM16 WAV per clip as multipart form data.

  ```bash
  uv run --group asr-run python -m ioy_research.benchmarking.e01 run configs/experiments/e01_openapi.toml api-validation --split validation --limit 10
  ```

### Local Haas-ja-v1.5

- Set up the Haas Python environment and place the checkpoint at the path in [e01_haas.toml](../configs/experiments/e01_haas.toml). [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) · [Checkpoint revision](https://huggingface.co/third-intelligence/Haas-ja-v1.5/tree/47249ad)
- Replace `/path/to/haas-env/bin/python` with the Haas Python path, then run the offline test.

  ```bash
  PYTHONPATH=src /path/to/haas-env/bin/python -m ioy_research.benchmarking.e01 run configs/experiments/e01_haas.toml haas-offline-test
  ```
- For a native streaming smoke test, use a new run name and append `--mode stream --split validation --limit 10`.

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
