# Run Experiments

Run the commands from the repository root. See the [experiment plan](../README.md#experiment-plan) for the full list of experiments.

## E01 ASR Only

- Prepare the [FLEURS data](datasets.md#prepare-the-public-data).
- Pick the language and backend below. Give each run a unique name and use `--split validation --limit 10` for a smoke test.

| Language | FLEURS subset | Baseline | Quality metrics |
|---|---|---|---|
| Japanese | `ja_jp` | Haas-ja-v1.5, available offline and with native streaming | CER, WER |
| Vietnamese | `vi_vn` | Multilingual Whisper `small` is planned. The Vietnamese runner is a placeholder. | CER, WER |

### Japanese with Local Haas-ja-v1.5

- Set up the Haas Python environment and place the checkpoint at the path in [e01_haas.toml](../configs/experiments/e01_haas.toml). [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) · [Checkpoint revision](https://huggingface.co/third-intelligence/Haas-ja-v1.5/tree/47249ad)
- Replace `/path/to/haas-env/bin/python` with the Haas Python path, then run the offline test.

  ```bash
  PYTHONPATH=src /path/to/haas-env/bin/python -m ioy_research.benchmarking.e01 run configs/experiments/e01_haas.toml haas-offline-test --lang ja
  ```
- For a native streaming smoke test, use a new run name and append `--mode stream --split validation --limit 10`.

### Vietnamese (Planned)

- `--lang vi` selects the Vietnamese placeholder. It exits without loading a model or creating a run directory.

### Score and Inspect a Run

- Pass the run name to `score`. Add `--entity-labels <file.jsonl>` if annotated references are available.

  ```bash
  uv run --group asr-eval python -m ioy_research.benchmarking.e01 score haas-offline-test
  ```
- Open `results/E01/<run_name>/metrics.json`. Scoring reads `references.jsonl`, `predictions.jsonl` and `events.jsonl` when present.
- Use `run.json` to recover the effective run config and Parquet checksum. See [E01 scoring](metrics.md#e01-scoring) for metric definitions.
