# Run Experiments

Run the commands from the repository root. See the [experiment plan](../README.md#experiment-plan) for the full list of experiments.

## Environment Setup

### Python and pip

- From the repo root, create `.venv/` and install pip there. `--without-pip` also works on this server, where Python lacks `ensurepip` and the system pip can target the new environment. [pip `--python`](https://pip.pypa.io/en/stable/topics/python-option/)

  ```bash
  python3.12 -m venv --without-pip .venv
  python3.12 -m pip --python .venv install 'pip>=25.1'
  .venv/bin/python -m pip install -e . --group asr-run --group asr-eval
  ```
- Pip reads the dependency groups from `pyproject.toml`. Keep the package versions with the run when comparing results across machines.
- For Haas on the CUDA 12.8 server, create `.venv-haas/` separately. Install the CUDA 12.8 PyTorch wheels before installing Haas-ASR. The two environments use separate dependencies. [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) · [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/)

  ```bash
  git clone https://github.com/third-intelligence/Haas-ASR.git data/raw/haas-asr
  git -C data/raw/haas-asr checkout e8764a8b01a3db66b1260eb43b424c3a3536828a
  python3.12 -m venv --without-pip .venv-haas
  python3.12 -m pip --python .venv-haas install \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchaudio==2.11.0
  python3.12 -m pip --python .venv-haas install ./data/raw/haas-asr
  ```

## E01 ASR Only

- Prepare the [FLEURS data](datasets.md#prepare-the-public-data).
- Pick the language and backend below. Give each run a unique name and use `--split validation --limit 10` for a smoke test.

| Language | FLEURS subset | Baseline | Quality metrics |
|---|---|---|---|
| Japanese | `ja_jp` | Haas-ja-v1.5, available offline and with native streaming | CER, WER, Word Accuracy |
| Vietnamese | `vi_vn` | Gipformer v3 FP32 ONNX, offline on CPU | CER, WER, Word Accuracy |

### Japanese with Local Haas-ja-v1.5

- Place the checkpoint at the path in [e01_haas.toml](../configs/experiments/e01_haas.toml), then run with the Haas environment's Python. [Checkpoint revision](https://huggingface.co/third-intelligence/Haas-ja-v1.5/tree/47249ad)

  ```bash
  PYTHONPATH=src .venv-haas/bin/python -m ioy_research.benchmarking.e01 run \
    configs/experiments/e01_haas.toml haas-offline-test --lang ja
  ```
- For a native streaming smoke test, use a new run name and append `--mode stream --split validation --limit 10`.

### Vietnamese with Gipformer v3

The [Gipformer config](../configs/experiments/e01_gipformer.toml) pins the Hugging Face checkpoint revision and uses the model card's four-path beam search. The first run downloads the ONNX files. [Model card](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026)

```bash
.venv/bin/python -m pip install 'huggingface-hub>=1,<3' 'sherpa-onnx>=1.12,<2'
.venv/bin/python -m ioy_research.benchmarking.e01 run \
  configs/experiments/e01_gipformer.toml gipformer-v3-vi-fleurs-test
.venv/bin/python -m ioy_research.benchmarking.e01 score gipformer-v3-vi-fleurs-test
```

### Score and Inspect a Run

- Pass the run name to `score`.

  ```bash
  .venv/bin/python -m ioy_research.benchmarking.e01 score haas-offline-test
  ```
- Open `results/E01/<run_name>/metrics.json` for CER, WER, Word Accuracy and RTFx. Streaming runs also report Processing Lag across all events.
- Use `run.json` to recover the run config, Parquet checksum and measured processing time. Saved runs from before timing was recorded report `rtfx: null`. [E01 scoring](metrics.md#e01-scoring)

## E01b Code-Switching ASR

Use a fixed JSONL test manifest from the [E01b data sources](datasets.md#e01b-code-switching-data). Each row needs a unique `sample_id`, an `audio_path` relative to the manifest or absolute, and a verbatim bilingual `reference`. Install FFmpeg to decode and resample audio. Pin the data revision and keep the subset fixed across runs.

### Japanese–English with Haas

Include Japanese-matrix clips containing both languages.

```json
{"sample_id":"ja-001","audio_path":"Japanese/ja-001.m4a","reference":"来週の deadline を確認します。"}
```

Start with an offline smoke test and a distinct run name. Set the two shell variables to the manifest path and its source dataset commit before running.

```bash
PYTHONPATH=src .venv-haas/bin/python -m ioy_research.benchmarking.e01b run \
  configs/experiments/e01_haas.toml "$e01b_manifest" haas-ja-en-smoke \
  --dataset-revision "$e01b_revision" --limit 10
.venv/bin/python -m ioy_research.benchmarking.e01b score haas-ja-en-smoke
```

For a full run, omit `--limit` and choose a new run name. Repeat with `--mode stream` to replay the same clips in real time without the Haas vocabulary list. Predictions, metrics, per-utterance scores and streaming events are saved under `results/E01b/<run_name>/`.

### Vietnamese–English with Gipformer v3

Use a manifest of Vietnamese-matrix clips containing both languages. Follow the same installation steps as for E01 Vietnamese.

```bash
.venv/bin/python -m ioy_research.benchmarking.e01b run \
  configs/experiments/e01_gipformer.toml "$e01b_manifest" gipformer-v3-vi-en \
  --dataset-revision "$e01b_revision"
.venv/bin/python -m ioy_research.benchmarking.e01b score gipformer-v3-vi-en
```

The score command reports corpus and utterance WER and CER for both tracks. For SAER, install `sentence-transformers` into the scoring environment and pass `--labse-revision` with a full LaBSE commit SHA. Per-language scoring requires verified language spans and is planned. [E01b scoring protocol](metrics.md#e01b-code-switching-scoring) · [LaBSE revisions](https://huggingface.co/sentence-transformers/LaBSE/commits/main)
