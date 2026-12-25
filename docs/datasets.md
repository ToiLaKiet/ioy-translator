# Datasets

| Dataset | Modality | Role |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Speech and parallel text | ASR and speech translation evaluation using `ja_jp` and `vi_vn` |
| [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) | Parallel text | Isolate MT quality using `jpn_Jpan` and `vie_Latn` |
| [JaViCorpus](https://github.com/ngovinhtn/JaViCorpus) | Parallel text | Optional training or adaptation |
| [VNJPTranslate](https://huggingface.co/datasets/haiFrHust/VNJPTranslate) | Parallel text | Optional training after data quality and license review |
| IoY Meeting Benchmark (planned) | Natural speech, transcripts and translations | Product-domain evaluation |

## Prepare the Public Data

- Download FLEURS and FLORES-200 to `data/raw/`.

  ```bash
  bash scripts/download_datasets.sh
  ```
- Use `validation` for E01 smoke tests and `test` for baseline scores. The test split has 650 Japanese clips (`ja_jp`) and 857 Vietnamese clips (`vi_vn`). Run and score each language separately. [Run guide](run-experiments.md#e01-asr-only)
- To regenerate the standalone E01 reference manifest under `data/processed/`, use the [IoY environment](run-experiments.md#environment-setup).

  ```bash
  .venv/bin/python -m ioy_research.datasets.fleurs.normalize_asr
  ```

- To regenerate the analysis in `results/dataset-eda/`, install the `eda` group and run the EDA script.

  ```bash
  .venv/bin/python -m pip install --group eda
  .venv/bin/python scripts/eda_datasets.py
  ```

## Alignment and Splits

- Join parallel FLEURS transcripts using verified sentence IDs.
- Account for overlapping FLEURS and FLORES-200 sentences when selecting training and held-out samples or interpreting results.
- Keep train, development and test splits fixed. Separate speakers or sessions where the data allows it.
- Record speech translation samples in JSONL with `id`, `audio_path`, `duration_ms`, `source_lang`, `target_lang`, `source_text`, `target_text`, `split` and `speaker_id` when available.

## IoY Meeting Benchmark

- Collect 500 held-out utterances balanced across both directions.
- Cover everyday speech, IT meetings, company terms, names, numbers, dates, negation and ambiguity.
- Extend coverage to longer meetings, noise, pauses and code-switching.
- Collect recordings with consent and remove sensitive information.
