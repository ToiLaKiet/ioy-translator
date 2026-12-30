# Datasets

| Dataset | Modality | Role |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Speech and parallel text | ASR and speech translation evaluation using `ja_jp` and `vi_vn` |
| [SwitchLingua audio](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) | Speech and transcripts | Planned E01b Japanese–English benchmark |
| [code_switch_OM](https://huggingface.co/datasets/nhatminh/code_switch_OM) | Speech and transcripts | Planned E01b Vietnamese–English benchmark |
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

## E01b Code-Switching Data

- For Japanese–English, use the `Japanese` audio and its paired `Japanese.csv` from SwitchLingua. The files require authenticated access and acceptance of the dataset terms. At revision `004d29c4285ff505dfef251dc52293b32935e757`, join the 1,335 CSV rows one-to-one with `Japanese/<file_name>`. Use `text` as the released reference and `cs_type` for grouping. The first Haas E01b run used the 1,172 rows with both Japanese-script and Latin letters in the reference. Its paired mode comparison sampled eight clips per `cs_type` with seed 42. [SwitchLingua files](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio/tree/main)
- For Vietnamese–English, use `audio` and `text` from `code_switch_OM`. The release exposes one `train` split, so assign whole source videos by `youtube_id` when creating held-out splits. Verify the planned test references against the audio because the published transcripts were produced automatically. Use `target_words` and `targets` as hints for English spans and verify those spans against the reference before calculating per-language scores. [code_switch_OM dataset card](https://huggingface.co/datasets/nhatminh/code_switch_OM#code_switch_om)
- The first Gipformer E01b run used a provisional sample from `data/train-00000.parquet` at revision `21beffb18c4974550a4bec66adb59c516cad1947`. It kept `agree_3` rows whose normalized reference contained a non-ASCII letter and at least one listed English target. With Python's random seed 42, it sampled 40 videos with at least three eligible clips and then three clips per video. The references reflect agreement among automatic transcribers and still need manual review for a formal test split.
- Select utterances with both target languages within the same clip. Use the published test split where available. Otherwise, define held-out splits by speaker or recording where metadata permits. Pin dataset revisions and preserve sample IDs, split, audio location, verbatim bilingual transcript, matrix language and language spans where available.

## IoY Meeting Benchmark

- Collect 500 held-out utterances balanced across both directions.
- Cover everyday speech, IT meetings, company terms, names, numbers, dates, negation and ambiguity.
- Extend coverage to longer meetings, noise, pauses and code-switching.
- Collect recordings with consent and remove sensitive information.
