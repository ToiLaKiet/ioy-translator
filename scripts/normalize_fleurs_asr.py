"""Export FLEURS validation/test references for the E01 normalization check.

Run with: uv run --group eda python scripts/normalize_fleurs_asr.py
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pyarrow.parquet import ParquetFile

from ioy_research.evaluation.asr_text import normalize_asr_text

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fleurs"
OUTPUT = ROOT / "data" / "processed" / "e01-fleurs-references.jsonl"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as work_dir:
        staged = Path(work_dir) / OUTPUT.name
        with staged.open("w", encoding="utf-8") as output:
            for subset in ("ja_jp", "vi_vn"):
                for split in ("validation", "test"):
                    parquet = ParquetFile(RAW / subset / f"{split}.parquet")
                    total = changed = empty = 0
                    columns = ["id", "path", "raw_transcription"]
                    for batch in parquet.iter_batches(columns=columns):
                        for row in batch.to_pylist():
                            reference = row["raw_transcription"] or ""
                            normalized = normalize_asr_text(reference)
                            sample = {
                                "sample_id": f"{subset}/{split}/{total}",
                                "subset": subset,
                                "split": split,
                                "row_index": total,
                                "sentence_id": row["id"],
                                "path": row["path"],
                                "reference": reference,
                                "normalized_reference": normalized,
                            }
                            output.write(json.dumps(sample, ensure_ascii=False) + "\n")
                            total += 1
                            changed += reference != normalized
                            empty += not normalized
                    print(f"{subset}/{split}: {total} samples, {changed} changed, {empty} empty")
        staged.replace(OUTPUT)
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
