"""Read FLEURS Parquet audio and references using stable clip IDs."""

import io
from itertools import islice
from pathlib import Path

from pyarrow.parquet import ParquetFile

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {"ja_jp": "ja", "vi_vn": "vi"}
SAMPLE_RATE = 16_000


class Fleurs:
    def __init__(self, root: Path, subset: str, split: str):
        if subset not in LANGUAGES or split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown FLEURS subset/split: {subset}/{split}")
        self.subset = subset
        self.split = split
        self.path = root / subset / f"{split}.parquet"
        self.parquet = ParquetFile(self.path)

    def __len__(self):
        return self.parquet.metadata.num_rows

    def rows(self, columns, *, batch_size=8, limit=None):
        rows = (
            row
            for batch in self.parquet.iter_batches(batch_size=batch_size, columns=columns)
            for row in batch.to_pylist()
        )
        yield from islice(rows, limit)

    def references(self, limit=None):
        for index, row in enumerate(self.rows(["id", "path", "raw_transcription"], limit=limit)):
            yield {
                "sample_id": f"{self.subset}/{self.split}/{index}",
                "subset": self.subset,
                "split": self.split,
                "row_index": index,
                "sentence_id": row["id"],
                "path": row["path"],
                "reference": row["raw_transcription"] or "",
            }

    def audio(self, limit=None):
        import soundfile

        columns = ["id", "path", "audio", "num_samples"]
        for index, row in enumerate(self.rows(columns, limit=limit)):
            with io.BytesIO(row["audio"]["bytes"]) as source:
                samples, rate = soundfile.read(source, dtype="float32")
            if rate != SAMPLE_RATE or samples.ndim != 1 or not len(samples) or len(samples) != row["num_samples"]:
                raise ValueError(f"Invalid FLEURS audio in {self.path} at row {index}")
            yield row["id"], row["path"], samples
