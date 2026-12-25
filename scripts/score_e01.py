"""Score final ASR hypotheses against a FLEURS reference manifest.

Predictions JSONL rows contain sample_id and hypothesis. Record a missing
transcript as an empty hypothesis. Optional entity-label JSONL rows contain
sample_id and entities, a list of objects with type and text for each gold
mention. Accuracy uses exact normalized matches within each clip.

Optional streaming event JSONL rows contain sample_id, elapsed_ms since replay
start, committed_text and partial_text. List all snapshots in emission order.
The two text fields concatenate directly, including any intervening space.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from ioy_research.evaluation.asr_metrics import score_asr
from ioy_research.evaluation.asr_streaming import score_streaming_asr


def load_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            sample_id = row["sample_id"]
            if sample_id in rows:
                raise ValueError(f"Duplicate sample ID {sample_id} in {path}")
            rows[sample_id] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--references", type=Path, default=Path("data/processed/e01-fleurs-references.jsonl"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--entity-labels", type=Path)
    parser.add_argument("--events", type=Path)
    args = parser.parse_args()

    references = {
        sample_id: (row["subset"], row["reference"])
        for sample_id, row in load_rows(args.references).items()
        if row["split"] == args.split
    }
    predictions = {
        sample_id: row["hypothesis"] for sample_id, row in load_rows(args.predictions).items()
    }
    labels = {}
    if args.entity_labels:
        labels = {
            sample_id: row["entities"] for sample_id, row in load_rows(args.entity_labels).items()
        }
    results = score_asr(references, predictions, labels)
    if args.events:
        with args.events.open(encoding="utf-8") as source:
            results["streaming"] = score_streaming_asr(references, (json.loads(line) for line in source))
    results["split"] = args.split
    results["versions"] = {package: version(package) for package in ("jiwer", "underthesea")}
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
