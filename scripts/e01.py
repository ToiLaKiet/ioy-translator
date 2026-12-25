"""Run and score the E01 ASR benchmark."""

import argparse
import json
import tomllib
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

RESULTS = Path("results/E01")
SPLITS = ("validation", "test")


def _run_path(path):
    if len(path.parts) == 1 and path.name != ".." and not path.is_absolute():
        return RESULTS / path
    return path


def _run(args):
    from ioy_research.benchmarking.asr import run_e01

    with args.config.open("rb") as source:
        config = tomllib.load(source)
    settings = config.setdefault("run", {})
    if args.split is not None:
        config["dataset"]["split"] = args.split
    if args.mode is not None:
        settings["mode"] = args.mode
    if args.limit is not None:
        settings["limit"] = args.limit
    run_e01(config, _run_path(args.output))


def _load_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            sample_id = row["sample_id"]
            if sample_id in rows:
                raise ValueError(f"Duplicate sample ID {sample_id} in {path}")
            rows[sample_id] = row
    return rows


def _score(args):
    from ioy_research.evaluation.asr_metrics import score_asr
    from ioy_research.evaluation.asr_streaming import score_streaming_asr

    run_dir = None if args.input.is_file() else _run_path(args.input)
    events = args.events
    if run_dir is None:
        predictions_path = args.input
        references_path = args.references or Path("data/processed/e01-fleurs-references.jsonl")
    else:
        predictions_path = run_dir / "predictions.jsonl"
        references_path = args.references or run_dir / "references.jsonl"
        default_events = run_dir / "events.jsonl"
        if events is None and default_events.is_file():
            events = default_events

    reference_rows = _load_rows(references_path)
    split = args.split
    if split is None and run_dir is not None:
        splits = {row["split"] for row in reference_rows.values()}
        if len(splits) != 1:
            raise ValueError("Specify --split when the run manifest does not contain exactly one split")
        split = splits.pop()
    split = split or "test"

    references = {
        sample_id: (row["subset"], row["reference"])
        for sample_id, row in reference_rows.items()
        if row["split"] == split
    }
    predictions = {
        sample_id: row["hypothesis"] for sample_id, row in _load_rows(predictions_path).items()
    }
    labels = {}
    if args.entity_labels:
        labels = {
            sample_id: row["entities"] for sample_id, row in _load_rows(args.entity_labels).items()
        }

    results = score_asr(references, predictions, labels)
    if events is not None:
        with events.open(encoding="utf-8") as source:
            results["streaming"] = score_streaming_asr(references, (json.loads(line) for line in source))
    results["split"] = split
    results["versions"] = {package: version(package) for package in ("jiwer", "underthesea")}
    output = json.dumps(results, ensure_ascii=False, indent=2)
    if run_dir is not None:
        with TemporaryDirectory(dir=run_dir) as temporary_dir:
            staged = Path(temporary_dir) / "metrics.json"
            staged.write_text(output + "\n", encoding="utf-8")
            staged.replace(run_dir / "metrics.json")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Generate ASR predictions from a TOML config")
    run.add_argument("config", type=Path)
    run.add_argument("output", type=Path, help="Run name under results/E01 or an explicit output path")
    run.add_argument("--split", choices=SPLITS)
    run.add_argument("--mode", choices=("offline", "stream"))
    run.add_argument("--limit", type=int)
    run.set_defaults(handler=_run)

    score = commands.add_parser("score", help="Score saved predictions and optional streaming events")
    score.add_argument("input", type=Path, help="E01 run name, run directory or predictions JSONL")
    score.add_argument("--references", type=Path, help="Reference manifest override")
    score.add_argument("--split", choices=SPLITS)
    score.add_argument("--entity-labels", type=Path, help="JSONL with sample_id and a list of type/text entities")
    score.add_argument("--events", type=Path, help="Streaming event log override")
    score.set_defaults(handler=_score)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
