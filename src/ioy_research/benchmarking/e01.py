"""Run and score the E01 ASR benchmark."""

import argparse
import hashlib
import json
import tomllib
from contextlib import ExitStack
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

RESULTS = Path("results/E01")
SPLITS = ("validation", "test")


def _write_row(output, row):
    output.write(json.dumps(row, ensure_ascii=False) + "\n")


def replay_stream(session, audio, block_samples, publish, *, sample_rate):
    """Release each block when its final sample would be available live."""
    start = perf_counter()
    processing_seconds = 0.0
    previous = ("", "")
    consumed = 0
    sequence = 0

    def emit(snapshot, final=False):
        nonlocal previous, sequence
        committed, partial = snapshot
        if snapshot != previous or final:
            publish({
                "sequence_id": sequence,
                "source_audio_ms": consumed / sample_rate * 1000,
                "elapsed_ms": (perf_counter() - start) * 1000,
                "committed_text": committed,
                "partial_text": partial,
                "is_final": final,
            })
            previous = snapshot
            sequence += 1

    for offset in range(0, len(audio), block_samples):
        consumed = min(offset + block_samples, len(audio))
        remaining = start + consumed / sample_rate - perf_counter()
        if remaining > 0:
            sleep(remaining)
        processing_start = perf_counter()
        for snapshot in session.push(audio[offset:consumed]):
            emit(snapshot)
        processing_seconds += perf_counter() - processing_start
    processing_start = perf_counter()
    final = session.finish()
    emit(final, final=True)
    processing_seconds += perf_counter() - processing_start
    return "".join(final).strip(), processing_seconds


def run_e01(config, output: Path):
    from ioy_research.datasets.fleurs import Fleurs, LANGUAGES, REVISION, SAMPLE_RATE
    from ioy_research.evaluation.asr_text import normalize_asr_text
    from ioy_research.models.asr.function import FunctionASR
    from ioy_research.models.asr.gipformer import Gipformer
    from ioy_research.models.asr.haas import Haas

    backends = {"haas": Haas, "function": FunctionASR, "gipformer": Gipformer}
    asr_config = config["asr"].copy()
    backend_name = asr_config.pop("backend")
    if backend_name not in backends:
        raise ValueError(f"Unsupported ASR backend {backend_name!r}. Choose from {', '.join(backends)}")
    settings = config.get("run", {})
    mode = settings.get("mode", "offline")
    limit = settings.get("limit")
    batch_size = settings.get("batch_size", 1)
    block_ms = settings.get("block_ms", 80)
    if mode not in {"offline", "stream"}:
        raise ValueError("run.mode must be offline or stream")
    if backend_name == "gipformer" and mode != "offline":
        raise ValueError("The published Gipformer export supports offline transcription")
    if batch_size < 1 or block_ms < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size, block_ms and limit must be positive")
    if output.exists():
        raise FileExistsError(output)

    dataset_config = config["dataset"]
    dataset = Fleurs(
        Path(dataset_config.get("root", "data/raw/fleurs")),
        dataset_config["subset"], dataset_config["split"],
    )
    references = list(dataset.references(limit))
    if not references:
        raise ValueError("Selected FLEURS split has no clips")
    with dataset.path.open("rb") as source:
        parquet_sha256 = hashlib.file_digest(source, "sha256").hexdigest()

    language = LANGUAGES[dataset.subset]
    expected_language = {"haas": "ja", "gipformer": "vi"}.get(backend_name, language)
    if language != expected_language:
        raise ValueError(f"Backend {backend_name} requires language {expected_language}")
    audio_options = {"sample_rate": SAMPLE_RATE, "language": language}
    streaming = mode == "stream"
    with ExitStack() as stack:
        backend = backends[backend_name](**asr_config)
        if close := getattr(backend, "close", None):
            stack.callback(close)
        operation = getattr(backend, "start_stream" if streaming else "transcribe_batch", None)
        if not callable(operation):
            raise ValueError(f"Backend {backend_name} does not provide {mode} transcription")
        if streaming and settings.get("warmup", False):
            _, _, audio = next(dataset.audio(1))
            session = operation(**audio_options)
            for _ in session.push(audio):
                pass
            session.finish()

        output.mkdir(parents=True, exist_ok=False)
        run_metadata = {
            "config": config,
            "dataset_revision": REVISION,
            "parquet_sha256": parquet_sha256,
            "clips": len(references),
            "backend": getattr(backend, "metadata", {}),
        }
        metadata_path = output / "run.json"
        metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
        with (output / "references.jsonl").open("w", encoding="utf-8") as manifest:
            for reference in references:
                normalized = normalize_asr_text(reference["reference"])
                _write_row(manifest, {**reference, "normalized_reference": normalized})

        predictions = stack.enter_context((output / "predictions.jsonl").open("w", encoding="utf-8"))
        if streaming:
            events = stack.enter_context((output / "events.jsonl").open("w", encoding="utf-8"))
        inputs = zip(references, dataset.audio(limit), strict=True)
        total_samples = 0
        total_processing_seconds = 0.0
        for batch in batched(inputs, 1 if streaming else batch_size):
            for ref, (sentence_id, path, _) in batch:
                if (ref["sentence_id"], ref["path"]) != (sentence_id, path):
                    raise ValueError(f"Audio and reference differ for {ref['sample_id']}")
            audio_batch = [audio for _, (_, _, audio) in batch]
            total_samples += sum(len(audio) for audio in audio_batch)
            if streaming:
                ref, (_, _, audio) = batch[0]
                session = operation(**audio_options)
                text, processing_seconds = replay_stream(
                    session, audio, SAMPLE_RATE * block_ms // 1000,
                    lambda event: _write_row(events, {"sample_id": ref["sample_id"], **event}),
                    sample_rate=SAMPLE_RATE,
                )
                texts = [text]
            else:
                processing_start = perf_counter()
                texts = list(operation(audio_batch, **audio_options))
                processing_seconds = perf_counter() - processing_start
            total_processing_seconds += processing_seconds
            for (ref, _), text in zip(batch, texts, strict=True):
                if not isinstance(text, str):
                    raise ValueError(f"ASR hypothesis must be a string for {ref['sample_id']}")
                _write_row(predictions, {"sample_id": ref["sample_id"], "hypothesis": text})
            count = batch[-1][0]["row_index"] + 1
            if streaming or count % 20 == 0:
                print(f"Transcribed {count} clips", flush=True)
    run_metadata["timing"] = {
        "audio_seconds": total_samples / SAMPLE_RATE,
        "processing_seconds": total_processing_seconds,
    }
    metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(references)} clips to {output}")


def _run_path(path):
    if len(path.parts) == 1 and path.name != ".." and not path.is_absolute():
        return RESULTS / path
    return path


def _run(args):
    with args.config.open("rb") as source:
        config = tomllib.load(source)
    dataset = config["dataset"]
    if args.lang == "ja":
        dataset["subset"] = "ja_jp"
    elif args.lang == "vi":
        dataset["subset"] = "vi_vn"
    settings = config.setdefault("run", {})
    if args.split is not None:
        dataset["split"] = args.split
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
    results = score_asr(references, predictions)
    results["rtfx"] = None
    if run_dir is not None and (metadata_path := run_dir / "run.json").is_file():
        timing = json.loads(metadata_path.read_text(encoding="utf-8")).get("timing")
        if timing and timing["processing_seconds"] > 0:
            results["rtfx"] = timing["audio_seconds"] / timing["processing_seconds"]
    if events is not None:
        with events.open(encoding="utf-8") as source:
            results["streaming"] = score_streaming_asr(references, (json.loads(line) for line in source))
    results["split"] = split
    results["versions"] = {package: version(package) for package in ("jiwer", "fugashi", "unidic-lite", "underthesea")}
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
    run.add_argument("--lang", choices=("ja", "vi"), help="Override the configured language")
    run.add_argument("--split", choices=SPLITS)
    run.add_argument("--mode", choices=("offline", "stream"))
    run.add_argument("--limit", type=int)
    run.set_defaults(handler=_run)

    score = commands.add_parser("score", help="Score saved predictions and optional streaming events")
    score.add_argument("input", type=Path, help="E01 run name, run directory or predictions JSONL")
    score.add_argument("--references", type=Path, help="Reference manifest override")
    score.add_argument("--split", choices=SPLITS)
    score.add_argument("--events", type=Path, help="Streaming event log override")
    score.set_defaults(handler=_score)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
