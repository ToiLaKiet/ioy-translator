"""Run the Japanese–English or Vietnamese–English E01b benchmark."""

import argparse
import hashlib
import json
import tomllib
from itertools import batched, islice
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter

from ioy_research.benchmarking.e01 import _load_rows, _write_row, replay_stream

RESULTS = Path("results/E01b")
SAMPLE_RATE = 16000


def _audio(path):
    import numpy

    decoded = run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path.absolute()),
         "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
        capture_output=True,
    )
    if decoded.returncode:
        error = decoded.stderr.decode(errors="replace").strip()
        raise ValueError(f"Could not decode {path}: {error}")
    audio = numpy.frombuffer(decoded.stdout, dtype="<f4").copy()
    if not len(audio):
        raise ValueError(f"Empty audio: {path}")
    return audio


def _run(args):
    from ioy_research.models.asr.gipformer import Gipformer
    from ioy_research.models.asr.haas import Haas

    output = RESULTS / args.name
    if output.exists():
        raise FileExistsError(output)
    with args.config.open("rb") as source:
        config = tomllib.load(source)
    asr = config["asr"].copy()
    backend_name = asr.pop("backend")
    backends = {"haas": ("ja-en", Haas), "gipformer": ("vi-en", Gipformer)}
    if backend_name not in backends:
        raise ValueError(f"Unsupported E01b backend {backend_name!r}. Choose from {', '.join(backends)}")
    track, backend_class = backends[backend_name]
    streaming = args.mode == "stream"
    if backend_name == "gipformer" and streaming:
        raise ValueError("The published Gipformer export supports offline transcription")
    settings = config["run"]
    batch_size = settings["batch_size"]
    block_ms = settings.get("block_ms", 80)
    block_samples = SAMPLE_RATE * block_ms // 1000
    if batch_size < 1 or block_samples < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch_size, block_ms and limit must be positive")

    manifest_bytes = args.manifest.read_bytes()
    rows = _load_rows(args.manifest)
    references = list(islice(rows.values(), args.limit))
    if not references:
        raise ValueError("The manifest has no clips")
    for row in references:
        if not row["reference"].strip():
            raise ValueError(f"Empty reference for {row['sample_id']}")
        audio_path = args.manifest.parent / row["audio_path"]
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

    backend = backend_class(**asr)
    audio_options = {"sample_rate": SAMPLE_RATE, "language": track.split("-")[0]}
    processing_seconds = audio_seconds = 0.0
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Publish only complete runs so an interrupted run can reuse its name.
    with TemporaryDirectory(dir=RESULTS) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        with (
            (stage / "references.jsonl").open("w", encoding="utf-8") as saved_refs,
            (stage / "predictions.jsonl").open("w", encoding="utf-8") as predictions,
            (stage / "events.jsonl").open("w", encoding="utf-8") as events,
        ):
            for batch in batched(references, 1 if streaming else batch_size):
                audio = [_audio(args.manifest.parent / row["audio_path"]) for row in batch]
                audio_seconds += sum(map(len, audio)) / SAMPLE_RATE
                if streaming:
                    sample_id = batch[0]["sample_id"]
                    session = backend.start_stream(**audio_options, vocabulary_bias=False)
                    final, elapsed = replay_stream(
                        session, audio[0], block_samples,
                        lambda event: _write_row(events, {"sample_id": sample_id, **event}),
                        sample_rate=SAMPLE_RATE,
                    )
                    texts = [final]
                else:
                    start = perf_counter()
                    texts = list(backend.transcribe_batch(audio, **audio_options))
                    elapsed = perf_counter() - start
                processing_seconds += elapsed
                for row, hypothesis in zip(batch, texts, strict=True):
                    _write_row(saved_refs, row)
                    _write_row(predictions, {"sample_id": row["sample_id"], "hypothesis": hypothesis})
        if not streaming:
            (stage / "events.jsonl").unlink()
        metadata = {
            "config": {"asr": config["asr"], "batch_size": 1 if streaming else batch_size,
                       "block_ms": block_ms if streaming else None},
            "track": track,
            "mode": args.mode,
            "streaming_vocabulary_bias": False if streaming else None,
            "dataset_revision": args.dataset_revision,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "clips": len(references),
            "backend": backend.metadata,
            "timing": {"audio_seconds": audio_seconds, "processing_seconds": processing_seconds},
        }
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"Wrote {len(references)} clips to {output}")


def _score(args):
    from ioy_research.evaluation.code_switching import score_code_switching

    run = RESULTS / args.name
    references = _load_rows(run / "references.jsonl")
    predictions = _load_rows(run / "predictions.jsonl")
    metadata_path = run / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    metrics, utterances = score_code_switching(
        references, predictions, track=metadata.get("track", "ja-en"), labse_revision=args.labse_revision,
    )
    with TemporaryDirectory(dir=run) as temporary:
        staged = Path(temporary)
        with (staged / "utterance_scores.jsonl").open("w", encoding="utf-8") as handle:
            for row in utterances:
                _write_row(handle, row)
        (staged / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for name in ("utterance_scores.jsonl", "metrics.json"):
            (staged / name).replace(run / name)
    print(json.dumps(metrics, indent=2))


def _run_name(name):
    if Path(name).name != name or name in {"", ".", ".."}:
        raise argparse.ArgumentTypeError("Provide a single run name")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("manifest", type=Path)
    run.add_argument("name", type=_run_name)
    run.add_argument("--dataset-revision", required=True)
    run.add_argument("--mode", choices=("offline", "stream"), default="offline")
    run.add_argument("--limit", type=int)
    run.set_defaults(handler=_run)
    score = commands.add_parser("score")
    score.add_argument("name", type=_run_name)
    score.add_argument("--labse-revision", help="Full Hugging Face commit SHA for LaBSE")
    score.set_defaults(handler=_score)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
