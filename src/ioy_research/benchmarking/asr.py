"""Shared E01 loop, real-time replay and run artifacts."""

import hashlib
import json
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from time import perf_counter, sleep

from ioy_research.datasets.fleurs import Fleurs, LANGUAGES, REVISION, SAMPLE_RATE
from ioy_research.evaluation.asr_text import normalize_asr_text
from ioy_research.models.asr.function import FunctionASR
from ioy_research.models.asr.haas import Haas
from ioy_research.models.asr.http import HttpASR

BACKENDS = {"haas": Haas, "openapi": HttpASR, "function": FunctionASR}


def _write_row(output, row):
    output.write(json.dumps(row, ensure_ascii=False) + "\n")


def replay_stream(session, audio, block_samples, publish):
    """Release each block when its final sample would be available live."""
    start = perf_counter()
    previous = ("", "")
    consumed = 0
    sequence = 0

    def emit(snapshot, final=False):
        nonlocal previous, sequence
        committed, partial = snapshot
        if snapshot != previous or final:
            publish({
                "sequence_id": sequence,
                "source_audio_ms": consumed / SAMPLE_RATE * 1000,
                "elapsed_ms": (perf_counter() - start) * 1000,
                "committed_text": committed,
                "partial_text": partial,
                "is_final": final,
            })
            previous = snapshot
            sequence += 1

    for offset in range(0, len(audio), block_samples):
        consumed = min(offset + block_samples, len(audio))
        remaining = start + consumed / SAMPLE_RATE - perf_counter()
        if remaining > 0:
            sleep(remaining)
        for snapshot in session.push(audio[offset:consumed]):
            emit(snapshot)
    final = session.finish()
    emit(final, final=True)
    return "".join(final).strip()


def run_e01(config, output: Path):
    asr_config = config["asr"].copy()
    backend_name = asr_config.pop("backend")
    settings = config.get("run", {})
    mode = settings.get("mode", "offline")
    limit = settings.get("limit")
    batch_size = settings.get("batch_size", 1)
    block_ms = settings.get("block_ms", 80)
    if mode not in {"offline", "stream"}:
        raise ValueError("run.mode must be offline or stream")
    if batch_size < 1 or block_ms < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size, block_ms and limit must be positive")
    if mode == "stream" and backend_name == "openapi":
        raise ValueError("A multipart endpoint is offline; configure a function stream_entrypoint for live ASR")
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
    language = LANGUAGES[dataset.subset]
    with dataset.path.open("rb") as source:
        parquet_sha256 = hashlib.file_digest(source, "sha256").hexdigest()

    audio_options = {"sample_rate": SAMPLE_RATE, "language": language}
    streaming = mode == "stream"
    with ExitStack() as stack:
        backend = BACKENDS[backend_name](**asr_config)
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
        (output / "run.json").write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
        with (output / "references.jsonl").open("w", encoding="utf-8") as manifest:
            for reference in references:
                normalized = normalize_asr_text(reference["reference"])
                _write_row(manifest, {**reference, "normalized_reference": normalized})

        predictions = stack.enter_context((output / "predictions.jsonl").open("w", encoding="utf-8"))
        if streaming:
            events = stack.enter_context((output / "events.jsonl").open("w", encoding="utf-8"))
        inputs = zip(references, dataset.audio(limit), strict=True)
        for batch in batched(inputs, 1 if streaming else batch_size):
            for ref, (sentence_id, path, _) in batch:
                if (ref["sentence_id"], ref["path"]) != (sentence_id, path):
                    raise ValueError(f"Audio and reference differ for {ref['sample_id']}")
            if streaming:
                ref, (_, _, audio) = batch[0]
                session = operation(**audio_options)
                text = replay_stream(
                    session, audio, SAMPLE_RATE * block_ms // 1000,
                    lambda event: _write_row(events, {"sample_id": ref["sample_id"], **event}),
                )
                texts = [text]
            else:
                texts = operation([audio for _, (_, _, audio) in batch], **audio_options)
            for (ref, _), text in zip(batch, texts, strict=True):
                if not isinstance(text, str):
                    raise ValueError(f"ASR hypothesis must be a string for {ref['sample_id']}")
                _write_row(predictions, {"sample_id": ref["sample_id"], "hypothesis": text})
            count = batch[-1][0]["row_index"] + 1
            if streaming or count % 20 == 0:
                print(f"Transcribed {count} clips", flush=True)
    print(f"Wrote {len(references)} clips to {output}")
