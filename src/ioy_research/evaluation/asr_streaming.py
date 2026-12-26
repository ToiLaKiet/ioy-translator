"""Measure processing lag for each event in an ASR stream."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean, median, quantiles


@dataclass
class _ClipTiming:
    last_elapsed_ms: float = 0.0
    last_audio_ms: float = 0.0

    def observe(self, event):
        elapsed = event["elapsed_ms"]
        if not isfinite(elapsed) or elapsed < self.last_elapsed_ms:
            raise ValueError(f"Invalid elapsed_ms for {event['sample_id']}: {elapsed}")
        self.last_elapsed_ms = elapsed

        source_ms = event.get("source_audio_ms")
        if source_ms is not None:
            if not isfinite(source_ms) or source_ms < self.last_audio_ms:
                raise ValueError(f"Invalid source_audio_ms for {event['sample_id']}: {source_ms}")
            self.last_audio_ms = source_ms
        return elapsed - source_ms if source_ms is not None and source_ms <= elapsed else None


def _lag_summary(values):
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    return {
        "mean": mean(values),
        "p50": median(values),
        "p95": quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
    }


def score_streaming_asr(references, events):
    clips = {sample_id: _ClipTiming() for sample_id in references}
    by_subset = {subset: [] for subset, _ in references.values()}
    for event in events:
        sample_id = event["sample_id"]
        if sample_id not in clips:
            raise ValueError(f"Streaming event ID outside the selected references: {sample_id}")
        lag = clips[sample_id].observe(event)
        if lag is not None:
            subset, _ = references[sample_id]
            by_subset[subset].append(lag)

    return {
        subset: {"processing_lag_ms": _lag_summary(lags)}
        for subset, lags in sorted(by_subset.items())
    }
