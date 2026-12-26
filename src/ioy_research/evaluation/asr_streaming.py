"""Measure processing lag for each event in an ASR stream."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite
from statistics import mean, median, quantiles


@dataclass
class _ClipTiming:
    last_elapsed_ms: float = 0.0
    last_audio_ms: float = 0.0
    lags_ms: list[float | None] = field(default_factory=list)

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
        lag = elapsed - source_ms if source_ms is not None and source_ms <= elapsed else None
        self.lags_ms.append(lag)


def _lag_summary(lags):
    values = [lag for lag in lags if lag is not None]
    p95 = None
    if values:
        p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return {
        "mean": mean(values) if values else None,
        "p50": median(values) if values else None,
        "p95": p95,
        "observed": len(values),
        "missing": len(lags) - len(values),
    }


def score_streaming_asr(references, events):
    clips = {sample_id: _ClipTiming() for sample_id in references}
    for event in events:
        sample_id = event["sample_id"]
        if sample_id not in clips:
            raise ValueError(f"Streaming event ID outside the selected references: {sample_id}")
        clips[sample_id].observe(event)

    by_subset = defaultdict(dict)
    for sample_id, (subset, _) in references.items():
        by_subset[subset][sample_id] = clips[sample_id].lags_ms

    results = {}
    for subset, samples in sorted(by_subset.items()):
        by_sample = {sample_id: _lag_summary(lags) for sample_id, lags in sorted(samples.items())}
        clip_means = _lag_summary([summary["mean"] for summary in by_sample.values()])
        results[subset] = {
            "processing_lag_ms": {
                **clip_means,
                "median": clip_means["p50"],
                "by_sample": by_sample,
            },
        }
    return results
