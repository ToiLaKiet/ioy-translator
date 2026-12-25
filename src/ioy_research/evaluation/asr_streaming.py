"""Measure live ASR from ordered snapshots of the displayed transcript."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median, quantiles


@dataclass
class _ClipMetrics:
    last_elapsed_ms: float = 0.0
    first_text_ms: float | None = None
    first_commit_ms: float | None = None
    visible_text: str = ""
    updates_after_first_text: int = 0
    revisions: int = 0

    def observe(self, event):
        elapsed = event["elapsed_ms"]
        if not isfinite(elapsed) or elapsed < self.last_elapsed_ms:
            raise ValueError(f"Invalid elapsed_ms for {event['sample_id']}: {elapsed}")
        self.last_elapsed_ms = elapsed

        committed = event["committed_text"]
        visible = (committed + event["partial_text"]).strip()
        if self.first_commit_ms is None and any(char.isalnum() for char in committed):
            self.first_commit_ms = elapsed
        if self.first_text_ms is None:
            if any(char.isalnum() for char in visible):
                self.first_text_ms = elapsed
                self.visible_text = visible
        elif visible != self.visible_text:
            self.updates_after_first_text += 1
            self.revisions += not visible.startswith(self.visible_text)
            self.visible_text = visible


def _latency_summary(values, total):
    if not values:
        return {"p50": None, "p95": None, "observed": 0, "missing": total}
    p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return {
        "p50": median(values),
        "p95": p95,
        "observed": len(values),
        "missing": total - len(values),
    }


def score_streaming_asr(references, events):
    clips = {sample_id: _ClipMetrics() for sample_id in references}
    for event in events:
        sample_id = event["sample_id"]
        if sample_id not in clips:
            raise ValueError(f"Streaming event ID outside the selected references: {sample_id}")
        clips[sample_id].observe(event)

    by_subset = defaultdict(list)
    for sample_id, (subset, _) in references.items():
        by_subset[subset].append(clips[sample_id])

    results = {}
    for subset, samples in sorted(by_subset.items()):
        first_text = [clip.first_text_ms for clip in samples if clip.first_text_ms is not None]
        first_commit = [clip.first_commit_ms for clip in samples if clip.first_commit_ms is not None]
        updates = sum(clip.updates_after_first_text for clip in samples)
        revisions = sum(clip.revisions for clip in samples)
        results[subset] = {
            "first_text_latency_ms": _latency_summary(first_text, len(samples)),
            "first_commit_latency_ms": _latency_summary(first_commit, len(samples)),
            "revision_rate": revisions / updates if updates else None,
            "revisions": revisions,
            "updates_after_first_text": updates,
        }
    return results
