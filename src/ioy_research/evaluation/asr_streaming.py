"""Measure live ASR from ordered snapshots of the displayed transcript."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite
from statistics import mean, median, quantiles

from .asr_text import normalize_asr_text


def _characters(text):
    return normalize_asr_text(text).replace(" ", "")


@dataclass
class _ClipMetrics:
    last_elapsed_ms: float = 0.0
    first_text_ms: float | None = None
    first_commit_ms: float | None = None
    visible_text: str = ""
    updates_after_first_text: int = 0
    revisions: int = 0
    committed_characters: str = ""
    commit_delays: list[float | None] = field(default_factory=list)
    last_audio_ms: float = 0.0
    source_duration_ms: float | None = None

    def observe(self, event):
        elapsed = event["elapsed_ms"]
        if not isfinite(elapsed) or elapsed < self.last_elapsed_ms:
            raise ValueError(f"Invalid elapsed_ms for {event['sample_id']}: {elapsed}")
        self.last_elapsed_ms = elapsed

        committed = event["committed_text"]
        source_ms = event.get("source_audio_ms")
        if source_ms is not None:
            if not isfinite(source_ms) or source_ms < self.last_audio_ms:
                raise ValueError(f"Invalid source_audio_ms for {event['sample_id']}: {source_ms}")
            self.last_audio_ms = source_ms
        self.source_duration_ms = source_ms if event.get("is_final") else None
        self._record_committed_characters(committed, source_ms)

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

    def _record_committed_characters(self, committed, source_ms):
        characters = _characters(committed)
        if characters == self.committed_characters:
            return
        shared = 0
        for previous, current in zip(self.committed_characters, characters):
            if previous != current:
                break
            shared += 1
        # A rewritten suffix gets new timestamps when committed again.
        self.commit_delays[shared:] = [source_ms] * (len(characters) - shared)
        self.committed_characters = characters

    def average_lagging(self, reference):
        duration = self.source_duration_ms
        reference_length = len(_characters(reference))
        if not duration or not reference_length or not self.commit_delays:
            return None

        lag = []
        for index, delay in enumerate(self.commit_delays):
            if delay is None:
                return None
            lag.append(delay - index * duration / reference_length)
            if delay >= duration:
                break
        return mean(lag)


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
    for sample_id, (subset, reference) in references.items():
        by_subset[subset].append((clips[sample_id], reference))

    results = {}
    for subset, pairs in sorted(by_subset.items()):
        samples = [clip for clip, _ in pairs]
        first_text = [clip.first_text_ms for clip in samples if clip.first_text_ms is not None]
        first_commit = [clip.first_commit_ms for clip in samples if clip.first_commit_ms is not None]
        average_lagging = [value for clip, reference in pairs if (value := clip.average_lagging(reference)) is not None]
        updates = sum(clip.updates_after_first_text for clip in samples)
        revisions = sum(clip.revisions for clip in samples)
        results[subset] = {
            "first_text_latency_ms": _latency_summary(first_text, len(samples)),
            "first_commit_latency_ms": _latency_summary(first_commit, len(samples)),
            "average_lagging_ms": {
                "mean": mean(average_lagging) if average_lagging else None,
                **_latency_summary(average_lagging, len(samples)),
            },
            "revision_rate": revisions / updates if updates else None,
            "revisions": revisions,
            "updates_after_first_text": updates,
        }
    return results
