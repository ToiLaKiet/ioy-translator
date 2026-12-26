import unittest

from ioy_research.evaluation.asr_streaming import score_streaming_asr


class StreamingMetricsTests(unittest.TestCase):
    def test_average_lagging_uses_stable_commit_audio_timestamps(self):
        references = {"clip": ("ja_jp", "ABCD"), "missing": ("ja_jp", "空")}
        snapshots = [
            (100, 80, "", "A", False),
            (340, 300, "AX", "", False),
            (620, 600, "ABC", "", False),
            (1090, 1000, "ABCDE", "", True),
        ]
        events = [
            {
                "sample_id": "clip",
                "elapsed_ms": elapsed,
                "source_audio_ms": source,
                "committed_text": committed,
                "partial_text": partial,
                "is_final": final,
            }
            for elapsed, source, committed, partial, final in snapshots
        ]
        scores = score_streaming_asr(references, events)["ja_jp"]
        self.assertEqual(scores["first_text_latency_ms"]["p50"], 100)
        self.assertEqual(scores["first_commit_latency_ms"]["p50"], 340)
        # Stable delays are 300, 600, 600, 1000, 1000. The fifth character is past the AL cutoff.
        self.assertEqual(scores["average_lagging_ms"], {
            "mean": 250, "p50": 250, "p95": 250, "observed": 1, "missing": 1,
        })

    def test_average_lagging_requires_final_audio_duration(self):
        references = {"clip": ("ja_jp", "東京")}
        events = [{
            "sample_id": "clip",
            "source_audio_ms": 80,
            "elapsed_ms": 100,
            "committed_text": "東",
            "partial_text": "",
            "is_final": False,
        }]
        scores = score_streaming_asr(references, events)["ja_jp"]
        self.assertEqual(scores["first_commit_latency_ms"]["p50"], 100)
        self.assertIsNone(scores["average_lagging_ms"]["mean"])
        self.assertEqual(scores["average_lagging_ms"]["missing"], 1)
