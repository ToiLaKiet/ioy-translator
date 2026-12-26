import unittest
from unittest.mock import patch

from ioy_research.benchmarking.e01 import replay_stream
from ioy_research.evaluation.asr_streaming import score_streaming_asr


class StreamingMetricsTests(unittest.TestCase):
    def test_processing_lag_counts_all_events_and_weights_clips_equally(self):
        references = {"clip": ("ja_jp", "東京"), "second": ("ja_jp", "猫"), "empty": ("ja_jp", "犬")}
        snapshots = [
            ("clip", 100, 80, "", "", False),
            ("clip", 280, 240, "", "東", False),
            ("clip", 500, 400, "東", "", False),
            ("clip", 690, 640, "東京", "", False),
            ("clip", 900, 800, "東京", "", True),
            ("second", 80, 80, "猫", "", False),
            ("second", 100, None, "猫", "", True),
        ]
        events = [
            {
                "sample_id": sample_id,
                "elapsed_ms": elapsed,
                "source_audio_ms": audio,
                "committed_text": committed,
                "partial_text": partial,
                "is_final": final,
            }
            for sample_id, elapsed, audio, committed, partial, final in snapshots
        ]
        scores = score_streaming_asr(references, events)["ja_jp"]
        self.assertEqual(list(scores), ["processing_lag_ms"])
        lag = scores["processing_lag_ms"]
        self.assertEqual(lag["observed"], 2)
        self.assertEqual(lag["missing"], 1)
        self.assertEqual(lag["mean"], 31)
        self.assertEqual(lag["median"], 31)
        self.assertEqual(lag["p50"], 31)
        self.assertAlmostEqual(lag["p95"], 58.9)
        self.assertEqual(lag["by_sample"]["clip"], {
            "mean": 62, "p50": 50, "p95": 100, "observed": 5, "missing": 0,
        })
        self.assertEqual(lag["by_sample"]["second"], {
            "mean": 0, "p50": 0, "p95": 0, "observed": 1, "missing": 1,
        })

    def test_replay_processing_time_excludes_audio_pacing(self):
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        class Session:
            def push(self, samples):
                advance(0.001)
                yield "東", ""

            def finish(self):
                advance(0.002)
                return "東京", ""

        events = []
        with (
            patch("ioy_research.benchmarking.e01.perf_counter", lambda: now),
            patch("ioy_research.benchmarking.e01.sleep", advance),
        ):
            text, processing = replay_stream(Session(), [0, 0, 0, 0], 2, events.append, sample_rate=1000)
        self.assertEqual(text, "東京")
        self.assertAlmostEqual(processing, 0.004)
        self.assertAlmostEqual(events[-1]["elapsed_ms"], 7)
        self.assertEqual(events[-1]["source_audio_ms"], 4)
