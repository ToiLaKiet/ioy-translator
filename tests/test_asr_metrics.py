import unittest

from ioy_research.evaluation.asr_metrics import score_asr


class ASRMetricsTests(unittest.TestCase):
    def test_word_accuracy_includes_insertions(self):
        scores = score_asr(
            {"ja": ("ja_jp", "猫"), "vi": ("vi_vn", "Tôi ăn cơm")},
            {"ja": "猫がいる", "vi": "tôi ăn cam"},
        )
        self.assertEqual(list(scores), ["text_quality"])
        ja = scores["text_quality"]["ja_jp"]
        vi = scores["text_quality"]["vi_vn"]
        self.assertEqual(ja["wer"], 2)
        self.assertEqual(ja["word_accuracy"], -1)
        self.assertAlmostEqual(vi["wer"], 1 / 3)
        self.assertAlmostEqual(vi["word_accuracy"], 2 / 3)
