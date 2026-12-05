"""Regression checks for displayed ASR errors; no model/GPU required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asr_data_utils import compute_metrics
from asr_ui_results import aligned_errors, render_results


class AlignmentTests(unittest.TestCase):
    def test_alignment_agrees_with_all_displayed_scores(self):
        cases = [
            ("私は猫が好きです", "私は犬が好きです"),
            ("私は猫が好きです", "猫が好きです"),
            ("私は猫が好きです", "私は猫がとても好きです"),
            ("猫です", ""), ("猫です", "猫です"),
            ("今日は二十人です", "今日は20人です"),
        ]
        for ref, pred in cases:
            scores = compute_metrics([ref], [pred], "JAP")
            for mode, key in [("ITN Morph-WER", "itn_morph_wer"),
                              ("Morph-WER", "morph_wer"), ("ITN CER", "itn_cer")]:
                with self.subTest(ref=ref, pred=pred, mode=mode):
                    result = aligned_errors(ref, pred, mode)
                    self.assertAlmostEqual(result["error_pct"], scores[key] * 100)

    def test_types_and_colors(self):
        ref = "私は猫が好きです"
        for pred, key, color in [("私は犬が好きです", "substitutions", "sub"),
                                 ("猫が好きです", "deletions", "del"),
                                 ("私は猫がとても好きです", "insertions", "ins")]:
            with self.subTest(key=key):
                result = aligned_errors(ref, pred, "ITN Morph-WER")
                self.assertGreater(result[key], 0)
                self.assertIn(color, [err["class"] for err in result["errors"]])

    def test_untrusted_prediction_is_escaped(self):
        record = {"reference": "", "base_text": "", "lora_text": "<script>alert(1)</script>",
                  "details": {"audio_sec": 1, "lora_num_beams": 3,
                              "lora": {"infer_sec": .2, "rtf": .2}}}
        html = render_results(record)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_missing_reference_has_no_zero_score(self):
        record = {"reference": "", "lora_text": "こんにちは", "base_text": "",
                  "details": {"audio_sec": 1, "lora_num_beams": 3,
                              "lora": {"infer_sec": .2, "rtf": .2}}}
        html = render_results(record)
        self.assertIn("Nhập transcript đúng", html)
        self.assertNotIn("0.00%", html)


if __name__ == "__main__":
    unittest.main()
