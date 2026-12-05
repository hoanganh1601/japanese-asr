"""Regression checks for base-confirmed removal of extra Japanese repeats."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from jap_repetition import has_repeated_jap_item, repair_jap_repeated_items


class RepetitionTests(unittest.TestCase):
    def setUp(self):
        self.lo = "お父さんとお兄ちゃんとお兄ちゃんとお兄ちゃんの彼女だけでした。"
        self.base = "お父さんとお兄ちゃんとお兄ちゃんの彼女だけでした。"

    def test_removes_only_surplus_copy_and_preserves_punctuation(self):
        self.assertTrue(has_repeated_jap_item(self.lo))
        self.assertEqual(repair_jap_repeated_items(self.lo, self.base.rstrip("。")), self.base)

    def test_preserves_intentional_repetition_when_base_agrees(self):
        self.assertEqual(repair_jap_repeated_items(self.lo, self.lo), self.lo)
        emphatic = "この道が本当に、本当に、本当に大切です。"
        self.assertFalse(has_repeated_jap_item(emphatic))
        self.assertEqual(repair_jap_repeated_items(emphatic, "この道が本当に大切です。"), emphatic)

    def test_does_not_change_when_surrounding_words_differ(self):
        different = "お父さんとお兄ちゃんとお兄ちゃんの友達だけでした。"
        self.assertEqual(repair_jap_repeated_items(self.lo, different), self.lo)

    def test_does_not_change_when_confirmation_is_ambiguous(self):
        self.assertEqual(repair_jap_repeated_items(self.lo, self.base * 2), self.lo)
        self.assertFalse(has_repeated_jap_item(self.base))


if __name__ == "__main__":
    unittest.main()
