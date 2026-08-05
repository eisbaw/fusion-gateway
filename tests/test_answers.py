"""Committed-answer extraction tests (the adaptive router's agreement signal)."""

import unittest

from fusion_gateway.answers import extract_answer, proposals_agree


class TestExtractAnswer(unittest.TestCase):
    def test_canonical_form(self):
        self.assertEqual(extract_answer("Thus, the answer is (C)."), "C")

    def test_without_parens(self):
        self.assertEqual(extract_answer("the answer is D"), "D")

    def test_answer_colon_form(self):
        self.assertEqual(extract_answer("Answer: (B)"), "B")

    def test_letter_paren_fallback(self):
        self.assertEqual(extract_answer("so (D) is correct"), "D")

    def test_last_commitment_wins(self):
        text = "Maybe the answer is (A)... on reflection, the answer is (J)"
        self.assertEqual(extract_answer(text), "J")

    def test_case_insensitive_and_ten_way(self):
        self.assertEqual(extract_answer("the ANSWER IS (j)"), "J")

    def test_boxed_value(self):
        self.assertEqual(extract_answer(r"we get \boxed{42}"), "42")

    def test_multiple_choice_preferred_over_boxed(self):
        self.assertEqual(extract_answer(r"\boxed{7}. The answer is (B)"), "B")

    def test_prose_returns_none(self):
        self.assertIsNone(extract_answer("Photosynthesis converts light to sugar."))

    def test_empty_and_none(self):
        self.assertIsNone(extract_answer(""))
        self.assertIsNone(extract_answer(None))


class TestProposalsAgree(unittest.TestCase):
    def test_identical_extractable_answers_agree(self):
        self.assertTrue(proposals_agree(["B", "B"]))

    def test_different_answers_disagree(self):
        self.assertFalse(proposals_agree(["B", "C"]))

    def test_unextractable_never_counts_as_agreement(self):
        self.assertFalse(proposals_agree([None, None]))
        self.assertFalse(proposals_agree(["B", None]))
        self.assertFalse(proposals_agree([None, "B"]))

    def test_empty_panel_disagrees(self):
        self.assertFalse(proposals_agree([]))


if __name__ == "__main__":
    unittest.main()
