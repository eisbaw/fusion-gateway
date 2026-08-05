"""Adaptive gating tests: agree -> skip the judge; disagree/unparseable -> judge."""

import unittest

from fusion_gateway import core
from fusion_gateway.adaptive import adaptive_fuse


def make_transports(branch_texts, judge_calls):
    def transport_n(role, messages, n):
        assert n == 2, "adaptive policy runs exactly 2 proposers"
        return [core.ChatResult(text=t, completion_tokens=5, finish_reason="stop")
                for t in branch_texts]

    def transport(role, messages):
        judge_calls.append(messages)
        return core.ChatResult(text="JUDGED. The answer is (B)",
                            completion_tokens=7, finish_reason="stop")
    return transport_n, transport


def roles():
    proposer = core.Role(name="proposer", model="m", base_url="http://x:8000",
                      temperature=0.7)
    judge = core.Role(name="judge", model="m", base_url="http://x:8000")
    return proposer, judge


class TestAdaptiveGating(unittest.TestCase):
    def test_agreement_skips_judge_and_returns_full_proposal(self):
        judge_calls = []
        tn, t = make_transports(["I think hard. The answer is (B)",
                                 "Different words, same call. The answer is (B)"],
                                judge_calls)
        proposer, judge = roles()
        res = adaptive_fuse("q?", proposer, judge, transport_n=tn, transport=t)
        self.assertEqual(res.routed, "agree")
        self.assertEqual(judge_calls, [])
        self.assertIsNone(res.judge)
        # full proposal text, not just the bare letter
        self.assertEqual(res.final_text, "I think hard. The answer is (B)")
        self.assertEqual(res.judge_wall_s, 0.0)

    def test_disagreement_routes_to_judge(self):
        judge_calls = []
        tn, t = make_transports(["The answer is (A)", "The answer is (C)"],
                                judge_calls)
        proposer, judge = roles()
        res = adaptive_fuse("q?", proposer, judge, transport_n=tn, transport=t)
        self.assertEqual(res.routed, "judge")
        self.assertEqual(len(judge_calls), 1)
        self.assertTrue(res.final_text.startswith("JUDGED"))

    def test_unextractable_answers_route_to_judge_not_fake_agreement(self):
        judge_calls = []
        tn, t = make_transports(["free-form prose, no commitment",
                                 "other free-form prose"], judge_calls)
        proposer, judge = roles()
        res = adaptive_fuse("q?", proposer, judge, transport_n=tn, transport=t)
        self.assertEqual(res.routed, "judge")
        self.assertEqual(len(judge_calls), 1)

    def test_dead_branch_breaks_agreement_judge_runs_with_survivor(self):
        # One branch failed: a None prediction can never count as agreement,
        # so the judge runs over the surviving proposal.
        judge_calls = []

        def transport_n(role, messages, n):
            return [core.ChatResult(text="", error="branch failed"),
                    core.ChatResult(text="The answer is (D)", completion_tokens=5,
                                 finish_reason="stop")]

        _, t = make_transports([], judge_calls)
        proposer, judge = roles()
        res = adaptive_fuse("q?", proposer, judge, transport_n=transport_n,
                            transport=t)
        self.assertEqual(res.routed, "judge")
        self.assertIsNone(res.error)
        self.assertEqual(len(judge_calls), 1)

    def test_greedy_proposer_rejected(self):
        proposer, judge = roles()
        proposer.temperature = 0.0
        with self.assertRaises(ValueError):
            adaptive_fuse("q", proposer, judge,
                          transport_n=lambda r, m, n: [],
                          transport=lambda r, m: None)


if __name__ == "__main__":
    unittest.main()
