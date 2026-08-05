"""n=N single-request dispatch vs N separate requests.

The load-bearing claim: single dispatch issues exactly ONE proposer request
carrying n=N (so the backend prefills the shared prompt once and forks N decode
branches), while separate dispatch issues N independent requests. Both feed the
identical judge tail.
"""

import unittest

from fusion_gateway import core


def judge_transport(record):
    def transport(role, messages):
        record.append({"name": role.name, "messages": messages})
        return core.ChatResult(text="SYNTH. The answer is (A)",
                            completion_tokens=10, finish_reason="stop")
    return transport


class TestSingleDispatch(unittest.TestCase):
    def _fuse_nN(self, n, branch_texts=None):
        n_calls, other_calls = [], []

        def transport_n(role, messages, k):
            n_calls.append({"n": k, "role": role, "messages": messages})
            texts = branch_texts or [f"branch-{i}. The answer is ({'ABCDEFG'[i]})"
                                     for i in range(k)]
            return [core.ChatResult(text=t, completion_tokens=8 if i == 0 else None,
                                 finish_reason="stop")
                    for i, t in enumerate(texts)]

        proposer = core.Role(name="proposer", model="m", base_url="http://x:8000",
                          temperature=0.7)
        judge = core.Role(name="judge", model="m", base_url="http://x:8000")
        res = core.fuse_single_dispatch("q?", proposer, n, judge,
                                     transport_n=transport_n,
                                     transport=judge_transport(other_calls))
        return n_calls, other_calls, res

    def test_exactly_one_proposer_request_with_n_set(self):
        n_calls, other_calls, res = self._fuse_nN(3)
        self.assertEqual(len(n_calls), 1)
        self.assertEqual(n_calls[0]["n"], 3)
        # the only other call is the judge -- no per-proposer requests
        self.assertEqual([c["name"] for c in other_calls], ["judge"])
        self.assertIsNone(res.error)

    def test_judge_sees_every_branch(self):
        _, other_calls, _ = self._fuse_nN(3)
        judge_prompt = other_calls[0]["messages"][-1]["content"]
        for i in range(3):
            self.assertIn(f"branch-{i}", judge_prompt)

    def test_separate_dispatch_issues_n_requests(self):
        calls = []

        def transport(role, messages):
            calls.append(role.name)
            if role.name == "judge":
                return core.ChatResult(text="SYNTH", completion_tokens=1,
                                    finish_reason="stop")
            return core.ChatResult(text=f"p from {role.name}", completion_tokens=1,
                                finish_reason="stop")

        proposers, judge = core.self_fusion_roles("m", "http://x:8000", n_proposers=3)
        core.fuse("q", proposers, judge, transport)
        self.assertEqual(sum(1 for c in calls if c.startswith("proposer")), 3)

    def test_greedy_proposer_rejected(self):
        proposer = core.Role(name="proposer", model="m", base_url="http://x:8000",
                          temperature=0.0)
        judge = core.Role(name="judge", model="m", base_url="http://x:8000")
        with self.assertRaises(ValueError):
            core.fuse_single_dispatch("q", proposer, 3, judge,
                                   transport_n=lambda r, m, n: [],
                                   transport=lambda r, m: None)

    def test_panel_of_one_rejected(self):
        proposer = core.Role(name="proposer", model="m", base_url="http://x:8000",
                          temperature=0.7)
        judge = core.Role(name="judge", model="m", base_url="http://x:8000")
        with self.assertRaises(ValueError):
            core.fuse_single_dispatch("q", proposer, 1, judge,
                                   transport_n=lambda r, m, n: [],
                                   transport=lambda r, m: None)

    def test_transport_error_aborts_before_judge(self):
        judge_calls = []

        def failing_transport_n(role, messages, n):
            return [core.ChatResult(text="", error="connection refused")]

        proposer = core.Role(name="proposer", model="m", base_url="http://x:8000",
                          temperature=0.7)
        judge = core.Role(name="judge", model="m", base_url="http://x:8000")
        res = core.fuse_single_dispatch("q", proposer, 3, judge,
                                     transport_n=failing_transport_n,
                                     transport=judge_transport(judge_calls))
        self.assertIsNotNone(res.error)
        self.assertEqual(judge_calls, [])

    def test_aggregate_usage_recorded_once_not_per_branch(self):
        n_calls, _, res = self._fuse_nN(3)
        tokens = [p.completion_tokens for p in res.proposals]
        self.assertEqual(tokens, [8, None, None])


if __name__ == "__main__":
    unittest.main()
