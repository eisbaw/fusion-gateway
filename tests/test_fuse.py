"""Proposer/judge orchestration tests -- all through a mock transport (no GPU)."""

import unittest

from fusion_gateway import core


def make_mock_transport(calls):
    """Records every call; proposers echo their seed, judge echoes prompt size."""
    def mock_transport(role, messages):
        calls.append({"name": role.name, "model": role.model, "seed": role.seed,
                      "temperature": role.temperature, "messages": messages})
        if role.name == "judge":
            user = messages[-1]["content"]
            return core.ChatResult(text=f"SYNTHESIS[len={len(user)}]. The answer is (C)",
                                completion_tokens=12, finish_reason="stop")
        return core.ChatResult(text=f"proposal from {role.name} (seed={role.seed}). "
                                 f"The answer is ({'ABCD'[(role.seed or 0) % 4]})",
                            completion_tokens=8, finish_reason="stop")
    return mock_transport


class TestOrchestration(unittest.TestCase):
    def _run(self, n_proposers):
        calls = []
        proposers, judge = core.self_fusion_roles("mock-model", "http://mock:8000",
                                               n_proposers=n_proposers)
        res = core.fuse("What is 2+2?", proposers, judge, make_mock_transport(calls))
        return calls, res

    def test_two_plus_one_fires_exactly_two_proposers_and_one_judge(self):
        calls, _ = self._run(2)
        self.assertEqual(len([c for c in calls if c["name"].startswith("proposer")]), 2)
        self.assertEqual(len([c for c in calls if c["name"] == "judge"]), 1)

    def test_proposers_get_distinct_seeds(self):
        calls, _ = self._run(3)
        seeds = {c["seed"] for c in calls if c["name"].startswith("proposer")}
        self.assertEqual(len(seeds), 3)

    def test_judge_is_greedy_proposers_are_not(self):
        calls, _ = self._run(2)
        judge = next(c for c in calls if c["name"] == "judge")
        self.assertEqual(judge["temperature"], 0.0)
        for c in calls:
            if c["name"].startswith("proposer"):
                self.assertGreater(c["temperature"], 0.0)

    def test_judge_prompt_embeds_all_proposals_and_analysis_axes(self):
        calls, _ = self._run(2)
        judge_prompt = next(c for c in calls if c["name"] == "judge")["messages"][-1]["content"]
        self.assertIn("proposer-1", judge_prompt)
        self.assertIn("proposer-2", judge_prompt)
        for axis in ("CONSENSUS", "CONTRADICTIONS", "COVERAGE",
                     "UNIQUE INSIGHTS", "BLIND SPOTS"):
            self.assertIn(axis, judge_prompt)

    def test_final_answer_is_judge_synthesis_with_full_trace(self):
        _, res = self._run(2)
        self.assertTrue(res.final_text.startswith("SYNTHESIS"))
        self.assertEqual(len(res.proposals), 2)
        self.assertIsNotNone(res.judge)
        self.assertIsNone(res.error)

    def test_distinct_models_all_called_config_driven(self):
        calls = []
        props, judge = core.distinct_fusion_roles(
            proposer_specs=[
                {"model": "modelA", "base_url": "http://a:8000", "temperature": 0.7},
                {"model": "modelB", "base_url": "http://b:8000", "temperature": 0.7},
            ],
            judge_spec={"model": "judgeC", "base_url": "http://c:8000"})
        core.fuse("q", props, judge, make_mock_transport(calls))
        self.assertEqual({c["model"] for c in calls}, {"modelA", "modelB", "judgeC"})


class TestFailureHandling(unittest.TestCase):
    def test_all_proposers_fail_aborts_without_calling_judge(self):
        def failing_transport(role, messages):
            if role.name == "judge":
                return core.ChatResult(text="SHOULD NOT BE CALLED")
            return core.ChatResult(text="", error="simulated proposer HTTP 500")

        proposers, judge = core.self_fusion_roles("m", "http://x:8000", n_proposers=2)
        res = core.fuse("q", proposers, judge, failing_transport)
        self.assertIsNotNone(res.error)
        self.assertIn("all 2 proposers failed", res.error)
        self.assertIsNone(res.judge)

    def test_partial_panel_proceeds_with_survivor(self):
        state = {"n": 0}

        def flaky_transport(role, messages):
            if role.name == "judge":
                return core.ChatResult(text="SYNTH. The answer is (A)",
                                    completion_tokens=5, finish_reason="stop")
            state["n"] += 1
            if state["n"] == 1:
                return core.ChatResult(text="", error="simulated one-off failure")
            return core.ChatResult(text="good proposal. The answer is (A)",
                                completion_tokens=5, finish_reason="stop")

        proposers, judge = core.self_fusion_roles("m", "http://x:8000", n_proposers=2)
        res = core.fuse("q", proposers, judge, flaky_transport)
        self.assertIsNone(res.error)
        self.assertTrue(res.final_text.startswith("SYNTH"))

    def test_judge_failure_is_reported_not_fabricated(self):
        def transport(role, messages):
            if role.name == "judge":
                return core.ChatResult(text="", error="judge HTTP 500")
            return core.ChatResult(text="fine. The answer is (A)",
                                completion_tokens=5, finish_reason="stop")

        proposers, judge = core.self_fusion_roles("m", "http://x:8000", n_proposers=2)
        res = core.fuse("q", proposers, judge, transport)
        self.assertIn("judge failed", res.error)
        self.assertEqual(res.final_text, "")


class TestReasoningStrip(unittest.TestCase):
    def test_closed_think_keeps_committed_answer(self):
        self.assertEqual(core.strip_reasoning("<think>long cot</think>\nThe answer is (B)"),
                         "The answer is (B)")

    def test_unclosed_think_yields_empty(self):
        self.assertEqual(core.strip_reasoning("<think>truncated, never closed"), "")

    def test_plain_text_unchanged(self):
        self.assertEqual(core.strip_reasoning("plain answer. The answer is (C)"),
                         "plain answer. The answer is (C)")

    def test_judge_prompt_drops_reasoning_only_proposal(self):
        jp = core.build_judge_prompt("Q?", [
            core.ChatResult(text="<think>never closed", completion_tokens=3,
                         finish_reason="length"),
            core.ChatResult(text="<think>done</think>\nThe answer is (A)",
                         completion_tokens=5, finish_reason="stop"),
        ])
        self.assertNotIn("never closed", jp)
        self.assertIn("Candidate 1", jp)
        self.assertNotIn("Candidate 2", jp)


if __name__ == "__main__":
    unittest.main()
