"""Difficulty-routed adaptive fusion: fuse only when the panel disagrees.

Always-fuse spends 3-4x compute on EVERY prompt, but most prompts are easy and
a solo answer already gets them right. The adaptive policy:

    1. Run 2 proposers (one n=2 single-dispatch request: prefill once).
    2. Extract each proposal's committed answer (answers.extract_answer).
    3. AGREE  -> accept the agreed answer, SKIP the judge (2 generations).
    4. DISAGREE (or unextractable) -> run the judge over both proposals
       (3 generations) -- the standard fusion tail.

Measured on a DGX Spark GB10 (MMLU-Pro n=100, same questions/seed as the
always-fuse runs): 86.0% accuracy at 2.19 average generations vs always-fuse
3+1's 86.0% at 4 generations -- equal quality at roughly half the compute,
with 81% of questions skipping the judge entirely. Proposer agreement is the
difficulty signal, and it is free: no extra probe call, no logprobs needed.

Scope note: agreement is only decidable for prompts with an extractable
committed answer (multiple-choice / boxed formats). When extraction fails the
router falls back to judging -- correctness is never traded for the shortcut.
"""

import time
from typing import Callable, Optional

from .answers import extract_answer, proposals_agree
from .core import (JUDGE_SYSTEM, FusionResult, Role, build_proposer_messages,
                   http_transport, http_transport_n, synthesize)

# Agreement between exactly two independent draws is the difficulty signal;
# more draws would spend the compute the policy exists to save.
ADAPTIVE_PANEL = 2


def adaptive_fuse_messages(proposer_messages: list, judge_question: str,
                           proposer: Role, judge: Role,
                           transport_n: Callable = http_transport_n,
                           transport: Callable = http_transport,
                           extract: Callable = extract_answer,
                           judge_system: str = JUDGE_SYSTEM) -> FusionResult:
    """2 proposers -> agree: accept / disagree: judge, over an explicit message
    list (see core.fuse_messages for the messages/judge_question split).

    Returns a FusionResult whose `routed` field is "agree" (judge skipped) or
    "judge". On agreement the returned final_text is the full text of the first
    successful proposal that committed to the consensus answer (not just the
    bare letter), so the client still gets a complete response.
    """
    if proposer.temperature <= 0.0:
        raise ValueError("adaptive proposer needs temperature>0 (branches share "
                         "one sampling config; greedy would always 'agree')")
    t_start = time.monotonic()
    t0 = time.monotonic()
    proposals = transport_n(proposer, proposer_messages, ADAPTIVE_PANEL)
    proposer_wall = time.monotonic() - t0

    preds = [extract(p.text) if p.ok else None for p in proposals]
    if proposals_agree(preds):
        winner = next(p for p, pred in zip(proposals, preds)
                      if p.ok and pred == preds[0])
        return FusionResult(final_text=winner.text, proposals=proposals,
                            judge=None, proposer_wall_s=proposer_wall,
                            judge_wall_s=0.0,
                            total_wall_s=time.monotonic() - t_start,
                            routed="agree")

    return synthesize(judge_question, proposals, proposer_wall, judge,
                      transport, judge_system, t_start)


def adaptive_fuse(prompt: str, proposer: Role, judge: Role,
                  transport_n: Callable = http_transport_n,
                  transport: Callable = http_transport,
                  extract: Callable = extract_answer,
                  proposer_system: Optional[str] = None,
                  judge_system: str = JUDGE_SYSTEM) -> FusionResult:
    """Prompt-string convenience wrapper around adaptive_fuse_messages()."""
    return adaptive_fuse_messages(
        build_proposer_messages(prompt, proposer_system), prompt, proposer,
        judge, transport_n=transport_n, transport=transport, extract=extract,
        judge_system=judge_system)
