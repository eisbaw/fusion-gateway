"""Core fusion pipeline: N proposers (parallel) -> 1 judge synthesis.

    prompt --> [ proposer_1, proposer_2, ... proposer_N ]  (fired CONCURRENTLY)
                                |
                          collect proposals
                                |
                    judge (structured-analysis synthesis)
                                |
                          final answer

The judge does NOT merely pick a winner: its prompt embeds ALL proposals and
asks for a structured analysis (consensus / contradictions / coverage / unique
insights / blind spots) and then a final synthesized answer grounded in that
analysis (see JUDGE_SYSTEM / build_judge_prompt below).

Design:
  - CONFIG-DRIVEN, not hard-wired. A "role" is just a dataclass describing WHICH
    model at WHICH endpoint with WHAT sampling. Distinct proposer models and
    self-fusion (every role = the same served model) are the SAME code path --
    only the role values differ. Business logic (which models, how many) lives
    at the CALL SITE, not inside fuse().
  - COMPOSABLE: fuse() takes an injectable `transport` callable
    (role, messages) -> ChatResult. The default transport hits an
    OpenAI-compatible /v1/chat/completions endpoint via urllib (stdlib only);
    a mock transport drives the test suite with NO GPU and NO network.
  - TWO DISPATCH MODES for the proposer phase:
      * separate: N independent requests (works against ANY backend, and is the
        only way to give proposers distinct models/temperatures/seeds).
      * single (n=N): ONE request with `n=N` -> the engine prefills the shared
        prompt once and forks N decode branches. Measurably faster (~18% on a
        DGX Spark GB10) and equal quality; see the README. The catch: all N
        branches share ONE sampling config.
  - FAIL FAST + VERBOSE: a proposer or judge HTTP error is captured with context
    (which role, which endpoint) rather than silently dropped -- a fabricated
    "synthesis" over a half-failed panel would be worse than a loud abort. If
    ALL proposers fail the fusion aborts; a partial panel (>=1 good proposal)
    proceeds with the survivors.
  - SINGLE SOURCE OF TRUTH for token counts: we read the server's
    usage.completion_tokens and never re-estimate.

Self-fusion diversity: identical greedy proposals would make fusion pointless
(the judge would see N copies of one answer). So proposers use temperature > 0
with DISTINCT seeds (per-role `seed`), and the judge uses temperature 0 (greedy)
for a deterministic synthesis. This is set by the CALLER via the role dicts;
fuse() just honors whatever sampling each role specifies.

Run the offline self-test (no GPU, no deps):  python3 -m fusion_gateway.core --self-test
"""

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

# --------------------------------------------------------------------------- #
# Prompt templates (structured-analysis schema).
# --------------------------------------------------------------------------- #

# The judge is asked to first analyze, then synthesize. Keeping the schema
# explicit in the prompt is what turns "pick a winner" into "synthesize/cherry-
# pick". The final-line convention ("The answer is (X)") mirrors common eval
# answer-extraction so fused output parses with the same regex a solo baseline
# uses -- an apples-to-apples comparison.
JUDGE_SYSTEM = (
    "You are an expert judge synthesizing a final answer from a panel of "
    "candidate answers produced independently by several models. You do NOT "
    "simply pick one candidate; you critically analyze them and construct the "
    "best possible answer, grounded in that analysis."
)

JUDGE_ANALYSIS_INSTRUCTIONS = (
    "Analyze the candidate answers below along these axes, briefly:\n"
    "1. CONSENSUS: points where the candidates agree.\n"
    "2. CONTRADICTIONS: points where they disagree, and which is better supported.\n"
    "3. COVERAGE: aspects of the question only partially addressed.\n"
    "4. UNIQUE INSIGHTS: a correct point raised by only one candidate.\n"
    "5. BLIND SPOTS: errors or omissions common to the candidates.\n"
    "Then give the single best final answer, grounded in that analysis. If the "
    "original question specified an answer format (e.g. \"The answer is (X)\"), "
    "your final line MUST use that exact format."
)


@dataclass
class Role:
    """A single model role in the fusion panel (proposer or judge).

    All fields are config -- the SAME dataclass describes a distinct-model
    proposer and a self-fusion role; only the values differ.
    """
    name: str                       # human label, e.g. "proposer-1" / "judge"
    model: str                      # served model id/path (as the server knows it)
    base_url: str                   # e.g. http://localhost:8000  (no /v1 suffix)
    temperature: float = 0.0
    seed: Optional[int] = None      # distinct per proposer -> diverse proposals
    max_tokens: int = 4096
    api_key: str = "EMPTY"          # local servers ignore it; client still needs one
    timeout_s: int = 1200           # long reasoning generations need headroom


@dataclass
class ChatResult:
    """One chat-completion result. Single source of truth for its token counts:
    both fields are the server's reported usage, never re-estimated."""
    text: str
    completion_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text)


@dataclass
class FusionResult:
    """The full fusion trace: the N proposals + the judge synthesis + timing."""
    final_text: str
    proposals: list = field(default_factory=list)   # list[ChatResult]
    judge: Optional[ChatResult] = None
    proposer_wall_s: float = 0.0     # wall time of the PARALLEL proposer phase
    judge_wall_s: float = 0.0
    total_wall_s: float = 0.0
    # "judge" (synthesis ran) | "agree" (adaptive short-circuit) | "failed"
    routed: str = "judge"
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# Transport: pluggable (role, messages) -> ChatResult (stdlib urllib, no deps)
# --------------------------------------------------------------------------- #

def _post_chat(role: Role, payload: dict):
    """POST one /v1/chat/completions request. Returns (data, error, latency_s).

    Non-streaming so we read the server's authoritative usage.completion_tokens
    and finish_reason once. Raises nothing -- HTTP/timeout errors are returned
    as an error string so the caller decides (a single failed proposer must not
    crash a whole panel).
    """
    url = f"{role.base_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, body, {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {role.api_key}",
    })
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=role.timeout_s) as resp:
            data = json.load(resp)
    except Exception as e:  # noqa: BLE001 -- surface ANY failure with context
        return None, f"{role.name}@{url}: {type(e).__name__}: {e}", time.monotonic() - t0
    return data, None, time.monotonic() - t0


def _base_payload(role: Role, messages: list) -> dict:
    payload = {
        "model": role.model,
        "messages": messages,
        "max_tokens": role.max_tokens,
        "temperature": role.temperature,
        # stop strings deliberately OMITTED: reasoning models restate the prompt
        # and would self-truncate at a naive stop string.
    }
    if role.seed is not None:
        payload["seed"] = role.seed
    return payload


def _parse_choice(choice: dict, completion_tokens, prompt_tokens,
                  latency: float) -> ChatResult:
    msg = choice.get("message", {})
    return ChatResult(text=msg.get("content") or "",
                      completion_tokens=completion_tokens,
                      prompt_tokens=prompt_tokens,
                      finish_reason=choice.get("finish_reason"),
                      latency_s=latency)


def http_transport(role: Role, messages: list) -> ChatResult:
    """Default transport: one non-streaming chat call, one choice."""
    data, err, latency = _post_chat(role, _base_payload(role, messages))
    if err:
        return ChatResult(text="", error=err, latency_s=latency)
    try:
        choice = data["choices"][0]
        usage = data.get("usage", {}) or {}
    except (KeyError, IndexError, TypeError) as e:
        return ChatResult(text="", error=f"{role.name}: malformed response: {e}: {data!r:.200}",
                          latency_s=latency)
    return _parse_choice(choice, usage.get("completion_tokens"),
                         usage.get("prompt_tokens"), latency)


def http_transport_n(role: Role, messages: list, n: int) -> list:
    """Single-dispatch transport: ONE request with `n=n` -> n ChatResults.

    The engine prefills the shared prompt ONCE and forks n decode branches by
    construction -- this is the only reliable way to share the proposer prefill
    (concurrent separate requests get a 0% automatic-prefix-cache hit rate on
    some backends, because the N identical prompts arrive before any is cached;
    see the README). All branches share role's single sampling config.

    FAIL LOUD on a backend that ignores `n` (several OpenAI-compatible servers
    and most OpenRouter providers return one choice regardless): a silently
    shrunken panel would deliver solo quality labeled as fusion. On any error,
    returns a single-element list carrying it so the caller's all-failed check
    trips.
    """
    payload = _base_payload(role, messages)
    payload["n"] = n
    data, err, latency = _post_chat(role, payload)
    if err:
        return [ChatResult(text="", error=err, latency_s=latency)]
    try:
        choices = data["choices"]
        usage = data.get("usage", {}) or {}
    except (KeyError, TypeError) as e:
        return [ChatResult(text="", error=f"{role.name}: malformed response: {e}: {data!r:.200}",
                           latency_s=latency)]
    if not isinstance(choices, list) or len(choices) != n:
        got = len(choices) if isinstance(choices, list) else f"non-list {choices!r:.80}"
        return [ChatResult(
            text="",
            error=f"{role.name}: requested n={n} but backend returned {got} "
                  f"choice(s) -- backend likely does not support n>1; use "
                  f"separate-dispatch fuse() instead", latency_s=latency)]
    # Aggregate usage cannot be attributed per-branch: record it on the first
    # branch only, so summing over proposals stays truthful.
    out = []
    for i, choice in enumerate(choices):
        out.append(_parse_choice(choice,
                                 usage.get("completion_tokens") if i == 0 else None,
                                 usage.get("prompt_tokens") if i == 0 else None,
                                 latency))
    return out


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #

def build_proposer_messages(prompt: str, system: Optional[str] = None) -> list:
    """Messages for a proposer: just the user prompt (optionally a system role)."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


# Reasoning models (Qwen3, etc.) wrap their chain-of-thought in <think>..</think>
# before the committed answer. That raw CoT can be THOUSANDS of tokens; embedding
# several of them verbatim into the judge prompt (plus the judge's own generation)
# overflows a modest context window. It is also the WRONG input: the judge
# synthesizes over the proposers' committed ANSWERS, not their scratch reasoning.
# So we strip the think block before embedding.
_THINK_CLOSE_RE = re.compile(r".*</think>", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Drop a leading <think>..</think> reasoning block, keep the committed answer.

    - CLOSED think (</think> present): return everything AFTER the last </think>.
    - UNCLOSED think (opened, truncated at max_tokens before </think>): the model
      never committed an answer -> return "" so the judge is not fed a half-thought
      (an honest empty candidate rather than a misleading reasoning fragment).
    - No think tags: return the text unchanged.
    """
    if not text:
        return ""
    if "</think>" in text:
        return _THINK_CLOSE_RE.sub("", text, count=1).strip()
    if "<think>" in text:
        return ""
    return text.strip()


def build_judge_prompt(prompt: str, proposals: list) -> str:
    """Embed the ORIGINAL prompt + all candidate proposals into the judge prompt.

    `proposals` is a list of ChatResult; only successful ones are embedded, and
    each proposal's <think> reasoning is stripped (see strip_reasoning) so the
    judge sees committed answers, not raw CoT (avoids context overflow). A proposal
    that is reasoning-only (unclosed think, no answer) is skipped as unusable.
    """
    parts = [
        "ORIGINAL QUESTION / TASK:",
        prompt.strip(),
        "",
        "CANDIDATE ANSWERS FROM THE PANEL:",
    ]
    shown = 0
    for p in proposals:
        if not p.ok:
            continue
        answer = strip_reasoning(p.text)
        if not answer:
            continue
        shown += 1
        parts.append(f"\n--- Candidate {shown} ---\n{answer}")
    parts.append("")
    parts.append(JUDGE_ANALYSIS_INSTRUCTIONS)
    return "\n".join(parts)


def build_judge_messages(prompt: str, proposals: list,
                         judge_system: str = JUDGE_SYSTEM) -> list:
    return [
        {"role": "system", "content": judge_system},
        {"role": "user", "content": build_judge_prompt(prompt, proposals)},
    ]


# --------------------------------------------------------------------------- #
# The fusion pipeline
# --------------------------------------------------------------------------- #

def run_proposers(prompt: str, proposers: list, transport: Callable,
                  proposer_system: Optional[str] = None) -> list:
    """Fire all N proposer calls CONCURRENTLY; return list[ChatResult] in order.

    Concurrency matters even on one box: identical served model -> the engine
    batches the N proposer decode streams, so wall time ~ one long generation,
    not N of them. Results are returned in proposer order (not completion order)
    so the judge sees a stable panel.

    A transport that RAISES (the documented contract is to report errors
    in-band via ChatResult.error) is converted to a failed proposal with the
    role's name attached, so one buggy custom transport cannot crash the panel.
    """
    if not proposers:
        raise ValueError("run_proposers needs at least one proposer role")
    results = [None] * len(proposers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(proposers)) as ex:
        futs = {}
        for i, role in enumerate(proposers):
            msgs = build_proposer_messages(prompt, proposer_system)
            futs[ex.submit(transport, role, msgs)] = i
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:  # noqa: BLE001 -- keep the panel alive
                results[i] = ChatResult(
                    text="", error=f"{proposers[i].name}: transport raised "
                                   f"{type(e).__name__}: {e}")
    return results


def synthesize(prompt: str, proposals: list, proposer_wall: float, judge: Role,
               transport: Callable, judge_system: str = JUDGE_SYSTEM,
               t_start: Optional[float] = None) -> FusionResult:
    """The shared tail of EVERY pipeline: validate panel -> judge -> FusionResult.

    Public on purpose -- fuse(), fuse_single_dispatch() and adaptive_fuse() all
    end here, and embedders with their own proposal-gathering step should too.
    """
    if t_start is None:
        t_start = time.monotonic()
    good = [p for p in proposals if p.ok]
    if not good:
        errs = "; ".join(p.error or "empty" for p in proposals)
        return FusionResult(final_text="", proposals=proposals,
                            proposer_wall_s=proposer_wall,
                            total_wall_s=time.monotonic() - t_start,
                            routed="failed",
                            error=f"all {len(proposals)} proposers failed: {errs}")

    judge_msgs = build_judge_messages(prompt, proposals, judge_system)
    t1 = time.monotonic()
    judge_res = transport(judge, judge_msgs)
    judge_wall = time.monotonic() - t1

    if not judge_res.ok:
        return FusionResult(final_text="", proposals=proposals, judge=judge_res,
                            proposer_wall_s=proposer_wall, judge_wall_s=judge_wall,
                            total_wall_s=time.monotonic() - t_start,
                            routed="failed",
                            error=f"judge failed: {judge_res.error}")

    return FusionResult(final_text=judge_res.text, proposals=proposals,
                        judge=judge_res, proposer_wall_s=proposer_wall,
                        judge_wall_s=judge_wall,
                        total_wall_s=time.monotonic() - t_start)


def fuse(prompt: str, proposers: list, judge: Role, transport: Callable,
         proposer_system: Optional[str] = None,
         judge_system: str = JUDGE_SYSTEM) -> FusionResult:
    """Separate-dispatch pipeline: N parallel proposer requests -> judge.

    Use when proposers are DISTINCT models/endpoints/sampling configs. For
    self-fusion against one engine, prefer fuse_single_dispatch (prefill-once).
    """
    t_start = time.monotonic()
    t0 = time.monotonic()
    proposals = run_proposers(prompt, proposers, transport, proposer_system)
    proposer_wall = time.monotonic() - t0
    return synthesize(prompt, proposals, proposer_wall, judge, transport,
                      judge_system, t_start)


def fuse_messages(proposer_messages: list, judge_question: str, proposer: Role,
                  n: int, judge: Role,
                  transport_n: Callable = http_transport_n,
                  transport: Callable = http_transport,
                  judge_system: str = JUDGE_SYSTEM) -> FusionResult:
    """Single-dispatch (n=N) pipeline over an explicit message list.

    ONE proposer request forks N decode branches, so the shared prompt is
    prefilled once by construction. `proposer_messages` go to the proposers
    VERBATIM (system prompt / multi-turn history included); `judge_question`
    is the text the judge is told it is synthesizing an answer to -- for a
    chat, the last user turn. Requires temperature>0 on `proposer`: all
    branches share its sampling config, so greedy would produce N identical
    proposals and the panel would be pointless.
    """
    if n < 2:
        raise ValueError(f"fusion needs >=2 proposer branches, got n={n}")
    if proposer.temperature <= 0.0:
        raise ValueError("single-dispatch proposer needs temperature>0: all "
                         "branches share one sampling config, so greedy would "
                         "produce N identical proposals")
    t_start = time.monotonic()
    t0 = time.monotonic()
    proposals = transport_n(proposer, proposer_messages, n)
    proposer_wall = time.monotonic() - t0
    return synthesize(judge_question, proposals, proposer_wall, judge,
                      transport, judge_system, t_start)


def fuse_single_dispatch(prompt: str, proposer: Role, n: int, judge: Role,
                         transport_n: Callable = http_transport_n,
                         transport: Callable = http_transport,
                         proposer_system: Optional[str] = None,
                         judge_system: str = JUDGE_SYSTEM) -> FusionResult:
    """Prompt-string convenience wrapper around fuse_messages()."""
    return fuse_messages(build_proposer_messages(prompt, proposer_system),
                         prompt, proposer, n, judge,
                         transport_n=transport_n, transport=transport,
                         judge_system=judge_system)


def solo(prompt: str, role: Role, transport: Callable,
         system: Optional[str] = None) -> ChatResult:
    """A single (non-fusion) call -- the baseline fusion is compared against."""
    return transport(role, build_proposer_messages(prompt, system))


# --------------------------------------------------------------------------- #
# Config helpers: build self-fusion and distinct-model panels.
# --------------------------------------------------------------------------- #

def self_fusion_roles(model: str, base_url: str, n_proposers: int,
                      proposer_temp: float = 0.7, base_seed: int = 1000,
                      max_tokens: int = 4096, timeout_s: int = 1200,
                      api_key: str = "EMPTY"):
    """Self-fusion: one served model, N diverse proposers (distinct seeds) + 1 judge.

    Returns (proposers, judge). Proposers share the model but get DISTINCT seeds
    at temperature>0 so their proposals actually differ; the judge is the SAME
    model at temperature 0 (deterministic synthesis).
    """
    proposers = [
        Role(name=f"proposer-{i+1}", model=model, base_url=base_url,
             temperature=proposer_temp, seed=base_seed + i,
             max_tokens=max_tokens, timeout_s=timeout_s, api_key=api_key)
        for i in range(n_proposers)
    ]
    judge = Role(name="judge", model=model, base_url=base_url,
                 temperature=0.0, seed=None, max_tokens=max_tokens,
                 timeout_s=timeout_s, api_key=api_key)
    return proposers, judge


def distinct_fusion_roles(proposer_specs: list, judge_spec: dict):
    """Distinct panel: different proposer models + a distinct judge.

    proposer_specs: list of dicts {model, base_url, temperature?, seed?, ...}
    judge_spec:     dict {model, base_url, ...}
    Same code path as self-fusion -- only the role dicts differ. This is how you
    point the gateway at e.g. OpenRouter with three different proposer models.
    A spec may carry its own `name`; otherwise proposer-<i> / judge is assigned.
    """
    proposers = []
    for i, spec in enumerate(proposer_specs):
        spec = dict(spec)
        proposers.append(Role(name=spec.pop("name", f"proposer-{i+1}"), **spec))
    judge_spec = dict(judge_spec)
    judge = Role(name=judge_spec.pop("name", "judge"), **judge_spec)
    return proposers, judge


# --------------------------------------------------------------------------- #
# Offline self-test (mock transport, no GPU / no network / no deps)
# --------------------------------------------------------------------------- #

def _self_test() -> int:
    """Prove the pipeline SHAPE with a mock transport: N proposer calls fire, the
    judge sees ALL proposals, a synthesis is returned. No server involved.
    The test suite under tests/ covers the same ground and more; this entry
    point exists so `python3 -m fusion_gateway.core --self-test` works with
    zero third-party packages installed."""
    print("== core.py self-test (mock transport, no GPU) ==")
    calls = []  # record every (role_name, model, messages) the transport sees

    def mock_transport(role: Role, messages: list) -> ChatResult:
        calls.append({"name": role.name, "model": role.model, "seed": role.seed,
                      "temperature": role.temperature, "messages": messages})
        if role.name == "judge":
            user = messages[-1]["content"]
            return ChatResult(text=f"SYNTHESIS[len={len(user)}]. The answer is (C)",
                              completion_tokens=12, finish_reason="stop")
        return ChatResult(text=f"proposal from {role.name} (seed={role.seed}). "
                               f"The answer is ({'ABCD'[(role.seed or 0) % 4]})",
                          completion_tokens=8, finish_reason="stop")

    failures = 0

    def check(cond, label):
        nonlocal failures
        status = "PASS" if cond else "FAIL"
        if not cond:
            failures += 1
        print(f"  [{status}] {label}")

    # --- self-fusion 2+1, separate dispatch ---------------------------------
    proposers, judge = self_fusion_roles("mock-model", "http://mock:8000",
                                         n_proposers=2)
    res = fuse("What is 2+2?", proposers, judge, mock_transport)
    prop_calls = [c for c in calls if c["name"].startswith("proposer")]
    judge_calls = [c for c in calls if c["name"] == "judge"]
    check(len(prop_calls) == 2, "2+1: exactly 2 proposer calls fired")
    check(len(judge_calls) == 1, "2+1: exactly 1 judge call fired")
    check(len({c["seed"] for c in prop_calls}) == 2,
          "2+1: proposers got DISTINCT seeds (diversity plumbing)")
    check(judge_calls[0]["temperature"] == 0.0,
          "2+1: judge uses temperature 0.0 (deterministic synthesis)")
    judge_prompt = judge_calls[0]["messages"][-1]["content"]
    check("proposer-1" in judge_prompt and "proposer-2" in judge_prompt,
          "2+1: judge prompt embeds BOTH proposals")
    check(res.final_text.startswith("SYNTHESIS"),
          "2+1: fusion returns the judge synthesis as final answer")

    # --- single dispatch (n=N) ----------------------------------------------
    calls.clear()
    n_calls = []

    def mock_transport_n(role: Role, messages: list, n: int) -> list:
        n_calls.append({"n": n, "messages": messages})
        return [ChatResult(text=f"branch-{i}. The answer is ({'ABC'[i]})",
                           completion_tokens=8 if i == 0 else None,
                           finish_reason="stop") for i in range(n)]

    prop = Role(name="proposer", model="m", base_url="http://mock:8000",
                temperature=0.7)
    res_n = fuse_single_dispatch("q?", prop, 3, judge,
                                 transport_n=mock_transport_n,
                                 transport=mock_transport)
    check(len(n_calls) == 1 and n_calls[0]["n"] == 3,
          "n=N: exactly ONE proposer request carrying n=3")
    check(res_n.final_text.startswith("SYNTHESIS"), "n=N: returns judge synthesis")

    # --- fail fast: all proposers fail -> abort, judge never called ---------
    def failing_transport(role: Role, messages: list) -> ChatResult:
        if role.name == "judge":
            return ChatResult(text="SHOULD NOT BE CALLED")
        return ChatResult(text="", error="simulated proposer HTTP 500")

    proposers, judge2 = self_fusion_roles("m", "http://x:8000", n_proposers=2)
    failres = fuse("q", proposers, judge2, failing_transport)
    check(failres.error is not None and "all 2 proposers failed" in failres.error,
          "fail-fast: all-proposers-fail aborts with context (no fake synthesis)")
    check(failres.judge is None, "fail-fast: judge is NOT called when panel is empty")

    print(f"== self-test: {'ALL PASS' if failures == 0 else str(failures)+' FAILURES'} ==")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusion (N proposers + judge) client")
    ap.add_argument("--self-test", action="store_true",
                    help="Run the offline mock self-test (no GPU) and exit")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", help="served model id/path (self-fusion: all roles)")
    ap.add_argument("--n-proposers", type=int, default=2)
    ap.add_argument("--proposer-temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--separate-dispatch", action="store_true",
                    help="N independent proposer requests instead of one n=N request")
    ap.add_argument("--prompt", default="Explain why the sky is blue in two sentences.")
    ap.add_argument("--json", action="store_true", help="emit the full trace as JSON")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    if not args.model:
        ap.error("--model is required unless --self-test")

    proposers, judge = self_fusion_roles(
        args.model, args.base_url, args.n_proposers,
        proposer_temp=args.proposer_temp, max_tokens=args.max_tokens)
    if args.separate_dispatch:
        res = fuse(args.prompt, proposers, judge, http_transport)
    else:
        res = fuse_single_dispatch(args.prompt, proposers[0], args.n_proposers,
                                   judge)
    if res.error:
        print(f"FUSION ERROR: {res.error}", file=sys.stderr)
        return 1
    if args.json:
        out = {
            "final_text": res.final_text,
            "proposer_wall_s": round(res.proposer_wall_s, 2),
            "judge_wall_s": round(res.judge_wall_s, 2),
            "total_wall_s": round(res.total_wall_s, 2),
            "proposals": [{"text": p.text, "tokens": p.completion_tokens,
                           "finish": p.finish_reason, "error": p.error}
                          for p in res.proposals],
            "judge_tokens": res.judge.completion_tokens if res.judge else None,
        }
        print(json.dumps(out, indent=2))
    else:
        print(f"=== FUSION ({args.n_proposers} proposers + judge) ===")
        for i, p in enumerate(res.proposals):
            head = (p.text or p.error or "")[:120].replace("\n", " ")
            print(f"  proposer-{i+1}: {head}...")
        print(f"--- FINAL SYNTHESIS ---\n{res.final_text}")
        print(f"[proposer_wall={res.proposer_wall_s:.1f}s "
              f"judge_wall={res.judge_wall_s:.1f}s total={res.total_wall_s:.1f}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
