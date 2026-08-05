# fusion-gateway

An OpenAI-compatible gateway that **fuses N generations into one answer**.
Zero dependencies (Python stdlib only), tested without a GPU.

![Fusion pipeline: the prompt fans out to N parallel proposers via one n=N request (prefill once, N decode branches); a judge performs structured analysis over the proposals — consensus, contradictions, coverage, unique insights, blind spots — and synthesizes the final answer](docs/pipeline.svg)

## The core idea

N **proposers** independently generate candidate answers to the same prompt; a
**judge** then reads all candidates and *synthesizes* a final answer — it does
not merely vote or pick a winner. The judge prompt demands a structured
analysis first (consensus, contradictions, coverage, unique insights, blind
spots) and only then a final answer grounded in that analysis, which is what
turns "pick one" into "cherry-pick the best parts of each".

The lineage is [Mixture-of-Agents](https://arxiv.org/abs/2406.04692),
[LLM-Blender](https://arxiv.org/abs/2306.02561) and
[self-consistency](https://arxiv.org/abs/2203.11171); the direct inspiration is
[OpenRouter's Fusion](https://openrouter.ai/blog/announcements/fusion-beats-frontier/).
OpenRouter is also the right mental model for the packaging: like OpenRouter,
this is an OpenAI-compatible endpoint you point unmodified clients at — but
where a router picks **one** model per request, this gateway **fuses N
generations into one answer**. (The two compose: you can run this gateway
*with OpenRouter as its upstream* to get genuinely distinct proposer models.)

Fusion is triggered by a **qualified endpoint** — either a model alias or a
dedicated port — so ordinary requests pass through untouched:

```bash
fusion-gateway --upstream http://localhost:8000 --port 8800

# passthrough: relayed verbatim (streaming included)
curl localhost:8800/v1/chat/completions -d '{"model": "Qwen3.6-35B", "messages": [...]}'

# fused: 3 proposers + judge synthesis, same client, same API
curl localhost:8800/v1/chat/completions -d '{"model": "Qwen3.6-35B-fusion", "messages": [...]}'

# adaptive: 2 proposers, judge only when they disagree (see below)
curl localhost:8800/v1/chat/completions -d '{"model": "Qwen3.6-35B-adaptive", "messages": [...]}'

# dedicated port: EVERY request on 8801 is fused, no alias needed
fusion-gateway --upstream http://localhost:8000 --port 8801 --force-mode fusion
```

`<model>-fusion<K>` (e.g. `-fusion5`) sets the panel size per request (2–16);
`GET /v1/models` advertises the aliases so client dropdowns discover them.
Fused responses carry a `fusion` block reporting what actually happened —
`n_requested` vs `n_used`, per-branch errors, routing decision, and per-phase
wall times — so a degraded panel is visible, never silent.

## Why: a box with idle compute (DGX Spark)

This was built for and measured on an NVIDIA DGX Spark (GB10). Single-stream
LLM decoding on this box is **memory-bandwidth limited**: every token requires
streaming the model weights through ~273 GB/s of LPDDR5X, and the compute
units spend most of that time waiting. Batched decode streams share those
weight reads, so running N proposer streams concurrently costs barely more
wall time than running one — the bandwidth bill is already paid.
**Fusion converts that nearly-free concurrency into eval points**: the same
served model plays every role (one resident model buys a whole panel in the
128 GB unified memory), the N proposers decode as one batch, and the measured
result is better scores, on-device, with no API spend.

Measured on the GB10 (Qwen3.6-35B-A3B NVFP4 self-fusion, n=100 questions,
same fixed question set/seed across all modes):

| Benchmark | Solo | Fusion | Delta |
|---|---|---|---|
| MMLU-Pro (0-shot CoT) | 79.0% | 85.0% (2+1) / 86.0% (3+1) | **+6 / +7 pts** |
| GPQA Diamond | 53.0% | 79.0% (2+1) | **+26 pts** |

The lift *grows with difficulty*: roughly 4x larger on PhD-science GPQA than on
MMLU-Pro. Part of it is format robustness (the judge reliably commits to a
parseable final answer where solo sometimes rambles past it), but the reasoning
lift dominates. Caveats, honestly: n=100 per benchmark, so the MMLU-Pro delta
is real but loosely pinned (paired 95% CI on the order of ±7 pts); self-fusion
needs proposer temperature > 0 — greedy proposers would be N identical copies.

**Dispatch matters.** The gateway sends the proposer panel as **one request
with `n=N`**, not N separate requests. The engine then prefills the shared
prompt once and forks N decode branches by construction. Measured against
N-separate-requests fusion on the same question set: equal accuracy, ~18%
faster end-to-end. Automatic prefix caching does *not* recover this for
separate requests — the N identical prompts arrive concurrently, so every one
misses the cache (0% hit rate measured on vLLM;
[vllm#51198](https://github.com/vllm-project/vllm/issues/51198)).

This requires an upstream that honors `n>1` (vLLM and SGLang do; several
hosted providers ignore it). The gateway checks the returned choice count and
**fails loudly** on such a backend rather than silently delivering solo
quality labeled as fusion — for those backends, use the library's
separate-dispatch `fuse()` instead.

## When to use it — and when not to

Fusion trades **first-token latency** for quality. The user-visible first token
cannot exist until *every* proposer has finished generating **and** the judge
has prefilled all of their answers. Time-to-first-token is therefore several
times a solo call, and no streaming trick can hide it — which is why the
gateway rejects `"stream": true` with an explanation instead of pretending.

Use fusion where nobody is watching the tokens arrive:

- **Batched / offline work** — eval sweeps, dataset labeling, report generation.
- **Agentic pipelines** — a planner or tool-calling step that wants the most
  reliable single answer and already runs for seconds anyway.
- **Hard questions** where a wrong answer costs more than a slow one.

Avoid it for interactive chat, where TTFT is the experience. Two further
implementation notes from the same measurement campaign: the judge is a second
long prefill, and on Mamba/hybrid-attention models that prefill cannot be
warmed by prefix caching at all (the vLLM issue above); and the panel's
answers plus the judge's own generation must fit the context window — size
`--max-tokens` and the server's max model length accordingly (3 long CoT
answers overflow an 8K window fast).

## Adaptive fusion: pay only for the hard prompts

Always-fuse spends 3–4x compute on *every* prompt, but most prompts are easy —
solo already gets them right. The `-adaptive` alias implements
difficulty-routed fusion:

1. Run **2 proposers** (still one n=2, prefill-once request).
2. If their committed answers **agree** → return that answer. No judge. Cost: 2 generations.
3. If they **disagree** (or no committed answer is extractable) → run the judge. Cost: 3.

Proposer agreement *is* the difficulty signal, and it is free — no probe call,
no logprobs. Measured on the GB10 (same MMLU-Pro n=100 set as above):

| Policy | Accuracy | Avg generations / question |
|---|---|---|
| Solo | 79.0% | 1.0 |
| Always-fuse 2+1 | 85.0% | 3.0 |
| Always-fuse 3+1 | 86.0% | 4.0 |
| **Adaptive** | **86.0%** | **2.19** |

81% of questions skipped the judge; the 19% that disagreed were exactly the
hard ones worth judging. Equal peak quality at 27–45% less compute — and since
agreeing prompts return after the proposer phase, adaptive also softens the
average latency cost for mixed workloads.

All numbers in this README are reproducible: the exact eval harnesses live in
[`evals/`](evals/) with per-claim commands (they need a served endpoint and
the HF `datasets` package; the library itself stays dependency-free).

Scope note: agreement needs an extractable committed answer (`"The answer is
(X)"`, `\boxed{...}`). For free-form prose the router cannot verify agreement
and honestly falls back to always judging — correctness is never traded for
the shortcut.

## Relation to prior art

[optillm](https://github.com/algorithmicsuperintelligence/optillm) is the
closest project: an OpenAI-compatible optimizing proxy whose `moa-<model>`
alias is the same qualified-endpoint idea, and its MoA uses the same n=3
prefill-once dispatch this gateway uses. Differences we care about, from
benchmarking stock optillm MoA against this pipeline on the same GB10 and
question set:

- **No adaptive routing** in optillm — every MoA request pays the full panel.
  The adaptive policy above is this project's main differentiator.
- **Judge design**: optillm's MoA runs a 3-stage flow (propose → critique →
  synthesize) whose critique stage caps generation at 512 tokens; on reasoning
  (CoT) models the critique truncates mid-think and degrades to a generic
  no-op, adding latency without signal. This gateway uses a 2-stage flow whose
  judge sees *committed answers only* (chain-of-thought is stripped — an
  unclosed `<think>` block means the proposal never committed and is dropped),
  which is also what keeps the judge prompt inside the context window.

## Install & run

```bash
uv run fusion-gateway --upstream http://localhost:8000 --port 8800
# or, without uv:
pip install . && fusion-gateway --upstream http://localhost:8000 --port 8800
```

A dev shell with everything (python, uv, just, ruff) is one `nix develop`
away. No runtime dependencies. The library is usable directly:

```python
from fusion_gateway import Role, fuse_single_dispatch, adaptive_fuse, self_fusion_roles

proposers, judge = self_fusion_roles("my-model", "http://localhost:8000", n_proposers=3)
result = fuse_single_dispatch("Why is the sky blue?", proposers[0], 3, judge)
print(result.final_text, result.proposer_wall_s, result.judge_wall_s)
```

Transports are injectable (`transport`, `transport_n` callables), which is how
the entire test suite runs with no GPU and no network:

```bash
just e2e                               # lint + compile + tests + smoke test
just test                              # or: python3 -m unittest discover -s tests
python3 -m fusion_gateway.core --self-test   # zero-dep smoke test
```

### Configuration

| Flag | Default | Meaning |
|---|---|---|
| `--upstream` | (required) | OpenAI-compatible backend base URL (no `/v1`) |
| `--host` / `--port` | `127.0.0.1` / `8800` | bind address; non-loopback binds warn: the gateway has **no client auth** and forwards on your upstream key |
| `--n-proposers` | `3` | panel size for `-fusion` aliases (2–16) |
| `--proposer-temp` | `0.7` | proposer sampling temperature (must be > 0) |
| `--max-tokens` | `4096` | per-generation cap when the client sends none |
| `--timeout` | `1200` s | upstream request timeout (reasoning generations are slow) |
| `--force-mode` | off | `fusion` or `adaptive`: fuse every request (dedicated port) |
| `--api-key` | `$OPENAI_API_KEY` | upstream key when the client sends none; a client `Authorization: Bearer` header takes precedence |

## Limitations

- Chat-completions only. Fused requests are text-only and non-streaming
  (passthrough streams fine).
- A client `temperature <= 0` on a fused request is overridden by
  `--proposer-temp` (greedy branches would be N identical copies); the
  effective value is reported in the response's `fusion.proposer_temp`.
- The judge frames its synthesis around the last user turn (full history still
  reaches the proposers verbatim).
- Self-fusion quality numbers above are one model on one box at n=100; treat
  them as strong evidence with wide error bars, not gospel. Distinct-model
  panels (via e.g. an OpenRouter upstream) use the same code path but were not
  benchmarked at scale here.

## Authorship

This project was written AI-assisted (Claude Code), with the design,
measurement campaign and review by a human. All benchmark numbers quoted above
were measured on real hardware, not generated.

## License

MIT
