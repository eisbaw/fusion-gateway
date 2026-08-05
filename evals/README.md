# Reproducing the README numbers

These are the exact harnesses the measured claims come from, run on a DGX
Spark (GB10) against a locally served model (Qwen3.6-35B-A3B, NVFP4, vLLM),
`--n-questions 100 --seed 42` throughout so every mode sees the SAME questions.

They need a served OpenAI-compatible endpoint and the HF `datasets` package
(an eval-only dependency -- the library itself has none). GPQA Diamond is
HF-gated; accept the terms on huggingface.co first.

| Harness | Claim it backs | Command |
|---|---|---|
| `fuse_eval.py` | solo 79.0% vs fusion 85.0/86.0% MMLU-Pro; GPQA 53.0% vs 79.0% (`--dataset gpqa --modes solo,fusion2`) | `uv run --with datasets evals/fuse_eval.py --model <id> --out out.json` |
| `nN_fuse_eval.py` | n=N single-request dispatch = equal accuracy, ~18% faster than separate requests | `uv run --with datasets evals/nN_fuse_eval.py --model <id> --n-proposers 2 --out out.json` |
| `adaptive_fuse_eval.py` | adaptive 86.0% at 2.19 avg generations, 19% judged | `uv run --with datasets evals/adaptive_fuse_eval.py --model <id> --out out.json` |

Caveats, honestly: n=100 per benchmark means wide error bars (paired 95% CI on
the order of ±7 pts for the MMLU-Pro delta); sampling temperature 0.7 on
proposers means reruns wiggle within that. `adaptive_fuse_eval.py` uses
separate-dispatch proposers with distinct seeds -- exactly how the measurement
was taken -- while the library's `adaptive_fuse()` uses the faster n=2 single
dispatch (shown quality-equivalent by the dispatch benchmark).

Sizing note: the judge prompt embeds all N proposals; with long CoT answers a
3-proposer panel needs a served context window well above 8K (we used 24K for
MMLU-Pro 3+1; GPQA fusion3 overflowed 16K -- run GPQA with `fusion2`).
