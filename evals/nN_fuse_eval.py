#!/usr/bin/env python3
"""n=N single-request fusion eval -- the dispatch benchmark.

Separate concurrent proposer requests get a 0% automatic-prefix-cache hit rate
(the N identical prompts arrive before any is cached; vllm#51198 discussion).
The only way to get "prefill once" for fusion is ONE request with `n=N`: the
engine prefills the shared prompt once and forks N decode branches by
construction. The catch: all N branches share ONE sampling config, so
divergence comes from sampling stochasticity, not per-proposer temperatures.

This measures n=N fusion (accuracy + latency) so it can be compared to the
separate-requests fusion numbers from fuse_eval.py on the same questions/seed.
Measured result on a DGX Spark GB10 (n=100, seed=42): equal accuracy, ~18%
faster end-to-end -- which is why the gateway uses this dispatch.

Run (from the repo root, against a served OpenAI-compatible endpoint):
  uv run --with datasets evals/nN_fuse_eval.py --base-url http://localhost:8000 \
      --model <served-model-id> --n-proposers 2 --out fusion_nN.json
"""

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from fuse_eval import (accuracy, build_prompt, coherence_precheck,
                       extract_answer, load_questions)

from fusion_gateway import core


def one(q, model, base_url, n, temp, max_tokens):
    prompt = build_prompt(q["question"], q["options"])
    # No seed on the proposer: the n=N branches diverge by sampling
    # stochasticity alone (a fixed request seed is engine-dependent here).
    proposer = core.Role(name="proposer", model=model, base_url=base_url,
                         temperature=temp, max_tokens=max_tokens,
                         timeout_s=1200)
    judge = core.Role(name="judge", model=model, base_url=base_url,
                      temperature=0.0, max_tokens=max_tokens, timeout_s=1200)
    res = core.fuse_single_dispatch(prompt, proposer, n, judge)
    pred = extract_answer(res.final_text) if not res.error else None
    return {"question_id": q["question_id"], "gold": q["gold"], "pred": pred,
            "correct": pred == q["gold"],
            "proposer_preds": [extract_answer(p.text) for p in res.proposals],
            "proposer_wall_s": round(res.proposer_wall_s, 2),
            "judge_wall_s": round(res.judge_wall_s, 2),
            "total_wall_s": round(res.total_wall_s, 2),
            "error": res.error}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-proposers", type=int, default=2)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--proposer-temp", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    coherence_precheck(a.model, a.base_url)
    qs = load_questions(a.n_questions, a.seed, None)
    print(f"== n=N fusion: model={a.model} N={a.n_proposers} n={len(qs)} ==",
          flush=True)
    recs = [None] * len(qs)
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(one, q, a.model, a.base_url, a.n_proposers,
                          a.proposer_temp, a.max_tokens): i
                for i, q in enumerate(qs)}
        done = 0
        for f in as_completed(futs):
            try:
                recs[futs[f]] = f.result()
            except Exception as e:  # noqa: BLE001 -- record, keep evaluating
                recs[futs[f]] = {"question_id": qs[futs[f]]["question_id"],
                                 "gold": qs[futs[f]]["gold"], "pred": None,
                                 "correct": False,
                                 "error": f"{type(e).__name__}: {e}"}
            done += 1
            if done % 10 == 0:
                acc = sum(1 for r in recs if r and r["correct"]) / done
                print(f"  {done}/{len(qs)} acc={acc:.3f}", flush=True)
    acc = accuracy(recs)
    prop = statistics.mean(r["proposer_wall_s"] for r in recs
                           if r.get("proposer_wall_s"))
    judge = statistics.mean(r["judge_wall_s"] for r in recs
                            if r.get("judge_wall_s"))
    tot = statistics.mean(r["total_wall_s"] for r in recs
                          if r.get("total_wall_s"))
    summary = {"acc": acc["acc"], "n": acc["n"], "correct": acc["correct"],
               "parsed": acc["parsed"], "errors": acc["errors"],
               "proposer_wall_s": round(prop, 1),
               "judge_wall_s": round(judge, 1), "total_wall_s": round(tot, 1)}
    print(f"n=N FUSION: acc={acc['acc']:.4f} ({acc['correct']}/{acc['n']}) "
          f"parsed={acc['parsed']} errors={acc['errors']} | "
          f"proposer={prop:.1f}s judge={judge:.1f}s total={tot:.1f}s")
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "records": recs}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
