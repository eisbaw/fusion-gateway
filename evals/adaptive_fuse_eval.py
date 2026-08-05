#!/usr/bin/env python3
"""Difficulty-routed adaptive fusion eval.

Run 2 proposers per question. If they AGREE on the extracted answer, accept it
and SKIP the judge (agreement is the confidence signal -> "easy"). If they
DISAGREE, run the judge on the two proposals (-> "hard"). Easy questions cost
2 generations, hard cost 3 -- most of fusion's quality lift at a fraction of
the average compute.

Measured result on a DGX Spark GB10 (MMLU-Pro n=100, seed=42, same questions
as fuse_eval.py): 86.0% accuracy, 2.19 avg generations, 19% of questions
routed to the judge -- matching always-fuse 3+1 (86.0%) at ~half the compute.

Reproduction fidelity note: this harness uses SEPARATE-dispatch proposers with
distinct seeds (2 independent requests), exactly as the measurement above was
taken. The library's adaptive_fuse()/gateway '-adaptive' alias uses the n=2
single-dispatch instead (equal quality per the dispatch benchmark, faster).

Run (from the repo root, against a served OpenAI-compatible endpoint):
  uv run --with datasets evals/adaptive_fuse_eval.py \
      --base-url http://localhost:8000 --model <served-model-id> \
      --out adaptive_fusion.json
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from fuse_eval import (accuracy, build_prompt, coherence_precheck,
                       extract_answer, load_questions)

from fusion_gateway import core


def one(q, model, base_url, temp, max_tokens):
    prompt = build_prompt(q["question"], q["options"])
    proposers, judge = core.self_fusion_roles(
        model, base_url, 2, proposer_temp=temp, max_tokens=max_tokens,
        timeout_s=1200)
    props = core.run_proposers(prompt, proposers, core.http_transport)
    preds = [extract_answer(p.text) if p.ok else None for p in props]
    agree = preds[0] is not None and preds[0] == preds[1]
    if agree:
        pred, routed, gens = preds[0], "agree", 2
    else:
        jmsgs = core.build_judge_messages(prompt, props, core.JUDGE_SYSTEM)
        jr = core.http_transport(judge, jmsgs)
        pred = extract_answer(jr.text) if jr.ok else None
        routed, gens = "judge", 3
    return {"question_id": q["question_id"], "category": q["category"],
            "gold": q["gold"], "pred": pred, "correct": pred == q["gold"],
            "routed": routed, "gens": gens, "proposer_preds": preds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--proposer-temp", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    coherence_precheck(a.model, a.base_url)
    qs = load_questions(a.n_questions, a.seed, None)
    print(f"== adaptive fusion: model={a.model} n={len(qs)} seed={a.seed} ==",
          flush=True)
    recs = [None] * len(qs)
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(one, q, a.model, a.base_url, a.proposer_temp,
                          a.max_tokens): i for i, q in enumerate(qs)}
        done = 0
        for f in as_completed(futs):
            recs[futs[f]] = f.result()
            done += 1
            if done % 10 == 0:
                acc = sum(1 for r in recs if r and r["correct"]) / done
                print(f"  {done}/{len(qs)} acc={acc:.3f}", flush=True)
    acc = accuracy(recs)
    n_judge = sum(1 for r in recs if r["routed"] == "judge")
    avg_gens = sum(r["gens"] for r in recs) / len(recs)
    summary = {"acc": acc["acc"], "n": acc["n"], "correct": acc["correct"],
               "parsed": acc["parsed"], "n_judge": n_judge,
               "frac_judge": round(n_judge / len(recs), 3),
               "avg_gens": round(avg_gens, 2)}
    print(f"ADAPTIVE: acc={acc['acc']:.4f} ({acc['correct']}/{acc['n']}) "
          f"frac_judge={summary['frac_judge']} avg_gens={summary['avg_gens']} "
          f"(vs always-fusion 3.0 gens)")
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "records": recs}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
