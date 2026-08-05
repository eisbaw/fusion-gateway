#!/usr/bin/env python3
"""Fusion-vs-solo accuracy eval on MMLU-Pro / GPQA Diamond.

Measures the ONE thing that justifies fusion's extra cost: does N-proposer +
judge synthesis answer MORE questions correctly than a single (solo) call, on
the SAME questions? Reports solo acc vs fusion-2+1 acc vs fusion-3+1 acc, plus
wall times, so the latency-for-quality tradeoff is quantified in numbers.
This is the harness behind the numbers quoted in the README.

Why a bespoke harness (not lm-eval): fusion is a MULTI-call pipeline
(N proposers + judge), not one endpoint call, so lm-eval's single-request
model cannot express it. This harness loads the dataset directly, and for
each question computes BOTH the solo answer and the fusion answer, extracting
the letter with the SAME "The answer is (X)" convention lm-eval's mmlu_pro
uses -- apples-to-apples.

Notes:
  - SAME questions across all modes (one fixed sample, one seed) so the delta
    is signal, not sampling noise.
  - FAIL FAST: a coherence precheck (one short generation) aborts before
    spending an hour if the endpoint emits garbage. Per-question errors are
    recorded, not hidden; a question whose answer can't be extracted is scored
    WRONG (honest -- an unparseable answer is a failure to answer).
  - Needs the HF `datasets` package (eval-only dep; the library itself has no
    dependencies). GPQA is HF-gated: accept the terms on huggingface.co first.

Run (from the repo root, against a served OpenAI-compatible endpoint):
  uv run --with datasets evals/fuse_eval.py --base-url http://localhost:8000 \
      --model <served-model-id> --n-questions 100 --out fusion_eval.json
"""

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from fusion_gateway import core

# MMLU-Pro is 10-way (A..J). Extraction mirrors lm-eval's mmlu_pro regexes.
_ANSWER_RES = [
    re.compile(r"answer is \(?([A-J])\)?", re.IGNORECASE),
    re.compile(r"answer:\s*\(?([A-J])\)?", re.IGNORECASE),
    re.compile(r"\b([A-J])\)"),            # "... so (D) is correct" style
]
_LETTERS = "ABCDEFGHIJ"


def extract_answer(text):
    """Return the predicted letter, or None if unparseable (scored wrong).

    Prefer the LAST match (the model may restate options mid-CoT; the final
    "The answer is (X)" is the commitment)."""
    if not text:
        return None
    for rx in _ANSWER_RES:
        matches = rx.findall(text)
        if matches:
            return matches[-1].upper()
    return None


def build_prompt(question, options):
    """0-shot CoT multiple-choice prompt, ending-convention pinned.

    Matches the answer-format instruction lm-eval's mmlu_pro uses so extraction
    is identical across solo and fusion.
    """
    opts = "\n".join(f"{_LETTERS[i]}. {opt}" for i, opt in enumerate(options))
    return (
        "The following is a multiple choice question. Think step by step, then "
        "give your final answer in the exact format \"The answer is (X)\" where X "
        "is the letter of the correct option.\n\n"
        f"Question: {question}\n\nOptions:\n{opts}\n\n"
        "Let's think step by step."
    )


def load_questions(n, seed, subset=None):
    """Load n MMLU-Pro test questions, fixed-seed sampled (reproducible)."""
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    recs = []
    for r in ds:
        opts = r.get("options") or []
        gold = r.get("answer")
        if not opts or gold not in _LETTERS:
            continue
        if subset and r.get("category") != subset:
            continue
        recs.append({
            "question_id": r.get("question_id"),
            "category": r.get("category"),
            "question": r["question"],
            "options": list(opts),
            "gold": gold,
        })
    rng = random.Random(seed)
    rng.shuffle(recs)
    return recs[:n]


def load_questions_gpqa(n, seed, subset=None):
    """Load GPQA Diamond (198 q, 4-choice) in the same record format. The 4
    options (1 correct + 3 incorrect) are deterministically shuffled per
    question so the gold letter is not always A."""
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    recs = []
    for i, r in enumerate(ds):
        correct = r.get("Correct Answer")
        q = r.get("Question")
        incs = [r.get(f"Incorrect Answer {j}") for j in (1, 2, 3)]
        if not correct or not q or any(x is None for x in incs):
            continue
        opts = [correct] + incs
        order = list(range(4))
        random.Random(seed * 100003 + i).shuffle(order)
        shuffled = [opts[k] for k in order]
        recs.append({"question_id": f"gpqa-{i}", "category": "gpqa",
                     "question": q, "options": shuffled,
                     "gold": _LETTERS[order.index(0)]})
    rng = random.Random(seed)
    rng.shuffle(recs)
    return recs[:n]


def coherence_precheck(model, base_url):
    """One short generation; abort the whole eval if the endpoint is down or
    emitting garbage. Cheap insurance against a fabricated accuracy number
    over a degraded endpoint."""
    role = core.Role(name="precheck", model=model, base_url=base_url,
                     temperature=0.0, max_tokens=32, timeout_s=120)
    res = core.solo("Reply with the single word: OK.", role, core.http_transport)
    if not res.ok:
        raise SystemExit(f"FATAL: coherence precheck failed: {res.error}. "
                         f"Endpoint down or emitting garbage -- refusing to eval.")
    print(f"  coherence precheck OK ({res.text.strip()[:40]!r})")


# --------------------------------------------------------------------------- #
# Per-mode runners
# --------------------------------------------------------------------------- #

def eval_solo(questions, model, base_url, max_tokens, concurrency):
    role = core.Role(name="solo", model=model, base_url=base_url,
                     temperature=0.0, max_tokens=max_tokens, timeout_s=1200)

    def one(q):
        r = core.solo(build_prompt(q["question"], q["options"]), role,
                      core.http_transport)
        pred = extract_answer(r.text)
        return {"question_id": q["question_id"], "category": q["category"],
                "gold": q["gold"], "pred": pred, "correct": pred == q["gold"],
                "tokens": r.completion_tokens, "finish": r.finish_reason,
                "error": r.error, "latency_s": round(r.latency_s, 2)}

    return _run_pool(one, questions, concurrency)


def eval_fusion(questions, model, base_url, n_proposers, proposer_temp,
                max_tokens, concurrency):
    """Separate-dispatch fusion (N independent proposer requests, distinct
    seeds). This is the dispatch the README's +6/+7 MMLU-Pro and +26 GPQA
    numbers were measured with; see nN_fuse_eval.py for the n=N variant."""
    def one(q):
        proposers, judge = core.self_fusion_roles(
            model, base_url, n_proposers, proposer_temp=proposer_temp,
            max_tokens=max_tokens, timeout_s=1200)
        res = core.fuse(build_prompt(q["question"], q["options"]),
                        proposers, judge, core.http_transport)
        pred = extract_answer(res.final_text)
        prop_preds = [extract_answer(p.text) if p.ok else None
                      for p in res.proposals]
        return {"question_id": q["question_id"], "category": q["category"],
                "gold": q["gold"], "pred": pred, "correct": pred == q["gold"],
                "proposer_preds": prop_preds,
                "judge_tokens": res.judge.completion_tokens if res.judge else None,
                "proposer_wall_s": round(res.proposer_wall_s, 2),
                "judge_wall_s": round(res.judge_wall_s, 2),
                "total_wall_s": round(res.total_wall_s, 2),
                "error": res.error}

    return _run_pool(one, questions, concurrency)


def _run_pool(fn, questions, concurrency):
    out = [None] * len(questions)
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(fn, q): i for i, q in enumerate(questions)}
        for fut in as_completed(futs):
            i = futs[fut]
            out[i] = fut.result()
            done += 1
            if done % 10 == 0 or done == len(questions):
                acc = sum(1 for r in out if r and r["correct"]) / done
                print(f"    {done}/{len(questions)} done, running acc={acc:.3f}",
                      flush=True)
    return out


def accuracy(records):
    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    parsed = sum(1 for r in records if r["pred"] is not None)
    errors = sum(1 for r in records if r.get("error"))
    return {"n": n, "correct": correct, "acc": correct / n if n else 0.0,
            "parsed": parsed, "unparsed": n - parsed, "errors": errors}


def main():
    ap = argparse.ArgumentParser(description="Fusion-vs-solo eval")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", default=None, help="restrict to one MMLU-Pro category")
    ap.add_argument("--dataset", default="mmlu_pro", choices=["mmlu_pro", "gpqa"],
                    help="mmlu_pro (default) or gpqa (GPQA Diamond, 4-choice)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--proposer-temp", type=float, default=0.7)
    ap.add_argument("--modes", default="solo,fusion2,fusion3",
                    help="comma list of: solo,fusion<N>")
    ap.add_argument("--solo-concurrency", type=int, default=12)
    ap.add_argument("--fusion-concurrency", type=int, default=5,
                    help="outer questions in flight for fusion; total in-flight = "
                         "this * n_proposers (keep <=16 for long generations)")
    ap.add_argument("--skip-coherence", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    print(f"== fusion-vs-solo eval: model={args.model} n={args.n_questions} "
          f"modes={modes} ==")

    if not args.skip_coherence:
        coherence_precheck(args.model, args.base_url)

    loader = load_questions_gpqa if args.dataset == "gpqa" else load_questions
    questions = loader(args.n_questions, args.seed, args.subset)
    if len(questions) < args.n_questions:
        print(f"  WARNING: only {len(questions)} questions available "
              f"(asked {args.n_questions})")
    print(f"  loaded {len(questions)} questions (seed={args.seed})")

    results = {}
    walls = {}
    for mode in modes:
        print(f"-- mode={mode} --", flush=True)
        t0 = time.monotonic()
        if mode == "solo":
            recs = eval_solo(questions, args.model, args.base_url,
                             args.max_tokens, args.solo_concurrency)
        elif mode.startswith("fusion"):
            try:
                n_prop = int(mode[len("fusion"):])
            except ValueError:
                raise SystemExit(
                    f"bad fusion mode (want fusion<N>): {mode}") from None
            if n_prop < 2:
                raise SystemExit(f"fusion needs >=2 proposers: {mode}")
            recs = eval_fusion(questions, args.model, args.base_url, n_prop,
                               args.proposer_temp, args.max_tokens,
                               args.fusion_concurrency)
        else:
            raise SystemExit(f"unknown mode: {mode}")
        walls[mode] = round(time.monotonic() - t0, 1)
        results[mode] = recs
        a = accuracy(recs)
        print(f"  {mode}: acc={a['acc']:.4f} ({a['correct']}/{a['n']}) "
              f"parsed={a['parsed']} errors={a['errors']} wall={walls[mode]}s")

    summary = {mode: accuracy(recs) for mode, recs in results.items()}
    for mode in summary:
        summary[mode]["wall_s"] = walls[mode]

    payload = {
        "meta": {
            "task": f"{args.dataset}_0shot_cot",
            "model": args.model,
            "base_url": args.base_url,
            "n_questions": len(questions),
            "seed": args.seed,
            "subset": args.subset,
            "max_tokens": args.max_tokens,
            "proposer_temp": args.proposer_temp,
            "modes": modes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "summary": summary,
        "records": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\n========================================================")
    print("FUSION-VS-SOLO SUMMARY (0-shot CoT, same questions):")
    base = summary.get("solo", {}).get("acc")
    for mode in modes:
        s = summary[mode]
        delta = ""
        if base is not None and mode != "solo":
            d = (s["acc"] - base) * 100
            delta = f"  delta_vs_solo={d:+.2f} pts"
        print(f"  {mode:8s} acc={s['acc']:.4f} ({s['correct']}/{s['n']}) "
              f"wall={s['wall_s']}s{delta}")
    print(f"results json: {args.out}")
    print("========================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
