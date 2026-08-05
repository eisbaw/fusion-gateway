"""Committed-answer extraction: the confidence signal for adaptive fusion.

Adaptive fusion routes on PROPOSER AGREEMENT: if two cheap proposals commit to
the same short answer, that agreement is a strong correctness signal and the
judge is skipped. Agreement is only decidable when a short committed answer can
be EXTRACTED from each proposal -- e.g. the "The answer is (X)" convention used
by MMLU-Pro/GPQA-style evals, or a \\boxed{...} value.

For free-form prose there is no reliable equality test, so extraction returns
None and the adaptive router honestly falls back to always running the judge
(never "guess they agree"). See adaptive.py.
"""

import re
from typing import Optional

# Multiple-choice letters A..J (MMLU-Pro is 10-way). Extraction mirrors
# lm-eval's mmlu_pro regexes so fused output scores apples-to-apples.
_ANSWER_RES = [
    re.compile(r"answer is \(?([A-J])\)?", re.IGNORECASE),
    re.compile(r"answer:\s*\(?([A-J])\)?", re.IGNORECASE),
    re.compile(r"\b([A-J])\)"),            # "... so (D) is correct" style
]

# \boxed{42} style committed values (math benchmarks).
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_answer(text: Optional[str]) -> Optional[str]:
    """Return the committed short answer, or None if none can be extracted.

    Prefer the LAST match (the model may restate options mid-CoT; the final
    "The answer is (X)" is the commitment). Checks the multiple-choice
    convention first, then \\boxed{...}.
    """
    if not text:
        return None
    for rx in _ANSWER_RES:
        matches = rx.findall(text)
        if matches:
            return matches[-1].upper()
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    return None


def proposals_agree(preds: list) -> bool:
    """True iff every prediction was extractable and they are all identical.

    A None anywhere means we could NOT verify agreement -> False (the judge
    runs). This errs on the side of spending compute, never on the side of
    skipping the judge on an unverified panel.
    """
    return len(preds) > 0 and preds[0] is not None and all(p == preds[0] for p in preds)
