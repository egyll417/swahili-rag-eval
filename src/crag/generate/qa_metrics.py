"""Answer-level QA metrics for generation (ORP_SCOPE.md, Phase 3).

Exact match and token-level F1 against the gold short answer(s), SQuAD-style. Normalisation is
shared with the ASR metrics (NFKC, lowercase, punctuation -> space, collapse whitespace) so
correctness is judged consistently. A question may have several gold answers; take the best score.
These are cheap automatic proxies; the LLM judge (validated against humans) is the real measure,
but EM/F1 give a dep-free ceiling with no judge.
"""

from collections import Counter

from crag.asr.metrics import normalize


def exact_match(prediction: str, golds: list[str]) -> float:
    pred = normalize(prediction)
    return 1.0 if any(pred == normalize(g) for g in golds) else 0.0


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0
    overlap = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(overlap.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, golds: list[str]) -> float:
    pred_tokens = normalize(prediction).split()
    return max((_f1(pred_tokens, normalize(g).split()) for g in golds), default=0.0)
