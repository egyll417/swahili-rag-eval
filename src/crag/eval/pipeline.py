"""End-to-end evaluation per condition (ORP_SCOPE.md, Phase 3).

For each of the 5 conditions: take each question's top-5 RETRIEVED passages (retrieval_topk.json),
generate an answer from them (Gemini), judge it (GPT-OSS on Groq), and bucket each question:
  gold passage not in top-5        -> retrieval failure
  gold in top-5 but answer wrong   -> generation failure
  otherwise                        -> correct
The text condition is the counterfactual: a speech failure where text was correct on the same
question is ASR-induced, otherwise inherent.

Generation + judge run only where the gold passage was retrieved (the only cases where
'generation failure vs correct' is defined); the rest are retrieval failures by construction. All
calls are cached, so the run resumes across invocations. Restricted to the extractive subset
(questions with a minimal gold answer); yes/no questions are deferred.
"""

import json
from pathlib import Path

from crag.eval.judge import judge_answers
from crag.generate.generate import generate_answers, read_config

SNAPSHOT = Path("data/processed/sdqa_sw_test.jsonl")
TOPK = Path("data/processed/retrieval_topk.json")
POOL = Path("data/processed/passage_pool.jsonl")
GEN_DIR = Path("data/processed/gen_e2e")
JUDGE_DIR = Path("data/processed/judge_e2e")
RESULT = Path("data/processed/e2e_results.json")
TOP_K = 5
CONDITIONS = ["text", "google-kenya", "google-tanzania", "whisper-kenya", "whisper-tanzania"]


def load_pool(path: str | Path = POOL) -> dict[str, str]:
    pool: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            pool[r["passage_id"]] = r["text"]
    return pool


def load_items(path: str | Path = SNAPSHOT) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def gold_id(item: dict) -> str:
    return f'{item["document_title"]}#{item["gold_passage_index"]}'


def context_from_ids(ids: list[str], pool: dict[str, str], k: int = TOP_K) -> str:
    passages = [pool[i] for i in ids[:k] if i in pool]
    return "\n\n".join(f"[{n}] {p}" for n, p in enumerate(passages, 1))


def attribute(items: list[dict], topk: dict, verdicts_by_cond: dict, k: int = TOP_K) -> dict:
    """Per condition: bucket each question, and split speech failures by the text counterfactual."""
    def retrieved(cond: str, it: dict) -> bool:
        return gold_id(it) in topk["conditions"][cond].get(str(it["example_id"]), [])[:k]

    def bucket(cond: str, it: dict) -> str:
        if not retrieved(cond, it):
            return "retrieval"
        return "correct" if verdicts_by_cond[cond].get(it["example_id"]) == 1 else "generation"

    text_correct = {it["example_id"]: bucket("text", it) == "correct" for it in items}
    out = {}
    for cond in CONDITIONS:
        counts = {"correct": 0, "retrieval": 0, "generation": 0}
        induced = 0
        for it in items:
            b = bucket(cond, it)
            counts[b] += 1
            if cond != "text" and b != "correct" and text_correct[it["example_id"]]:
                induced += 1
        n = len(items)
        out[cond] = {
            "n": n,
            "accuracy": round(counts["correct"] / n, 4),
            "retrieval_failure": round(counts["retrieval"] / n, 4),
            "generation_failure": round(counts["generation"] / n, 4),
        }
        if cond != "text":
            lost = counts["retrieval"] + counts["generation"]
            out[cond]["asr_induced_failures"] = induced
            out[cond]["inherent_failures"] = lost - induced
    return out


def run(n: int | None = None, seed: int = 0, gen_interval: float = 0.0,
        judge_interval: float = 0.0, gen_workers: int = 10, judge_workers: int = 6) -> dict:
    import random

    cfg = read_config()
    gen_model, judge_model = cfg["generation_model"], cfg["judge_model"]
    items = [it for it in load_items() if it.get("gold_answers")]
    random.Random(seed).shuffle(items)
    if n:
        items = items[:n]
    pool = load_pool()
    topk = json.loads(TOPK.read_text(encoding="utf-8"))

    verdicts_by_cond = {}
    for cond in CONDITIONS:
        cmap = topk["conditions"][cond]
        retr = [it for it in items if gold_id(it) in cmap.get(str(it["example_id"]), [])[:TOP_K]]
        answers = generate_answers(
            retr,
            lambda it, cm=cmap: context_from_ids(cm[str(it["example_id"])], pool),
            gen_model,
            GEN_DIR / f"{cond}.json",
            min_interval=gen_interval,
            workers=gen_workers,
        )
        verdicts = judge_answers(
            retr,
            lambda it, a=answers: a[it["example_id"]],
            lambda it: it["gold_answers"],
            judge_model,
            JUDGE_DIR / f"{cond}.json",
            min_interval=judge_interval,
            workers=judge_workers,
        )
        verdicts_by_cond[cond] = verdicts
        print(f"{cond}: {len(retr)} retrieved-gold, {sum(verdicts.values())} judged correct")

    results = attribute(items, topk, verdicts_by_cond)
    RESULT.write_text(
        json.dumps({"n": len(items), "seed": seed, "conditions": results}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def main() -> None:
    import argparse

    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="End-to-end eval per condition.")
    parser.add_argument("--n", type=int, default=150, help="questions (0/None = all extractive)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gen-workers", type=int, default=10)
    parser.add_argument("--judge-workers", type=int, default=6)
    args = parser.parse_args()
    load_dotenv(".env")
    run(n=args.n or None, seed=args.seed, gen_workers=args.gen_workers, judge_workers=args.judge_workers)


if __name__ == "__main__":
    main()
