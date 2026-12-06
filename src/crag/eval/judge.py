"""LLM-as-judge for answer correctness (ORP_SCOPE.md, Phase 3).

A different model from the generator (the no-self-judge rule): Llama on Groq. Given the question, the
gold answer(s) and a candidate answer, the judge returns a binary correct/incorrect verdict judged on
*meaning*, so paraphrases and extra words count as correct where EM/F1 would not. Verdicts are cached
by (model, prompt), the call is retried with backoff, and requests are paced. The judge callable is
injected so the orchestration is testable without the API. The judge is itself validated against human
labels later (Cohen's kappa).
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

JUDGE_PROMPT = (
    "You grade a Swahili question-answering system. Decide whether the CANDIDATE answer is correct, "
    "i.e. it states the same fact as any of the reference answers. Ignore wording, word order, extra "
    "words and formatting; judge meaning only. A refusal such as 'Sijui' is INCORRECT unless a "
    "reference answer is itself a refusal.\n\n"
    "Question: {question}\nReference answer(s): {golds}\nCandidate answer: {candidate}\n\n"
    "Reply with exactly one word: CORRECT or INCORRECT."
)


def build_judge_prompt(question: str, golds: list[str], candidate: str) -> str:
    return JUDGE_PROMPT.format(question=question, golds=" | ".join(golds), candidate=candidate)


def parse_verdict(text: str) -> int:
    """1 if the verdict is correct, else 0. 'INCORRECT' must not read as 'CORRECT'."""
    t = text.strip().upper()
    if t.startswith("INCORRECT"):
        return 0
    if t.startswith("CORRECT"):
        return 1
    return 1 if ("CORRECT" in t and "INCORRECT" not in t) else 0


def _cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


def groq_judge(model_name: str, prompt: str, client=None, max_retries: int = 6) -> str:
    """One judge verdict via Groq, retried with backoff. Lazy-imports the SDK."""
    import os

    import groq

    if client is None:
        client = groq.Groq(api_key=os.environ["GROQ_API_KEY"])
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            return resp.choices[0].message.content or ""
        except groq.APIError as err:  # transient (429 / 5xx): back off and retry
            last_err = err
            time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f"judge failed after {max_retries} retries: {last_err}")


def judge_answers(
    items: list[dict],
    answer_of: Callable[[dict], str],
    gold_of: Callable[[dict], list[str]],
    model_name: str,
    cache_path: str | Path,
    judge: Callable[..., str] = groq_judge,
    client=None,
    min_interval: float = 0.0,
) -> dict[int, int]:
    """{example_id: 1|0} per item, caching the raw verdict by (model, prompt). Resumable; injectable."""
    cache_path = Path(cache_path)
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    verdicts: dict[int, int] = {}
    for item in items:
        prompt = build_judge_prompt(item["gold_question"], gold_of(item), answer_of(item))
        key = _cache_key(model_name, prompt)
        if key not in cache:
            cache[key] = judge(model_name, prompt, client)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            if min_interval:
                time.sleep(min_interval)
        verdicts[item["example_id"]] = parse_verdict(cache[key])
    return verdicts


def main() -> None:
    import argparse
    import json as _json
    import random

    from dotenv import load_dotenv

    from crag.generate.generate import generate_answers, read_config
    from crag.generate.qa_metrics import exact_match, token_f1

    parser = argparse.ArgumentParser(description="Judge the generation-ceiling answers vs EM/F1.")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None, help="override config judge_model")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds/request (Groq pacing)")
    args = parser.parse_args()

    cfg = read_config()
    gen_model = cfg["generation_model"]
    judge_model = args.model or cfg["judge_model"]

    snap = Path("data/processed/sdqa_sw_test.jsonl")
    items = [_json.loads(x) for x in snap.read_text(encoding="utf-8").splitlines() if x.strip()]
    extractive = [it for it in items if it.get("gold_answers")]
    random.Random(args.seed).shuffle(extractive)
    sample = extractive[: args.n]

    load_dotenv(".env")
    answers = generate_answers(
        sample,
        lambda it: it["gold_passage"],
        gen_model,
        cache_path="data/processed/gen_ceiling_cache.json",
        min_interval=0,
    )
    verdicts = judge_answers(
        sample,
        lambda it: answers[it["example_id"]],
        lambda it: it["gold_answers"],
        judge_model,
        cache_path="data/processed/judge_ceiling_cache.json",
        min_interval=args.interval,
    )

    n = len(sample)
    judge_acc = sum(verdicts.values()) / n
    em = sum(exact_match(answers[it["example_id"]], it["gold_answers"]) for it in sample) / n
    f1 = sum(token_f1(answers[it["example_id"]], it["gold_answers"]) for it in sample) / n
    result = {
        "generation_model": gen_model,
        "judge_model": judge_model,
        "n": n,
        "judge_accuracy": round(judge_acc, 4),
        "exact_match": round(em, 4),
        "token_f1": round(f1, 4),
    }
    out = Path("data/processed/generation_ceiling_judged.json")
    out.write_text(_json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(_json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
