"""Answer generation over a passage (ORP_SCOPE.md, Phase 3).

A question and its passage go to a Gemini model, which answers in Swahili from the passage only.
Answers are cached to disk keyed by (model, prompt), so an interrupted run resumes and nothing is
re-called (API-budget rule). Calls are retried with exponential backoff, paced (sequential) or run
concurrently (workers>1). The generator callable is injected so the orchestration is testable without
the API.

First use is the generation *ceiling*: answer each question from its GOLD passage (oracle retrieval),
which upper-bounds generation before retrieval errors enter.
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

PROMPT_TEMPLATE = (
    "Jibu swali lifuatalo kwa Kiswahili ukitumia maelezo yaliyomo katika aya pekee. "
    "Toa jibu fupi (neno moja au maneno machache) bila maelezo ya ziada. "
    "Kama jibu halimo katika aya, andika: Sijui.\n\n"
    "Aya:\n{passage}\n\nSwali: {question}\nJibu:"
)

DEFAULT_INTERVAL = 4.5


def build_prompt(question: str, passage: str) -> str:
    return PROMPT_TEMPLATE.format(passage=passage, question=question)


def read_config(path: str | Path = "configs/config.yaml") -> dict:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        cfg: dict = {}
        for line in text.splitlines():
            line = line.split("#", 1)[0]
            if ":" in line:
                key, val = line.split(":", 1)
                cfg[key.strip()] = val.strip()
        return cfg


def _cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


def gemini_generate(model_name: str, prompt: str, client=None, max_retries: int = 6) -> str:
    """One generation via google-genai, retried with exponential backoff. Lazy-imports the SDK."""
    from google import genai
    from google.genai import errors

    if client is None:
        client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            return (getattr(resp, "text", "") or "").strip()
        except errors.APIError as err:  # transient (429 / 5xx): back off and retry
            last_err = err
            time.sleep(min(30, 5 * (attempt + 1)))
    raise RuntimeError(f"generation failed after {max_retries} retries: {last_err}")


def _fill_cache(cache, cache_path, todo, call, min_interval, workers):
    """Populate cache[key]=call(prompt) for each (key, prompt) in todo. Resumable; optional threads."""
    if workers > 1 and todo:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(call, prompt): key for key, prompt in todo}
            for done, fut in enumerate(as_completed(futs), 1):
                cache[futs[fut]] = fut.result()
                if done % 25 == 0:
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    else:
        for key, prompt in todo:
            cache[key] = call(prompt)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            if min_interval:
                time.sleep(min_interval)


def generate_answers(
    items: list[dict],
    passage_of: Callable[[dict], str],
    model_name: str,
    cache_path: str | Path,
    generator: Callable[..., str] = gemini_generate,
    client=None,
    min_interval: float = DEFAULT_INTERVAL,
    workers: int = 1,
) -> dict[int, str]:
    """{example_id: answer} per item, caching by (model, prompt). Resumable; paced/concurrent."""
    cache_path = Path(cache_path)
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    plans = []
    for item in items:
        prompt = build_prompt(item["gold_question"], passage_of(item))
        plans.append((item["example_id"], _cache_key(model_name, prompt), prompt))
    todo = [(key, prompt) for _eid, key, prompt in plans if key not in cache]
    _fill_cache(cache, cache_path, todo, lambda p: generator(model_name, p, client), min_interval, workers)
    return {eid: cache[key] for eid, key, _prompt in plans}


def main() -> None:
    import argparse
    import random

    from dotenv import load_dotenv

    from crag.generate.qa_metrics import exact_match, token_f1

    parser = argparse.ArgumentParser(description="Generation ceiling over gold passages.")
    parser.add_argument("--n", type=int, default=20, help="sample size (0 = all extractive)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None, help="override config generation_model")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help="seconds/request")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    model_name = args.model or read_config()["generation_model"]
    snapshot = Path("data/processed/sdqa_sw_test.jsonl")
    items = [json.loads(x) for x in snapshot.read_text(encoding="utf-8").splitlines() if x.strip()]
    extractive = [it for it in items if it.get("gold_answers")]
    random.Random(args.seed).shuffle(extractive)
    sample = extractive if args.n == 0 else extractive[: args.n]

    load_dotenv(".env")
    answers = generate_answers(
        sample,
        lambda it: it["gold_passage"],
        model_name,
        cache_path="data/processed/gen_ceiling_cache.json",
        min_interval=args.interval,
        workers=args.workers,
    )

    n = len(sample)
    em = sum(exact_match(answers[it["example_id"]], it["gold_answers"]) for it in sample) / n
    f1 = sum(token_f1(answers[it["example_id"]], it["gold_answers"]) for it in sample) / n
    result = {
        "model": model_name,
        "condition": "gold_passage",
        "n": n,
        "seed": args.seed,
        "exact_match": round(em, 4),
        "token_f1": round(f1, 4),
    }
    out = Path("data/processed/generation_ceiling.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
