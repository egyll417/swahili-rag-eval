"""Nested pool assembly for the retrieval scaling study (ORP_SCOPE.md, Phase 2).

Grows the retrieval pool from gold-only (pool v1) through larger sizes by adding sampled Swahili
Wikipedia distractors, so recall@k can be measured as the pool hardens. The pools are *nested*: each
larger pool is the smaller one plus more distractors, so the curve isolates the effect of pool size
alone (same gold, same smaller distractors, just more of them).

How nesting + cheap re-runs are achieved:
- Gold is always the full pool v1 (`passage_pool.jsonl`); it is included intact in every size, so the
  650/650 gold coverage from P2 carries over unchanged.
- The clean distractors are permuted once with a fixed seed. Every pool size takes a *prefix* of that
  one permutation, so size S's distractors are a subset of size S+1's - nesting for free - and the
  distractor embeddings (step 3) are encoded once for the largest pool and sliced for the smaller.

Leakage: distractors exclude gold articles by normalised title, then a content audit (`distractors`)
drops any chunk that reproduces 10 consecutive words of a gold pool passage. Both are logged to the
manifest.

Addition 3 (Elliott): the real yield of the sw dump is counted here and the end-state size is clamped
to it if the dump yields fewer passages than the target - the realised sizes are what go to PROGRESS.

Runs on strauss (HF access). Writes the distractor pool + manifest under data/ (gitignored).

  uv run python -m crag.retrieve.pool      # gold pool v1 (prerequisite)
  uv run python -m crag.retrieve.nested    # + sampled distractors, nested sizes
"""

import json
from pathlib import Path

import numpy as np

from crag.retrieve.distractors import (
    WIKI_CONFIG,
    WIKI_REPO,
    Passage,
    audit_leaks,
    build_distractors,
    gold_shingle_set,
    load_sw_wikipedia,
    normalize_title,
)
from crag.retrieve.pool import POOL

DISTRACTOR_POOL = Path("data/processed/distractor_pool.jsonl")
NESTED_MANIFEST = Path("data/processed/nested_manifest.json")

SEED = 0
# Requested *total* pool sizes (gold + distractors). gold-only is implicit. Clamped to the real yield.
TARGET_SIZES = [50_000, 200_000]


def permute(passages: list[Passage], seed: int = SEED) -> list[Passage]:
    """Deterministic permutation (numpy default_rng is stable across machines/python versions)."""
    order = np.random.default_rng(seed).permutation(len(passages))
    return [passages[i] for i in order]


def realized_sizes(n_gold: int, n_distractors: int, targets: list[int]) -> list[int]:
    """The distinct total pool sizes actually built: gold-only plus each target clamped to the yield.

    If the dump yields fewer distractors than a target needs, that target collapses onto the real max,
    so the returned list may be shorter than requested (and PROGRESS records the real sizes)."""
    total_max = n_gold + n_distractors
    sizes = {n_gold} | {min(t, total_max) for t in targets}
    return sorted(sizes)


def read_pool_rows(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in text if line.strip()]


def write_passages(passages: list[Passage], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(p.to_dict(), ensure_ascii=False) + "\n" for p in passages),
        encoding="utf-8",
    )


def main() -> None:
    gold_rows = read_pool_rows(POOL)
    n_gold = len(gold_rows)
    gold_titles = {normalize_title(r["title"]) for r in gold_rows}
    gold_texts = [r["text"] for r in gold_rows]

    print(f"gold pool v1: {n_gold} passages from {len(gold_titles)} articles")
    print(f"loading {WIKI_REPO} [{WIKI_CONFIG}] and chunking (excluding gold titles)...")
    distractors = build_distractors(load_sw_wikipedia(), gold_titles)

    # Content audit: drop any distractor reproducing a gold passage (gold article under a variant title)
    gold_sh = gold_shingle_set(gold_texts)
    clean, leaking = audit_leaks(distractors, gold_sh)
    leak_titles = sorted({p.title for p in leaking})
    print(
        f"distractor yield: {len(distractors)} chunks; "
        f"content audit dropped {len(leaking)} leaking chunks "
        f"from {len(leak_titles)} article(s)"
    )

    shuffled = permute(clean)
    sizes = realized_sizes(n_gold, len(shuffled), TARGET_SIZES)
    max_distractors = sizes[-1] - n_gold
    write_passages(shuffled[:max_distractors], DISTRACTOR_POOL)

    manifest = {
        "wiki_repo": WIKI_REPO,
        "wiki_config": WIKI_CONFIG,
        "seed": SEED,
        "gold_pool_passages": n_gold,
        "gold_articles": len(gold_titles),
        "distractor_yield_total": len(distractors),
        "leaks_dropped": len(leaking),
        "leak_articles": leak_titles[:20],
        "distractor_clean": len(clean),
        "target_sizes": TARGET_SIZES,
        "realized_pool_sizes": sizes,
        "distractors_per_size": {str(s): s - n_gold for s in sizes},
    }
    NESTED_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    NESTED_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")

    print(f"\nrealized nested pool sizes (gold always included): {sizes}")
    if max(TARGET_SIZES) > n_gold + len(shuffled):
        print(
            f"  NOTE: target {max(TARGET_SIZES)} exceeds the real max "
            f"{n_gold + len(shuffled)} (gold {n_gold} + {len(shuffled)} clean distractors); "
            f"end-state clamped to {sizes[-1]}"
        )
    print(f"wrote {DISTRACTOR_POOL} ({max_distractors} distractors) and {NESTED_MANIFEST}")


if __name__ == "__main__":
    main()
