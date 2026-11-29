"""Nested pool-size retrieval: bge-m3 recall@k as the pool grows (ORP_SCOPE.md, Phase 2).

Two measurements, from one encode of the distractor pool:
  (1) a scaling curve - text recall@k at every realised pool size (gold-only -> ... -> max);
  (2) an end-state table - all 5 conditions at the largest pool, the realistic setting.

Reuses the gold pool embeddings from P2 (`pool_emb.npy`) and the P2 query embeddings unchanged, so
only the distractors are newly encoded. Distractor embeddings are cached to one `.npy` keyed to the
pool version (seed + config, via the manifest); because the pools are nested prefixes, a smaller pool
just slices that one cache - no re-encoding.

Addition 2 (Elliott): the result file reports gold-candidate vs distractor word-count distributions,
and flags if the gold candidates diverge far from ~100 words (then we would reconsider re-chunking
gold). Frame findings on curve shape / relative degradation, not absolute recall - the mixed unit
sizes make absolute numbers only comparable within this study.

Runs on strauss (GPU + HF). Prerequisites: `crag.retrieve.pool`, `crag.retrieve.run` (query embeds),
`crag.retrieve.nested` (distractor pool + manifest).

  uv run python -m crag.retrieve.run_nested
"""

import json
from pathlib import Path

import numpy as np

from crag.data.sdqa import VARIETIES
from crag.retrieve import run as p2run
from crag.retrieve.encode import encode_cached, load_encoder
from crag.retrieve.nested import DISTRACTOR_POOL, NESTED_MANIFEST, read_pool_rows
from crag.retrieve.pool import POOL, passage_id, read_items
from crag.retrieve.recall import gold_ranks, recall_at_k

RESULT = Path("data/processed/retrieval_recall_nested.json")
DISTRACTOR_EMB = Path("data/processed/distractor_emb.npy")
TARGET_WORDS = 100  # distractor chunk target; gold candidates are compared against it
DIVERGENCE_TOL = 40  # |gold median or mean - 100| beyond this flags the mixed-unit concern


def word_count_stats(texts: list[str]) -> dict:
    """Word-count distribution of a passage set: mean, min/max, and 5/25/50/75/95 percentiles."""
    wc = np.array([len(t.split()) for t in texts], dtype=np.int64)
    if wc.size == 0:
        return {"n": 0}
    p5, p25, p50, p75, p95 = np.percentile(wc, [5, 25, 50, 75, 95])
    return {
        "n": int(wc.size),
        "mean": round(float(wc.mean()), 1),
        "min": int(wc.min()),
        "p5": round(float(p5)),
        "p25": round(float(p25)),
        "median": round(float(p50)),
        "p75": round(float(p75)),
        "p95": round(float(p95)),
        "max": int(wc.max()),
    }


def gold_length_diverges(gold_stats: dict, target: int = TARGET_WORDS, tol: int = DIVERGENCE_TOL) -> bool:
    """True if the gold candidates sit far from the distractor target length (the mixed-unit flag)."""
    return abs(gold_stats["median"] - target) > tol or abs(gold_stats["mean"] - target) > tol


def pool_at_size(
    gold_ids: list[str],
    gold_vecs: np.ndarray,
    dist_ids: list[str],
    dist_vecs: np.ndarray,
    size: int,
) -> tuple[list[str], np.ndarray]:
    """The pool (ids + vecs) at a total size: all gold plus a prefix of the shuffled distractors."""
    d = size - len(gold_ids)
    if d <= 0:
        return gold_ids, gold_vecs
    return gold_ids + dist_ids[:d], np.concatenate([gold_vecs, dist_vecs[:d]], axis=0)


def recall_over_sizes(
    query_vecs: np.ndarray,
    eval_gold_ids: list[str],
    gold_ids: list[str],
    gold_vecs: np.ndarray,
    dist_ids: list[str],
    dist_vecs: np.ndarray,
    sizes: list[int],
    ks: list[int],
) -> dict[str, dict[int, float]]:
    """recall@k for one query set at each nested pool size - the scaling curve."""
    out: dict[str, dict[int, float]] = {}
    for size in sizes:
        pool_ids, pool_vecs = pool_at_size(gold_ids, gold_vecs, dist_ids, dist_vecs, size)
        ranks = gold_ranks(query_vecs, pool_vecs, pool_ids, eval_gold_ids)
        out[str(size)] = recall_at_k(ranks, ks)
    return out


def main() -> None:
    ks = p2run.KS
    gold_rows = read_pool_rows(POOL)
    gold_ids = [r["passage_id"] for r in gold_rows]
    gold_texts = [r["text"] for r in gold_rows]

    dist_rows = read_pool_rows(DISTRACTOR_POOL)
    dist_ids = [r["passage_id"] for r in dist_rows]
    dist_texts = [r["text"] for r in dist_rows]

    manifest = json.loads(Path(NESTED_MANIFEST).read_text(encoding="utf-8"))
    sizes = manifest["realized_pool_sizes"]

    items = read_items(p2run.SNAPSHOT)
    eval_gold_ids = [passage_id(it["document_title"], it["gold_passage_index"]) for it in items]
    whisper = {v: p2run.load_whisper(p2run.WHISPER[v]) for v in VARIETIES}
    queries = p2run.build_queries(items, whisper)

    model = load_encoder()
    gold_vecs = encode_cached(gold_texts, p2run.POOL_EMB, model)  # reuse P2 gold embeddings
    dist_vecs = encode_cached(dist_texts, DISTRACTOR_EMB, model)  # encode distractors once
    query_vecs = {
        name: encode_cached(q, p2run.QUERY_EMB_DIR / f"{name}.npy", model)
        for name, q in queries.items()
    }

    # (1) scaling curve: text recall@k at every pool size
    text_scaling = recall_over_sizes(
        query_vecs["text"], eval_gold_ids, gold_ids, gold_vecs, dist_ids, dist_vecs, sizes, ks
    )

    # (2) end-state: all 5 conditions at the largest pool
    max_size = sizes[-1]
    pool_ids, pool_vecs = pool_at_size(gold_ids, gold_vecs, dist_ids, dist_vecs, max_size)
    end_state = {
        name: recall_at_k(gold_ranks(qv, pool_vecs, pool_ids, eval_gold_ids), ks)
        for name, qv in query_vecs.items()
    }

    gold_stats = word_count_stats(gold_texts)
    result = {
        "n": len(items),
        "ks": ks,
        "gold_pool": len(gold_ids),
        "realized_pool_sizes": sizes,
        "wiki_config": manifest["wiki_config"],
        "seed": manifest["seed"],
        "distractor_yield_total": manifest["distractor_yield_total"],
        "leaks_dropped": manifest["leaks_dropped"],
        "word_counts": {
            "gold_candidates": gold_stats,
            "distractors": word_count_stats(dist_texts),
            "gold_diverges_from_100w": gold_length_diverges(gold_stats),
        },
        "text_scaling_recall": text_scaling,
        "end_state_pool": max_size,
        "end_state_recall": end_state,
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"nested retrieval over {len(items)} questions; gold pool {len(gold_ids)}\n")
    print("text recall@k scaling curve:")
    print("pool".rjust(10) + "".join(f"R@{k}".rjust(9) for k in ks))
    for size in sizes:
        rec = text_scaling[str(size)]
        print(f"{size}".rjust(10) + "".join(f"{rec[k]:.3f}".rjust(9) for k in ks))
    print(f"\nall 5 conditions at pool {max_size}:")
    print("condition".ljust(18) + "".join(f"R@{k}".rjust(9) for k in ks))
    for name, rec in end_state.items():
        print(name.ljust(18) + "".join(f"{rec[k]:.3f}".rjust(9) for k in ks))
    gc = result["word_counts"]
    print(
        f"\nword counts - gold candidates median {gc['gold_candidates']['median']}w, "
        f"distractors median {gc['distractors']['median']}w; "
        f"gold diverges from 100w: {gc['gold_diverges_from_100w']}"
    )
    print(f"wrote {RESULT}")


if __name__ == "__main__":
    main()
