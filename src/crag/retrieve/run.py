"""bge-m3 dense retrieval over the Swahili pool, scored by recall@k (ORP_SCOPE.md, Phase 2).

Runs on strauss (GPU + HF). Encodes the passage pool and the 845 questions with bge-m3, ranks each
question's gold passage, and writes recall@k. Embeddings are cached, so a re-run is cheap.

Build the pool first:  uv run python -m crag.retrieve.pool
Then (on a GPU host):   uv run python -m crag.retrieve.run
"""

import json
from pathlib import Path

from crag.retrieve.encode import encode_cached, load_encoder
from crag.retrieve.pool import POOL, passage_id, read_items
from crag.retrieve.recall import gold_ranks, recall_at_k

SNAPSHOT = Path("data/processed/sdqa_sw_test.jsonl")
RESULT = Path("data/processed/retrieval_recall.json")
POOL_EMB = Path("data/processed/pool_emb.npy")
QUERY_EMB = Path("data/processed/query_emb.npy")
KS = [1, 5, 10, 20, 100]


def read_pool(path: str | Path) -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["passage_id"] for r in rows], [r["text"] for r in rows]


def main() -> None:
    pool_ids, pool_texts = read_pool(POOL)
    items = read_items(SNAPSHOT)
    queries = [it["gold_question"] for it in items]
    gold_ids = [passage_id(it["document_title"], it["gold_passage_index"]) for it in items]

    model = load_encoder()
    pool_vecs = encode_cached(pool_texts, POOL_EMB, model)
    query_vecs = encode_cached(queries, QUERY_EMB, model)

    ranks = gold_ranks(query_vecs, pool_vecs, pool_ids, gold_ids)
    recall = recall_at_k(ranks, KS)

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps({"n": len(ranks), "pool": len(pool_ids), "recall_at_k": recall}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"bge-m3 dense recall@k over {len(ranks)} questions, pool {len(pool_ids)} passages:\n")
    for k, v in recall.items():
        print(f"  recall@{k:<4} {v:.3f}")
    print(f"\nwrote {RESULT}")


if __name__ == "__main__":
    main()
