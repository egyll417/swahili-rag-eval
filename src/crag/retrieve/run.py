"""bge-m3 dense retrieval over the Swahili pool, scored by recall@k for all 5 conditions (Phase 2).

Runs on strauss (GPU + HF). Encodes the passage pool once, then runs retrieval with five query sets:
the written question (`text`), and the ASR transcripts for {kenya, tanzania} x {whisper, google}. The
drop from `text` to a speech condition is the cost ASR errors impose on retrieval. Embeddings are
cached per query set, so re-runs are cheap.

Writes two files: recall@k aggregates (`retrieval_recall.json`), and the top-k retrieved passage ids
per question per condition (`retrieval_topk.json`), which the generation stage reads as its context.

Needs the pool (`crag.retrieve.pool`) and, for the speech conditions, the Whisper transcripts from P1
(`data/processed/whisper_<variety>.json`) and the Google transcripts carried in the snapshot.

  uv run python -m crag.retrieve.pool
  uv run python -m crag.retrieve.run
"""

import json
from pathlib import Path

from crag.data.sdqa import VARIETIES
from crag.retrieve.encode import encode_cached, load_encoder
from crag.retrieve.pool import POOL, passage_id, read_items
from crag.retrieve.recall import gold_ranks, recall_at_k, top_k_ids

SNAPSHOT = Path("data/processed/sdqa_sw_test.jsonl")
RESULT = Path("data/processed/retrieval_recall.json")
TOPK = Path("data/processed/retrieval_topk.json")
POOL_EMB = Path("data/processed/pool_emb.npy")
QUERY_EMB_DIR = Path("data/processed/query_emb")
WHISPER = {v: Path(f"data/processed/whisper_{v}.json") for v in VARIETIES}
KS = [1, 5, 10, 20, 100]
DUMP_K = 20  # retrieved passage ids saved per query for the generation stage


def read_pool(path: str | Path) -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["passage_id"] for r in rows], [r["text"] for r in rows]


def load_whisper(path: str | Path) -> dict[int, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): v for k, v in data.items()}


def build_queries(items: list[dict], whisper: dict[str, dict[int, str]]) -> dict[str, list[str]]:
    """{condition: [query per item]} for the 5 conditions, given per-variety Whisper transcripts."""
    conditions = {"text": [it["gold_question"] for it in items]}
    for v in VARIETIES:
        conditions[f"google-{v}"] = [it["google_transcripts"][v] for it in items]
    for v in VARIETIES:
        conditions[f"whisper-{v}"] = [whisper[v][it["example_id"]] for it in items]
    return conditions


def main() -> None:
    pool_ids, pool_texts = read_pool(POOL)
    items = read_items(SNAPSHOT)
    example_ids = [it["example_id"] for it in items]
    gold_ids = [passage_id(it["document_title"], it["gold_passage_index"]) for it in items]
    whisper = {v: load_whisper(WHISPER[v]) for v in VARIETIES}

    model = load_encoder()
    pool_vecs = encode_cached(pool_texts, POOL_EMB, model)

    results = {}
    topk = {}
    for name, queries in build_queries(items, whisper).items():
        query_vecs = encode_cached(queries, QUERY_EMB_DIR / f"{name}.npy", model)
        ranks = gold_ranks(query_vecs, pool_vecs, pool_ids, gold_ids)
        results[name] = recall_at_k(ranks, KS)
        ids = top_k_ids(query_vecs, pool_vecs, pool_ids, DUMP_K)
        topk[name] = {str(eid): row for eid, row in zip(example_ids, ids, strict=True)}

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps({"n": len(items), "pool": len(pool_ids), "conditions": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    TOPK.write_text(
        json.dumps({"k": DUMP_K, "conditions": topk}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"bge-m3 dense recall@k over {len(items)} questions, pool {len(pool_ids)} passages:\n")
    print("condition".ljust(18) + "".join(f"R@{k}".rjust(9) for k in KS))
    for name, rec in results.items():
        print(name.ljust(18) + "".join(f"{rec[k]:.3f}".rjust(9) for k in KS))
    print(f"\nwrote {RESULT}")
    print(f"wrote {TOPK}")


if __name__ == "__main__":
    main()
