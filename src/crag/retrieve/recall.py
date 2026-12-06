"""Recall@k for dense retrieval (ORP_SCOPE.md, Phase 2).

Given query and passage embeddings, rank the pool by cosine similarity per query and ask whether the
question's gold passage lands in the top k. recall@k is the fraction of questions where it does.

The ranking math is kept apart from the embedding model so it is testable without a GPU: feed small
vectors and check the ranks. A question's "rank" is how many passages score strictly higher than its
gold passage, so rank 0 means the gold passage is top-1 (ties are counted optimistically, which is
rare with float embeddings).
"""

import numpy as np


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def gold_ranks(
    query_vecs: np.ndarray,
    pool_vecs: np.ndarray,
    pool_ids: list[str],
    gold_ids: list[str],
) -> list[int]:
    """Per query, the rank of its gold passage (0 = top-1) by cosine similarity over the pool."""
    queries = _l2_normalize(query_vecs)
    passages = _l2_normalize(pool_vecs)
    sims = queries @ passages.T  # (n_queries, n_pool)
    col_of = {pid: j for j, pid in enumerate(pool_ids)}
    ranks = []
    for i, gid in enumerate(gold_ids):
        gold_sim = sims[i, col_of[gid]]
        ranks.append(int((sims[i] > gold_sim).sum()))
    return ranks


def recall_at_k(ranks: list[int], ks: list[int]) -> dict[int, float]:
    """Fraction of questions whose gold passage is within the top k."""
    n = len(ranks)
    return {k: (sum(1 for r in ranks if r < k) / n if n else 0.0) for k in ks}


def top_k_ids(
    query_vecs: np.ndarray,
    pool_vecs: np.ndarray,
    pool_ids: list[str],
    k: int,
) -> list[list[str]]:
    """Per query, the ids of the top-k passages by cosine similarity (highest first)."""
    queries = _l2_normalize(query_vecs)
    passages = _l2_normalize(pool_vecs)
    sims = queries @ passages.T
    return [[pool_ids[j] for j in np.argsort(-sims[i])[:k]] for i in range(sims.shape[0])]
