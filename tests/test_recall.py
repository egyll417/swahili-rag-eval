import numpy as np

from crag.retrieve.recall import gold_ranks, recall_at_k


def test_recall_at_k_counts_within_k():
    ranks = [0, 3, 10]
    assert recall_at_k(ranks, [1, 5, 20]) == {1: 1 / 3, 5: 2 / 3, 20: 1.0}


def test_recall_at_k_empty():
    assert recall_at_k([], [1, 5]) == {1: 0.0, 5: 0.0}


def test_gold_ranks_orders_by_cosine():
    pool_ids = ["a", "b", "c"]
    pool_vecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    # q1 points at b (rank 0 for b); q2 points at a (rank 0 for a)
    query_vecs = np.array([[0, 1, 0], [0.9, 0.1, 0]], dtype=np.float32)
    assert gold_ranks(query_vecs, pool_vecs, pool_ids, ["b", "a"]) == [0, 0]
    # for q1, gold "a" has sim 0 while "b" has sim 1 -> one passage beats it -> rank 1
    assert gold_ranks(query_vecs[:1], pool_vecs, pool_ids, ["a"]) == [1]


def test_gold_ranks_handles_unnormalized_vectors():
    pool_ids = ["a", "b"]
    pool_vecs = np.array([[10, 0], [0, 2]], dtype=np.float32)  # different magnitudes
    query_vecs = np.array([[0, 5]], dtype=np.float32)  # cosine-closest to b
    assert gold_ranks(query_vecs, pool_vecs, pool_ids, ["b"]) == [0]
