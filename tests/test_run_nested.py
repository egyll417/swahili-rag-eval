import numpy as np

from crag.retrieve import run_nested as rn


def test_word_count_stats():
    stats = rn.word_count_stats(["one two three", "a b", "w x y z"])
    assert stats["n"] == 3
    assert stats["min"] == 2 and stats["max"] == 4
    assert stats["median"] == 3


def test_gold_length_diverges_flag():
    assert rn.gold_length_diverges({"median": 45, "mean": 50}) is True  # far below 100
    assert rn.gold_length_diverges({"median": 95, "mean": 105}) is False  # near 100


def test_pool_at_size_is_a_nested_prefix():
    gold_ids = ["g0", "g1"]
    gold_vecs = np.zeros((2, 2), dtype=np.float32)
    dist_ids = ["d0", "d1", "d2"]
    dist_vecs = np.ones((3, 2), dtype=np.float32)
    ids_small, vecs_small = rn.pool_at_size(gold_ids, gold_vecs, dist_ids, dist_vecs, size=3)
    ids_big, vecs_big = rn.pool_at_size(gold_ids, gold_vecs, dist_ids, dist_vecs, size=5)
    assert ids_small == ["g0", "g1", "d0"]
    assert ids_big == ["g0", "g1", "d0", "d1", "d2"]
    assert ids_small == ids_big[: len(ids_small)]  # nested
    assert vecs_small.shape == (3, 2) and vecs_big.shape == (5, 2)


def test_pool_at_size_gold_only():
    gold_ids = ["g0", "g1"]
    gold_vecs = np.zeros((2, 2), dtype=np.float32)
    ids, vecs = rn.pool_at_size(gold_ids, gold_vecs, ["d0"], np.ones((1, 2), np.float32), size=2)
    assert ids == gold_ids and vecs.shape == (2, 2)


def test_recall_over_sizes_degrades_as_pool_grows():
    # 1 query. gold g0 is top-1 alone, but distractor d0 (aligned with the query) outranks it once
    # added, so R@1 drops from 1.0 to 0.0 while R@2 stays 1.0 - the degradation the study measures.
    query = np.array([[1.0, 0.2]], dtype=np.float32)
    gold_vecs = np.array([[1.0, 0.0]], dtype=np.float32)  # g0
    dist_vecs = np.array([[1.0, 0.2], [0.0, 1.0]], dtype=np.float32)  # d0 == query dir, d1 orthogonal
    curve = rn.recall_over_sizes(
        query, ["g0"], ["g0"], gold_vecs, ["d0", "d1"], dist_vecs, sizes=[1, 2, 3], ks=[1, 2]
    )
    assert curve["1"] == {1: 1.0, 2: 1.0}
    assert curve["2"] == {1: 0.0, 2: 1.0}
    assert curve["3"] == {1: 0.0, 2: 1.0}
