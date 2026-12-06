import numpy as np

from crag.retrieve.recall import top_k_ids


def test_top_k_ids_orders_by_cosine():
    pool = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    ids = ["a", "b", "c"]
    q = np.array([[1.0, 0.0]])
    assert top_k_ids(q, pool, ids, k=2) == [["a", "c"]]
