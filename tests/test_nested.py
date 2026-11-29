from itertools import pairwise

from crag.retrieve import nested
from crag.retrieve.pool import Passage


def _passages(n: int) -> list[Passage]:
    return [Passage(f"D#{i}", "D", i, f"text {i}") for i in range(n)]


def test_permute_is_deterministic_and_a_bijection():
    passages = _passages(50)
    a = nested.permute(passages, seed=0)
    b = nested.permute(passages, seed=0)
    assert [p.passage_id for p in a] == [p.passage_id for p in b]  # same seed -> same order
    assert {p.passage_id for p in a} == {p.passage_id for p in passages}  # no loss/dup
    assert [p.passage_id for p in a] != [p.passage_id for p in passages]  # actually shuffled


def test_permute_differs_by_seed():
    passages = _passages(50)
    assert [p.passage_id for p in nested.permute(passages, 0)] != [
        p.passage_id for p in nested.permute(passages, 1)
    ]


def test_realized_sizes_clamps_to_yield():
    # yield smaller than the biggest target -> that target collapses onto the real max
    assert nested.realized_sizes(n_gold=8000, n_distractors=30000, targets=[50_000, 200_000]) == [
        8000,
        38000,  # min(50k, 38k) -> 38k == real max
    ]


def test_realized_sizes_full_targets_when_yield_large():
    assert nested.realized_sizes(n_gold=8000, n_distractors=500_000, targets=[50_000, 200_000]) == [
        8000,
        50_000,
        200_000,
    ]


def test_pools_are_nested_prefixes():
    # the property step 3 relies on: smaller pool's distractors subset the larger pool's
    n_gold = 8000
    shuffled = nested.permute(_passages(300_000), seed=0)
    sizes = nested.realized_sizes(n_gold, len(shuffled), [50_000, 200_000])
    prefixes = [[p.passage_id for p in shuffled[: s - n_gold]] for s in sizes]
    for smaller, larger in pairwise(prefixes):
        assert smaller == larger[: len(smaller)]  # strict prefix -> nested
