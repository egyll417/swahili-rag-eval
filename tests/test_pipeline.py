from crag.eval.pipeline import attribute, context_from_ids


def test_context_from_ids():
    pool = {"a#0": "alpha", "b#1": "beta"}
    ctx = context_from_ids(["a#0", "b#1", "missing#9"], pool, k=5)
    assert "alpha" in ctx and "beta" in ctx
    assert "[1]" in ctx and "[2]" in ctx


def test_attribute_buckets_and_counterfactual():
    items = [
        {"example_id": 1, "document_title": "A", "gold_passage_index": 0},
        {"example_id": 2, "document_title": "B", "gold_passage_index": 0},
    ]
    topk = {"conditions": {
        "text": {"1": ["A#0"], "2": ["B#0"]},
        "google-kenya": {"1": ["A#0"], "2": ["X#9"]},
        "google-tanzania": {"1": ["X#9"], "2": ["B#0"]},
        "whisper-kenya": {"1": ["A#0"], "2": ["B#0"]},
        "whisper-tanzania": {"1": ["A#0"], "2": ["B#0"]},
    }}
    verdicts = {
        "text": {1: 1, 2: 1},
        "google-kenya": {1: 0},
        "google-tanzania": {2: 1},
        "whisper-kenya": {1: 1, 2: 1},
        "whisper-tanzania": {1: 1, 2: 1},
    }
    out = attribute(items, topk, verdicts, k=5)
    assert out["text"]["accuracy"] == 1.0
    gk = out["google-kenya"]
    assert gk["generation_failure"] == 0.5
    assert gk["retrieval_failure"] == 0.5
    assert gk["accuracy"] == 0.0
    assert gk["asr_induced_failures"] == 2
    assert gk["inherent_failures"] == 0
