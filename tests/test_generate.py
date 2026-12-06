from crag.generate.generate import build_prompt, generate_answers
from crag.generate.qa_metrics import exact_match, token_f1


def test_exact_match():
    assert exact_match("Paris", ["paris"]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0
    assert exact_match("mwaka 1969", ["1969", "mwaka 1969"]) == 1.0


def test_token_f1():
    assert token_f1("Yuri Gagarin", ["yuri gagarin"]) == 1.0
    assert token_f1("abc", ["xyz"]) == 0.0
    assert 0.0 < token_f1("mwaka 1969", ["1969"]) < 1.0


def test_build_prompt_contains():
    p = build_prompt("Swali gani?", "Aya ya mfano")
    assert "Swali gani?" in p
    assert "Aya ya mfano" in p


def test_generate_answers_caches(tmp_path):
    calls = []

    def fake(model, prompt, client=None):
        calls.append(prompt)
        return "jibu"

    items = [
        {"example_id": 1, "gold_question": "q1", "gold_passage": "p1"},
        {"example_id": 2, "gold_question": "q2", "gold_passage": "p2"},
    ]
    cache = tmp_path / "c.json"
    first = generate_answers(items, lambda it: it["gold_passage"], "m", cache, generator=fake, min_interval=0)
    assert first == {1: "jibu", 2: "jibu"}
    assert len(calls) == 2
    second = generate_answers(items, lambda it: it["gold_passage"], "m", cache, generator=fake, min_interval=0)
    assert second == {1: "jibu", 2: "jibu"}
    assert len(calls) == 2
