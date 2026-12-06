from crag.eval.judge import build_judge_prompt, judge_answers, parse_verdict


def test_parse_verdict():
    assert parse_verdict("CORRECT") == 1
    assert parse_verdict("INCORRECT") == 0
    assert parse_verdict("  correct \n") == 1
    assert parse_verdict("Incorrect, because the date is wrong") == 0


def test_build_judge_prompt_contains():
    p = build_judge_prompt("Q?", ["a", "b"], "cand")
    assert "Q?" in p
    assert "cand" in p
    assert "a | b" in p


def test_judge_answers_caches(tmp_path):
    calls = []

    def fake(model, prompt, client=None):
        calls.append(prompt)
        return "CORRECT"

    items = [
        {"example_id": 1, "gold_question": "q1", "gold_answers": ["x"]},
        {"example_id": 2, "gold_question": "q2", "gold_answers": ["y"]},
    ]
    answers = {1: "x", 2: "z"}
    cache = tmp_path / "j.json"
    v1 = judge_answers(items, lambda it: answers[it["example_id"]], lambda it: it["gold_answers"],
                       "m", cache, judge=fake, min_interval=0)
    assert v1 == {1: 1, 2: 1}
    assert len(calls) == 2
    judge_answers(items, lambda it: answers[it["example_id"]], lambda it: it["gold_answers"],
                  "m", cache, judge=fake, min_interval=0)
    assert len(calls) == 2
