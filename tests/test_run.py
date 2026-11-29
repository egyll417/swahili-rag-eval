from crag.retrieve.run import build_queries


def test_build_queries_covers_five_conditions():
    items = [
        {
            "example_id": 1,
            "gold_question": "swali",
            "google_transcripts": {"kenya": "g-ke", "tanzania": "g-tz"},
        }
    ]
    whisper = {"kenya": {1: "w-ke"}, "tanzania": {1: "w-tz"}}

    q = build_queries(items, whisper)
    assert set(q) == {"text", "google-kenya", "google-tanzania", "whisper-kenya", "whisper-tanzania"}
    assert q["text"] == ["swali"]
    assert q["google-kenya"] == ["g-ke"]
    assert q["google-tanzania"] == ["g-tz"]
    assert q["whisper-kenya"] == ["w-ke"]
    assert q["whisper-tanzania"] == ["w-tz"]
