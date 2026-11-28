from pathlib import Path

from crag.asr import whisper_wer


def test_wav_relpath():
    assert whisper_wer.wav_relpath("kenya", 42) == "test/swa/kenya/wav_swa/42.wav"


def test_wav_paths_local_dir_no_network():
    items = [{"example_id": 1}, {"example_id": 2}]
    root = Path("/sdqa")
    paths = whisper_wer.wav_paths(items, "tanzania", sdqa_dir=root)
    assert paths == {
        1: root / "test/swa/tanzania/wav_swa/1.wav",
        2: root / "test/swa/tanzania/wav_swa/2.wav",
    }


def test_wav_paths_cdn_uses_fetch():
    items = [{"example_id": 7}]
    calls = []

    def fake_get(relpath, cache_dir):
        calls.append((relpath, cache_dir))
        return Path("/cache") / relpath

    paths = whisper_wer.wav_paths(items, "kenya", sdqa_dir=None, get=fake_get)
    assert paths == {7: Path("/cache/test/swa/kenya/wav_swa/7.wav")}
    assert calls == [("test/swa/kenya/wav_swa/7.wav", whisper_wer.CACHE_DIR)]


def test_whisper_transcripts_maps_and_skips_missing():
    whisper = {"kenya": {1: "a", 2: "b"}, "tanzania": {1: "c"}}
    of = whisper_wer.whisper_transcripts(whisper)
    assert of({"example_id": 1}) == {"kenya": "a", "tanzania": "c"}
    assert of({"example_id": 2}) == {"kenya": "b"}  # tanzania missing -> skipped


def test_evaluate_scores_and_records_model():
    items = [{"example_id": 1, "gold_question": "habari za asubuhi"}]
    whisper = {"kenya": {1: "habari za asubuhi"}, "tanzania": {1: "habari"}}
    result = whisper_wer.evaluate(
        items, whisper, model_size="large-v3", model_revision="abc",
        device="cpu", compute_type="int8",
    )
    assert result["model"] == "large-v3"
    assert result["model_revision"] == "abc"
    assert result["device"] == "cpu"
    conditions = result["conditions"]
    assert conditions["kenya"]["wer"] == 0.0  # exact match
    assert conditions["tanzania"]["wer"] == round(2 / 3, 4)  # 2 deletions over 3 ref words


def test_transcribe_variety_caches_and_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    items = [{"example_id": 1}, {"example_id": 2}]
    seen = []

    def fake_transcriber(model, wav, language):
        seen.append(wav)
        return f"text-{wav}"

    out = whisper_wer.transcribe_variety(
        items, "kenya", model=object(), sdqa_dir=Path("/sdqa"), transcriber=fake_transcriber
    )
    assert out == {
        1: "text-/sdqa/test/swa/kenya/wav_swa/1.wav",
        2: "text-/sdqa/test/swa/kenya/wav_swa/2.wav",
    }
    assert (tmp_path / "data/processed/whisper_kenya.json").exists()

    # second call: everything cached, transcriber never invoked again
    seen.clear()
    out2 = whisper_wer.transcribe_variety(
        items, "kenya", model=object(), sdqa_dir=Path("/sdqa"), transcriber=fake_transcriber
    )
    assert out2 == out
    assert seen == []
