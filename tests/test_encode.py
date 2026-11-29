import numpy as np

from crag.retrieve import encode


def test_encode_cached_caches_and_reloads(tmp_path):
    calls = []

    def fake_encoder(model, texts):
        calls.append(list(texts))
        return np.arange(len(texts) * 2, dtype=np.float32).reshape(len(texts), 2)

    path = tmp_path / "emb.npy"
    first = encode.encode_cached(["a", "b"], path, model=None, encoder=fake_encoder)
    assert first.shape == (2, 2)
    assert path.exists()
    assert calls == [["a", "b"]]

    # second call reloads from disk, does not re-encode
    second = encode.encode_cached(["a", "b"], path, model=None, encoder=fake_encoder)
    assert np.array_equal(first, second)
    assert calls == [["a", "b"]]
