"""bge-m3 dense embeddings for retrieval (ORP_SCOPE.md, Phase 2).

Dense vectors only: no sparse, no reranker, per scope. The weights come from Hugging Face and the
model runs on a GPU, so this runs on IMS/strauss, not the Mac or the HF-blocked container. The
FlagEmbedding import is lazy so the module loads anywhere (CI, Mac) without it installed. Embeddings
are cached to a .npy file, so a re-run never re-encodes. Rejected: bge-m3 sparse/ColBERT outputs,
which the scope cuts along with the reranker.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-m3"


def load_encoder(model_name: str = MODEL, use_fp16: bool = True):
    """Load bge-m3 (fp16 on GPU by default). Needs the gpu extra and HF access for the weights."""
    from FlagEmbedding import BGEM3FlagModel  # lazy: gpu-only, weights from HF Hub

    return BGEM3FlagModel(model_name, use_fp16=use_fp16)


def encode_texts(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Dense embeddings for a list of texts, as a (len(texts), dim) float32 array."""
    out = model.encode(
        texts,
        batch_size=batch_size,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    return np.asarray(out["dense_vecs"], dtype=np.float32)


def encode_cached(
    texts: list[str],
    cache_path: str | Path,
    model,
    encoder: Callable[[object, list[str]], np.ndarray] = encode_texts,
) -> np.ndarray:
    """Encode texts, caching the result to cache_path; a later call reloads instead of re-encoding.

    The cache is keyed only by path (one file per text set), so give the pool and the queries
    distinct paths. `encoder` is injected so the orchestration is testable without a real model.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)
    vecs = encoder(model, texts)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vecs)
    return vecs
