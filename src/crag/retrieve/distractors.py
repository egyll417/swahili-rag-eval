"""Swahili Wikipedia distractor passages for the nested pool-size study (ORP_SCOPE.md, Phase 2).

The gold-only pool (pool v1) makes recall@k an upper bound: every passage belongs to an article a
question points at. This module adds *distractors* - passages from other Swahili Wikipedia articles -
so we can grow the pool (gold-only -> 50k -> 200k) and watch recall degrade.

Design (confirmed with Elliott):
- Source: `wikimedia/wikipedia`, config `20231101.sw` (pinned snapshot). Loaded on strauss (HF access);
  not exercised in CI.
- Gold passages stay TyDi candidate units (exact gold id, as in `pool.py`); distractors are chunked
  into ~100-word windows. The pool therefore mixes unit sizes on purpose - distractors carry no gold
  label, so their chunk size is free, and gold stays exact and comparable with the P2 numbers.
- Leakage guard, the one path that would silently inflate recall (a gold article re-entering as a
  distractor): (1) normalise titles before excluding, so `_`/space/case/redirect-casing variants map
  together; (2) a content audit - drop any distractor chunk that shares a 10-gram with a gold passage,
  catching a gold article that slipped in under a title normalisation misses.

Sampling (seeded permutation -> nested prefixes) and pool assembly live in `nested.py` (step 2).
"""

from collections.abc import Iterable, Iterator

from crag.retrieve.pool import Passage, passage_id

WIKI_REPO = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.sw"  # pinned Swahili snapshot, for reproducibility

CHUNK_WORDS = 100  # target passage length in words
MIN_TAIL = 30  # a trailing chunk shorter than this is merged into the previous one
SHINGLE_N = 10  # n-gram length for the content leakage audit
MIN_SHINGLE_WORDS = 3  # a passage shorter than SHINGLE_N needs at least this many words to audit


def normalize_title(title: str) -> str:
    """Canonical title for matching: underscores->spaces, whitespace-collapsed, casefolded.

    Deliberately aggressive: over-excluding a distractor is harmless, but letting a gold article back
    in under a variant title inflates recall. So any title that collides with a gold title after this
    normalisation is dropped.
    """
    return " ".join(title.replace("_", " ").split()).casefold()


def chunk_words(text: str, size: int = CHUNK_WORDS, min_tail: int = MIN_TAIL) -> list[str]:
    """Split text into ~`size`-word windows; a short trailing window merges into the previous one.

    Merging the tail avoids spawning 5-word "passages" at article ends. A single short article stays
    one passage. Returns [] for empty text.
    """
    words = text.split()
    if not words:
        return []
    chunks = [words[i : i + size] for i in range(0, len(words), size)]
    if len(chunks) >= 2 and len(chunks[-1]) < min_tail:
        chunks[-2].extend(chunks.pop())
    return [" ".join(c) for c in chunks]


def article_distractor_passages(title: str, text: str, size: int = CHUNK_WORDS) -> list[Passage]:
    """Chunk one article into distractor passages, ids `title#chunkindex` (reusing the pool scheme)."""
    return [
        Passage(passage_id(title, i), title, i, chunk)
        for i, chunk in enumerate(chunk_words(text, size))
    ]


def normalized_gold_titles(items: Iterable[dict]) -> set[str]:
    """Normalised titles of the gold articles, from the eval-set snapshot records."""
    return {normalize_title(it["document_title"]) for it in items}


def build_distractors(
    source: Iterable[tuple[str, str]],
    exclude_titles: set[str],
    size: int = CHUNK_WORDS,
) -> list[Passage]:
    """All distractor passages, excluding gold articles, in a stable canonical order.

    `source` yields (title, text). Articles whose normalised title is in `exclude_titles`, or whose
    normalised title was already seen, are dropped. Canonical order = articles sorted by normalised
    title, chunks in order - so a later seeded permutation is reproducible across machines.
    """
    rows: dict[str, tuple[str, str]] = {}
    for title, text in source:
        nt = normalize_title(title)
        if nt in exclude_titles or nt in rows:
            continue
        rows[nt] = (title, text)
    passages: list[Passage] = []
    for nt in sorted(rows):
        title, text = rows[nt]
        passages.extend(article_distractor_passages(title, text, size))
    return passages


# ---- content leakage audit -------------------------------------------------------------------


def shingles(text: str, n: int = SHINGLE_N) -> set[str]:
    """Set of casefolded word n-grams. A passage shorter than n is its own single shingle (if it has
    at least MIN_SHINGLE_WORDS words), so short gold passages are still auditable without being so
    generic that they false-positive."""
    words = text.casefold().split()
    if len(words) < n:
        return {" ".join(words)} if len(words) >= MIN_SHINGLE_WORDS else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def gold_shingle_set(gold_passages: Iterable[str], n: int = SHINGLE_N) -> set[str]:
    """All n-gram shingles across the gold passages, for membership-testing distractors."""
    out: set[str] = set()
    for passage in gold_passages:
        out |= shingles(passage, n)
    return out


def audit_leaks(
    passages: Iterable[Passage],
    gold_shingles: set[str],
    n: int = SHINGLE_N,
) -> tuple[list[Passage], list[Passage]]:
    """Split distractors into (clean, leaking). A distractor leaks if it shares any gold shingle -
    i.e. it reproduces 10 consecutive words of a gold passage, so it is almost certainly the gold
    article under a variant title. Verbatim 10-gram overlap makes false positives negligible."""
    clean: list[Passage] = []
    leaking: list[Passage] = []
    for p in passages:
        (leaking if shingles(p.text, n) & gold_shingles else clean).append(p)
    return clean, leaking


# ---- source loader (runs on strauss; lazy datasets import, not exercised in CI) ---------------


def load_sw_wikipedia(config: str = WIKI_CONFIG) -> Iterator[tuple[str, str]]:
    """Yield (title, text) for every article in the pinned Swahili Wikipedia snapshot.

    Needs HF access, so this runs on strauss, not the HF-blocked container. `datasets` is a core dep
    but its import is heavy, so it is imported lazily here (as FlagEmbedding is in encode.py)."""
    from datasets import load_dataset  # lazy: heavy import, needs HF access for the data

    ds = load_dataset(WIKI_REPO, config, split="train")
    for row in ds:
        yield row["title"], row["text"]
