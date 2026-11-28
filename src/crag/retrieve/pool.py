"""Swahili Wikipedia passage pool for retrieval (ORP_SCOPE.md, Phase 2).

The retrieval corpus is the set of passages the system searches. SD-QA's articles are TyDi-QA
Swahili Wikipedia pages, and TyDi already segments each page into passage candidates and marks
which candidate answers each question. We use those candidates as the retrieval units, so the gold
passage is an exact id (title + candidate index) with no chunk-boundary guesswork.

Pool v1 = every passage of every article the eval set points to. A question's gold passage lives in
its own article; the other passages are distractors. Later pools add more articles (nested sizes).

Rejected: re-chunking each article into fixed 100-word windows. Uniform lengths, but the gold label
turns fuzzy (which window counts as gold?); TyDi's own passages keep gold exact. Easy to add as a
variant later.
"""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from crag.data.sdqa import (
    LOCALES,
    SDQA_SHA,
    VARIETIES,
    decode_span,
    fetch,
    jsonl_relpath,
    read_jsonl_gz,
)

SNAPSHOT = Path("data/processed/sdqa_sw_test.jsonl")
POOL = Path("data/processed/passage_pool.jsonl")
CACHE_DIR = Path("data/raw/sdqa") / SDQA_SHA


@dataclass(frozen=True)
class Passage:
    """One retrieval unit: a TyDi passage candidate of a Swahili Wikipedia article."""

    passage_id: str  # f"{title}#{index}"
    title: str
    index: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def passage_id(title: str, index: int) -> str:
    return f"{title}#{index}"


def article_passages(record: dict) -> list[Passage]:
    """Every TyDi passage candidate of one article, decoded from its UTF-8 byte spans."""
    title = record["document_title"]
    doc = record["document_plaintext"].encode("utf-8")
    passages = []
    for i, candidate in enumerate(record["passage_answer_candidates"]):
        text = decode_span(doc, candidate["plaintext_start_byte"], candidate["plaintext_end_byte"])
        passages.append(Passage(passage_id(title, i), title, i, text))
    return passages


def build_pool(records: Iterable[dict], keep_titles: set[str]) -> list[Passage]:
    """All passages of every distinct article whose title is in keep_titles (deduped by title)."""
    seen: set[str] = set()
    pool: list[Passage] = []
    for record in records:
        title = record["document_title"]
        if title in keep_titles and title not in seen:
            seen.add(title)
            pool.extend(article_passages(record))
    return pool


def read_items(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def raw_records(cache_dir: Path) -> Iterable[dict]:
    """Every TyDi record for both varieties (one locale each; the records are identical)."""
    for variety in VARIETIES:
        path = fetch(jsonl_relpath(variety, LOCALES[0]), cache_dir)
        yield from read_jsonl_gz(path)


def main() -> None:
    items = read_items(SNAPSHOT)
    gold_titles = {it["document_title"] for it in items}
    gold_ids = {passage_id(it["document_title"], it["gold_passage_index"]) for it in items}

    pool = build_pool(raw_records(CACHE_DIR), gold_titles)
    ids = {p.passage_id for p in pool}
    covered = sum(1 for gid in gold_ids if gid in ids)

    POOL.parent.mkdir(parents=True, exist_ok=True)
    POOL.write_text(
        "".join(json.dumps(p.to_dict(), ensure_ascii=False) + "\n" for p in pool),
        encoding="utf-8",
    )
    print(f"pool: {len(pool)} passages from {len(gold_titles)} articles")
    print(f"gold coverage: {covered}/{len(gold_ids)} eval gold passages present in the pool")
    print(f"wrote {POOL}")


if __name__ == "__main__":
    main()
