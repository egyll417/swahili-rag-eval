from crag.retrieve import pool
from crag.retrieve.pool import Passage

REC = {
    "document_title": "Tanzania",
    "document_plaintext": "Jambo dunia habari",  # 18 ASCII bytes
    "passage_answer_candidates": [
        {"plaintext_start_byte": 0, "plaintext_end_byte": 11},  # "Jambo dunia"
        {"plaintext_start_byte": 12, "plaintext_end_byte": 18},  # "habari"
    ],
}


def test_passage_id():
    assert pool.passage_id("Tanzania", 2) == "Tanzania#2"


def test_article_passages_decodes_candidates():
    assert pool.article_passages(REC) == [
        Passage("Tanzania#0", "Tanzania", 0, "Jambo dunia"),
        Passage("Tanzania#1", "Tanzania", 1, "habari"),
    ]


def test_build_pool_filters_by_title():
    other = {**REC, "document_title": "Kenya"}
    pool_t = pool.build_pool([REC, other], keep_titles={"Tanzania"})
    assert [p.passage_id for p in pool_t] == ["Tanzania#0", "Tanzania#1"]


def test_build_pool_dedups_repeated_article():
    records = [REC, REC, {**REC, "document_title": "Kenya"}]
    both = pool.build_pool(records, keep_titles={"Tanzania", "Kenya"})
    assert {p.title for p in both} == {"Tanzania", "Kenya"}
    assert len(both) == 4  # 2 passages each, Tanzania counted once
