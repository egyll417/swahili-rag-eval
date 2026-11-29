from crag.retrieve import distractors as dis
from crag.retrieve.pool import Passage


def test_normalize_title_maps_variants_together():
    forms = ["Mlima_Kilimanjaro", "Mlima Kilimanjaro", "mlima  kilimanjaro ", "MLIMA KILIMANJARO"]
    assert len({dis.normalize_title(f) for f in forms}) == 1


def test_chunk_words_windows():
    text = " ".join(str(i) for i in range(230))  # 230 words
    chunks = dis.chunk_words(text, size=100, min_tail=30)
    assert [len(c.split()) for c in chunks] == [100, 100, 30]  # 30 == min_tail, not merged


def test_chunk_words_merges_short_tail():
    text = " ".join(str(i) for i in range(225))  # 225 words -> tail of 25 < 30
    chunks = dis.chunk_words(text, size=100, min_tail=30)
    assert [len(c.split()) for c in chunks] == [100, 125]


def test_chunk_words_short_article_single_passage():
    assert dis.chunk_words("moja mbili tatu", size=100) == ["moja mbili tatu"]
    assert dis.chunk_words("   ", size=100) == []


def test_article_distractor_passages_ids_stable():
    text = " ".join(str(i) for i in range(150))
    passages = dis.article_distractor_passages("Kenya", text, size=100)
    assert [p.passage_id for p in passages] == ["Kenya#0", "Kenya#1"]
    assert all(isinstance(p, Passage) and p.title == "Kenya" for p in passages)


def test_build_distractors_excludes_gold_titles_and_variants():
    source = [
        ("Tanzania", "moja mbili tatu nne tano"),
        ("Mlima_Kilimanjaro", "sita saba nane tisa kumi"),  # gold under an underscore variant
        ("Kenya", "jambo dunia habari njema leo"),
    ]
    gold = dis.normalized_gold_titles(
        [{"document_title": "Tanzania"}, {"document_title": "Mlima Kilimanjaro"}]
    )
    passages = dis.build_distractors(source, gold)
    assert {p.title for p in passages} == {"Kenya"}


def test_build_distractors_canonical_order_and_dedup():
    source = [
        ("Zebra", "a b c"),
        ("Ndege", "d e f"),
        ("zebra", "g h i"),  # normalises to the same title -> first kept, dedup
        ("Kenya", "j k l"),
    ]
    passages = dis.build_distractors(source, exclude_titles=set())
    assert [p.title for p in passages] == ["Kenya", "Ndege", "Zebra"]  # sorted by normalised title


def test_audit_leaks_flags_gold_duplicate_only():
    gold_passage = "the quick brown fox jumps over the lazy dog again today here now"  # 14 words
    gold_sh = dis.gold_shingle_set([gold_passage])
    leak = Passage("Dup#0", "Dup", 0, "intro words " + gold_passage + " more trailing words")
    clean = Passage("Clean#0", "Clean", 0, "a completely unrelated swahili sentence about mountains")
    kept, leaking = dis.audit_leaks([leak, clean], gold_sh)
    assert [p.passage_id for p in kept] == ["Clean#0"]
    assert [p.passage_id for p in leaking] == ["Dup#0"]


def test_shingles_short_passage_fallback():
    assert dis.shingles("moja mbili tatu") == {"moja mbili tatu"}  # < n words -> whole passage
    assert dis.shingles("moja mbili") == set()  # < MIN_SHINGLE_WORDS -> too generic, skipped
