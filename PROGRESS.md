# Progress

## Current state
- **Scope reset 2026-11-22 (see ORP_SCOPE.md):** collapsed to one monolingual Swahili module. The old
  cross-lingual design, MKQA, AfriQA, English Wikipedia, the LangGraph agent, the reranker and
  BM25/Pyserini are dropped. The MKQA/AfriQA loaders, their tests, the `agent` package and
  `docs/design.md` have been **removed** (recoverable from git history), and `pyproject.toml`/`uv.lock`
  pruned (dropped langgraph + pyserini, sentence-transformers now only transitive via flagembedding;
  added faster-whisper for CPU ASR).
- Status: **P1 (ASR evaluation) is complete.** SD-QA loader + 845-question eval set, WER/CER metrics,
  and the full Whisper vs Google comparison on all 845, run on strauss (GPU). Results in the log below.
  **P2 code is done and tested** (`src/crag/retrieve/`: passage pool, bge-m3 encoder, recall@k scorer,
  runner); only the bge-m3 **encoding run** is pending (needs the GPU host). Repo renamed to
  `swahili-rag-eval` (package stays `crag`); `av` pinned `<14` to fix faster-whisper decode under PyAV 19.
- Next step: run `crag.retrieve.run` on strauss (install the `gpu` extra, encode pool + queries with
  bge-m3, get recall@k). Then P3 (Gemini generation + LLM judge).

## Milestones (reset 2026-11-22)
- [x] P1 — loader, Google WER, Whisper WER all **done** on 845 questions (Whisper run on strauss GPU). WER/CER by variety × system. Results in the log.
- [~] P2 — pool + bge-m3 retrieval **done**; **all 5 conditions measured** on strauss (text R@5 0.825; speech 0.53-0.64 R@5, Whisper > Google despite higher WER). **Nested pool sizes / full-Wikipedia pool pending**, then P3.
- [ ] P3 (Jan) — Gemini generation; LLM judge; per-question failure attribution.
- [ ] P4 (Feb–Apr) — ~200 hand labels; judge agreement (Cohen's kappa); final analysis; report + talk.

## IMS server checklist
To confirm with IMS before the first GPU install (still waiting on server specs):
- [ ] GPU model and VRAM
- [ ] NVIDIA driver ≥ 580: the `gpu` extra locks torch 2.14.1+cu130 (a CUDA 13.0 build); on an older
      driver torch still imports but `torch.cuda.is_available()` is False
- [ ] Python 3.12+
      <!-- Java 21 / pyserini line dropped on the 2026-11-22 scope reset: BM25/Pyserini is cut. -->
- [ ] Job scheduler
- [ ] Storage: home-directory quota vs the ~6.3 GB `.venv` from `uv sync --extra gpu` (about 3 GB of
      CUDA wheels), plus model weights and indexes
- [ ] Internet on compute nodes (PyPI, Hugging Face Hub)
- [ ] Docker or Apptainer
- [ ] Install with `UV_HTTP_TIMEOUT=300 uv sync --extra gpu`: uv's default 30 s timeout failed on a large
      wheel download over a slow link

**Login (from the IMS student Linux intro, read 2026-11-28):** `ssh gyllet@phoenix.ims.uni-stuttgart.de`
(student CPU server, 40 CPUs; alternatives `nandu`, `kiwi` — "nandu" is the "nando" Elliott heard). First
login forces a password change. Check the home quota with `quota`; the intro's example home quota is
~4 GB, well under the ~6.3 GB gpu `.venv`, so put the env + weights in scratch/project space, not `$HOME`.
The intro covers only the CPU student servers; the GPU side is in the separate doc below.

**GPU access (from the "Python env for GPUs on IMS" doc, read 2026-11-28) — answers most of the checklist:**
- GPU servers for students: `kiwi` (4× GTX Titan Xp, ~12 GB each) and `strauss` (9× RTX 2080Ti, ~11 GB
  each). So `kiwi` is a GPU box, not CPU-only as the intro implied. VRAM is plenty for bge-m3 and Whisper.
- **No scheduler.** SSH in, pick a free GPU with `nvidia-smi` (lowest memory-use id), run with
  `CUDA_VISIBLE_DEVICES=<id> python ...`. Shared/cooperative — etiquette, not a queue.
- Storage fix for the small `$HOME` quota: install envs + weights + data under
  `/mount/studenten-temp1/users/<user>` (scratch) — but it **wipes at the start of each month**, so keep
  a `requirements.txt`, let the loader/caches regenerate, and copy result files to `$HOME`/git first.
- Env: plain `venv` or miniconda + pip. pip installs freely → nodes have open internet, so **Hugging Face
  is very likely reachable** (implied, not stated — confirm on first login).
- **Torch/CUDA — RESOLVED.** strauss runs driver **615** (CUDA 13.4 capable) on RTX 2080 Ti (Turing), so
  the locked torch 2.14.1+cu130 works as-is — no repin. (Confirmed via `nvidia-smi` on strauss.) Whisper
  GPU via faster-whisper/CTranslate2 also needs the CUDA 12 runtime libs (`nvidia-cublas-cu12`,
  `nvidia-cudnn-cu12`) on `LD_LIBRARY_PATH` — done on strauss. Home quota is 4 GB soft / 6 GB hard, so the
  env + weights + data live in scratch `/mount/studenten-temp1/users/gyllet` (wipes monthly).

## Log
### 2026-11-29 — P2: full 5-condition retrieval (the P1->P2 payoff)
- **bge-m3 dense retrieval over all 5 conditions on strauss** (GPU), 845 questions, 8,146-passage pool
  (`retrieval_recall.json`). recall@k:

  | condition | R@1 | R@5 | R@10 | R@20 | R@100 |
  |---|---|---|---|---|---|
  | text | 0.567 | 0.825 | 0.873 | 0.905 | 0.964 |
  | whisper-kenya | 0.432 | 0.641 | 0.705 | 0.768 | 0.882 |
  | whisper-tanzania | 0.373 | 0.598 | 0.666 | 0.721 | 0.830 |
  | google-kenya | 0.383 | 0.574 | 0.641 | 0.695 | 0.824 |
  | google-tanzania | 0.337 | 0.530 | 0.599 | 0.650 | 0.766 |

  Findings: (1) **ASR costs retrieval a lot** - R@5 falls from 0.825 (text) to 0.53-0.64 (speech);
  retrieval becomes a real bottleneck once ASR is in the loop. (2) The **dialect gap carries through** -
  Kenya > Tanzania in every speech pairing, matching the WER gap. (3) **Whisper beats Google for
  retrieval (+~7 pts R@5, both dialects) despite Google's lower WER** - Whisper's errors are word-boundary
  splits (low CER, which dense retrieval tolerates) while Google's are more character-level (higher CER).
  So **WER mispredicts downstream usefulness**; the lower-WER system makes the worse queries. Caveat:
  small pool (gold articles only) so absolute numbers are upper bounds, but the comparisons hold.
- Next: nested pool sizes (bigger/harder pool), then P3 (Gemini generation + LLM judge).

### 2026-11-28 (late) — P1 complete (Whisper run on strauss) + P2 retrieval code + rename
- **P1 done.** faster-whisper large-v3 over all 845×2 recordings on strauss (GPU 2080 Ti). Results vs
  Google (`asr_whisper_wer.json`, `asr_google_wer.json`), reference = gold written question:

  | system | variety | WER | CER |
  |---|---|---|---|
  | Google | kenya | 0.330 | 0.182 |
  | Google | tanzania | 0.408 | 0.238 |
  | Whisper | kenya | 0.393 | 0.088 |
  | Whisper | tanzania | 0.477 | 0.117 |

  Findings: (1) a steady ~8-point Kenya < Tanzania dialect gap on **both** systems — robust. (2) WER and
  CER disagree on Whisper vs Google: Google has lower WER, Whisper much lower CER. Normalisation is clean
  (NFKC, lowercase, punctuation stripped), so the gap is real, not an artifact: Whisper's errors are
  mostly word-boundary segmentation and phonetic spelling of names (`ni nini`→`ninini`,
  `Sokrates`→`Socrates`), which WER over-penalises for an agglutinative language. Report both metrics;
  don't crown a WER winner.
- **env fixes:** PyAV 19 dropped the `metadata_errors` arg faster-whisper 1.2.1 uses → pinned `av<14`
  (13.1.0). Whisper GPU needed `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` on `LD_LIBRARY_PATH`.
- **rename:** repo → `swahili-rag-eval` (package stays `crag`); README/CLAUDE/pyproject/About updated;
  `main` force-updated to the monolingual branch.
- **P2 code — done + tested (36 tests green):** `src/crag/retrieve/` — `pool.py` (TyDi passage candidates
  as retrieval units, exact gold id `title#index`; pool v1 = 8,146 passages from 489 gold articles,
  650/650 eval gold passages covered), `encode.py` (bge-m3 dense, disk-cached, lazy FlagEmbedding),
  `recall.py` (cosine ranking + recall@k), `run.py` (GPU runner). Pre-flight on real data: 0 gold ids
  missing. Rejected re-chunking to 100-word windows (fuzzy gold); TyDi passages keep gold exact.
- Next: run `crag.retrieve.run` on strauss for the first recall@k numbers.

### 2026-11-28 — Whisper WER harness + repo cleanup (Phase 1 step 2, code only)
- Done: `src/crag/asr/whisper_wer.py` + `tests/test_whisper_wer.py` — the Whisper-side orchestration.
  Per variety it builds `{example_id: wav}` from a local SD-QA checkout (`--sdqa-dir`) or the pinned raw
  CDN (reusing `sdqa.fetch`, cached), transcribes once via `transcribe_all` (cached, resumable), scores
  with `evaluate.wer_by_condition`, and writes `data/processed/asr_whisper_wer.json`
  (`{asr, model, model_revision, device, compute_type, conditions}`). Flags: `--gpu` (cuda/float16;
  default cpu/int8), `--model`, `--model-revision`, `--limit N` (smoke).
- Done: `transcribe.load_model` gained a `revision` arg, passed to faster-whisper's `WhisperModel` (which
  supports it), so the HF model commit can be pinned. Rejected: recording the revision without enforcing.
- Cleanup: removed dead cross-lingual leftovers — `io.read_snapshot` (no callers) and
  `src/crag/data/schema.py` (`Question`, used only by io). `write_snapshot` now types its arg as a small
  `SnapshotRecord` Protocol (`to_dict()` + `lang`); `SDQAItem` already satisfies it, loader unchanged.
  Rejected: importing `SDQAItem` into `io` (would invert the data → io layering).
- Verified: `ruff check` clean; `pytest` 26 passed (was 20; +6). The Whisper run itself is not exercised
  (needs HF weights) — only the orchestration, via an injected transcriber. No new metric numbers.
### 2026-11-24 — ASR metrics + Google WER (Phase 1, step 2 part 1); repo tidy
- Done: `src/crag/asr/` — `metrics.py` (WER/CER: own Levenshtein + normalisation, dep-free; rejected
  jiwer to keep Swahili normalisation explicit), `transcribe.py` (faster-whisper wrapper, lazy import,
  disk-cached, model injected for testing), `evaluate.py` (WER/CER by condition over the snapshot,
  writes a result file). Tests in `tests/test_asr.py`.
- Result (Google ASR vs the gold written question = the read reference, over the 845 eval questions,
  micro-averaged; `data/processed/asr_google_wer.json`, not committed):
  **kenya WER 0.330 / CER 0.182; tanzania WER 0.408 / CER 0.238.** Tanzanian speech is ~8 WER points
  harder for Google — a real Kenya/Tanzania gap, to re-check once Whisper lands.
- Finding: SD-QA's two Google locales (sw-KE, sw-TZ) are **identical for Swahili** (845/845 per variety,
  0 disagreements), so the loader now stores one Google transcript per variety, not four. The 5 scope
  conditions hold: text + {kenya, tanzania} × {Whisper, Google}.
- Blocked here: faster-whisper transcription — its large-v3 weights download from HF (blocked in this
  container) and it is Linux-only (no Intel-macOS wheel). Runs on IMS / a Linux host with HF access.
- Repo tidy: removed the empty placeholder packages `src/crag/{eval,generate,ingest,retrieve}/`
  (recreated when real code lands); kept `data/`, added `asr/`. Smoke test now covers `asr`, `data`.
- Verified: `ruff check` clean; `pytest` 20 passed (2 smoke + 9 sdqa + 9 asr).

### 2026-11-24 — SD-QA Swahili loader (Phase 1, step 1)
- Done: `src/crag/data/sdqa.py` + `tests/test_sdqa.py`. Fetches the Swahili `test` split from GitHub
  (ffaisal93/SD-QA) at a pinned commit (`c49e9eb`) via the raw CDN — HF is blocked in this container but
  SD-QA's data is committed in the repo, so no HF needed. Files cached under `data/raw/sdqa/<sha>/`.
- Design: the per-dialect `*-ASR*.jsonl.gz` are TyDi *primary-task* format. Gold passage/answer are
  reconstructed from `annotations` (plurality passage index; minimal-answer byte spans into
  `document_plaintext`, UTF-8 byte-indexed). Gold *written* question comes from `swahili.test.csv`
  (`swahili-gold`); the jsonl `question_text` is the Google ASR transcript. Eval set = answerable (has a
  gold passage) AND recorded in both varieties. New `SDQAItem` record (gold Q/A/passage + the 4 Google
  transcripts per condition); reuses `io.write_snapshot`. `wav_swa/` audio is committed but not fetched
  here (needed only for the faster-whisper WER step).
- Real counts (pinned `c49e9eb`, not committed — `data/` is gitignored):
  total test questions 2383; recorded in both varieties 2322; answerable 861; **eval set 845**
  (776 with a minimal answer, 69 passage-only incl. yes/no); gold-question join clean (0 missing).
  Recordings per condition: kenya-sw-{KE,TZ} 2375, tanzania-sw-{KE,TZ} 2330.
  Google ASR ran at both locales (sw-KE, sw-TZ) per variety → 4 transcript conditions.
- Split note: SD-QA `test` = TyDi *dev* (no spoken training data).
- Verified: `ruff check` clean; `pytest` 13 passed (5 smoke + 8 sdqa); live `main()` wrote
  `data/processed/sdqa_sw_test.jsonl` (845 records) + manifest.
- Rebuild: `SSL_CERT_FILE=/root/.ccr/ca-bundle.crt uv run python -m crag.data.sdqa` (cloud; drop the env
  var off-proxy). Next: CPU ASR (faster-whisper).

### 2026-11-22 — scope reset to monolingual Swahili (SD-QA)
- Why: the old design asked AfriQA Swahili questions over English Wikipedia with SD-QA audio, but SD-QA
  records **TyDi-QA** questions, not AfriQA's — the question sets are disjoint, so AfriQA questions had no
  recordings and the speech path was not runnable. Rebuilding entirely on SD-QA aligns text and speech on
  the same questions; TyDi Swahili answers are grounded in Swahili Wikipedia, so the KB is Swahili.
- Done: wrote ORP_SCOPE.md (source of truth); rewrote CLAUDE.md, README.md and `configs/config.yaml`,
  and reset the Current state / Milestones above, to the single-module scope.
- Out of scope now (recoverable from git history): MKQA, AfriQA, English Wikipedia, cross-lingual/
  translation routing, LangGraph agent, reranker, BM25/Pyserini, Qdrant server, FastAPI + docker.
- Done in the reset: deleted `src/crag/data/{mkqa,afriqa}.py` + their tests, `configs/mkqa_sample_ids.txt`,
  the empty `src/crag/agent/` package (dropped from the smoke test), and `docs/design.md`; pruned
  `pyproject.toml`/`uv.lock` (dropped langgraph + pyserini + the direct sentence-transformers dep; added
  faster-whisper). `src/crag/data/{io,schema}.py` kept — reused by the SD-QA loader.
- Verified: `ruff check` clean, `pytest` 5 passed (subpackage import smoke test).
- Next: SD-QA Swahili loader (Phase 1, step 1), then CPU ASR (step 2). Note: huggingface.co was blocked
  in this cloud container on 2026-10-04 — confirm SD-QA download access before building the loader.

### 2026-10-03
- Done: added CLAUDE.md and PROGRESS.md; set scope (en/de/fr/sw queries, English knowledge base); vector store set to Qdrant
- Done: configs/config.yaml aligned with the stack (vector_store: qdrant, languages: en/de/fr/sw)
- Done: migrated requirements.txt to uv (pyproject.toml, uv.lock, Python 3.12 pinned in .python-version)
  - core (local, Intel Mac): datasets, google-genai, langgraph, python-dotenv, qdrant-client
  - `gpu` extra, Linux only: torch, sentence-transformers, pyserini (`uv sync --extra gpu`)
  - `dev` group: ruff, pytest; import smoke tests for the crag subpackages
  - dropped lancedb and ragas (ragas 0.4.3 fails to import against langchain-community 0.4.2)
- Decision: no ragas; the LLM judge will be our own implementation
- Decision: requires Python >=3.12, so the lock holds a single pyserini version (2.4.0)
- Results: none yet (no eval scripts exist)
- Blockers: waiting on IMS server specs (GPU/VRAM, scheduler, storage, Java, internet on nodes, Docker/Apptainer);
  servers now also need Python 3.12+, and the `gpu` extra is locked but has never been installed
- Done: added FlagEmbedding to the `gpu` extra. The bge-m3 model card and FlagEmbedding docs give sparse
  (lexical weights) output only via BGEM3FlagModel; sentence-transformers covers dense only.
  To verify on the first GPU install.
- Done: .gitignore covers /data/, /cache/ and /indexes/
- Decision: the Gemini model id is settled in v0.2 when the API is wired up; from then on every result file
  records the exact model id
- Finding: apple/mkqa and masakhane/afriqa are script-based Hub repos, which datasets 5.x refuses to load;
  both load from the `refs/convert/parquet` revision (MKQA: 10,000 rows; AfriQA swa: 415 train / 417 dev / 302 test)
- Done: `Question` record, JSONL snapshot writer with manifest, and MKQA loader (`src/crag/data/`)
  - eligible answer types: entity, short_phrase, date, number, number_with_unit; 6,619 of 10,000 questions eligible
  - uniform seeded sample of 500 (seed 0), three records per question (en/de/fr) with a shared parallel id
  - sample by answer type: entity 326, date 72, number 39, number_with_unit 34, short_phrase 29
- Done: `configs/mkqa_sample_ids.txt` holds the 500 sampled example ids. The loader does not read it yet.
- Done: docs/design.md records the data, abstention and judge decisions
- In progress: AfriQA loader (`src/crag/data/afriqa.py`), Swahili test split, two records per question
  (sw original and en human translation) with position-based ids
  - 300 of 302 rows convert; rows 75 and 290 have answer strings that `ast.literal_eval` rejects
    (unescaped apostrophes), and `recover_answers` is still a `TODO(human)` stub, so the build stops there
- Results: no evaluation results yet. Test suite: 28 passed; `ruff check` clean.
- Blockers: unchanged (IMS server specs; Python 3.12+ on the servers; `gpu` extra never installed)
- Next, in this order:
  1. Implement the approved ids-file proposal for MKQA: `build_mkqa_questions` reads
     `configs/mkqa_sample_ids.txt`, selects exactly those rows from the pinned revision in file order, and
     fails if the file has duplicates, an id is missing from the dataset, or a listed question is no longer
     eligible. `select_parallel_sample` stays only to regenerate the file behind an explicit command. The
     manifest records the file's checksum alongside the seed. Tests: the tracked file has 500 unique ids;
     building from a fixture id list selects the right rows; a missing id raises.
  2. Elliott writes `recover_answers` (the `TODO(human)` in `src/crag/data/afriqa.py`): recover only a
     single-answer `['...']` wrapper, and raise `ValueError` if the inside looks like several answers.
     Claude then adds tests for it.
  3. Add a drop-row hook to the AfriQA loader with this exclusion rule, consistent with MKQA's long_answer
     exclusion: drop the whole question (both sw and en records) if its English gold answer is longer than
     10 words (11 or more, counted by splitting on whitespace). Report how many questions that removes and
     list the excluded ids with reasons in the manifest.
     Then show Elliott the excluded questions (id, question, English gold answer, word count) to check.
     A probe on 2026-10-03 expects 8: rows 20, 47, 123, 190, 199, 258, 285 and 290 of the test split.
  4. Then: build both snapshots, and start on the passage pool.

### 2026-10-04
- Done: first install of the `gpu` extra, in a CPU-only Claude Code cloud container (no GPU). It installs
  from the existing lock (`uv.lock` unchanged) and all four packages import: torch 2.14.1+cu130,
  sentence-transformers 6.1.0, FlagEmbedding 1.4.2 (`BGEM3FlagModel`, `FlagReranker`), pyserini 2.4.0
  (`LuceneSearcher`, `LuceneIndexer`; the JVM starts)
  - the first attempt failed on uv's default 30 s HTTP timeout; `UV_HTTP_TIMEOUT=300` fixed it
    (~25 min at ~3.6 MB/s); `.venv` is 6.3 GB
- Blocked: the bge-m3 sparse check with real weights. The cloud environment's network policy denies
  huggingface.co.
- Done: checked the sparse code path offline with a tiny random XLM-R checkpoint laid out like bge-m3
  (`colbert_linear.pt`, `sparse_linear.pt`). Under transformers 5.18, `encode(..., return_sparse=True)`
  returns `lexical_weights` (one token id → weight dict per sentence), and `convert_id_to_token` and
  `compute_lexical_matching_score` work. The weights are random, so this says nothing about bge-m3's real
  lexical weights or about loading its checkpoint.
- Finding: FlagEmbedding's own `snapshot_download` does not exclude the repo's `onnx/` export. Pre-download
  bge-m3 with `ignore_patterns=["onnx/*"]` and pass the local path.
- Done: merged PR #1 (the IMS server checklist and the entries above)
- Done: items 1 to 3 of the 2026-10-03 "Next" list, and the snapshot half of item 4
  - `recover_answers` (written by Elliott) recovers only a single-answer `['...']` wrapper and raises
    otherwise; it recovers all three unparseable strings in the test split (row 75 sw and en, row 290 en)
  - the MKQA loader builds from `configs/mkqa_sample_ids.txt`; sampling only runs behind
    `python -m crag.data.mkqa --resample`, which reproduces the tracked file byte for byte with seed 0
  - the AfriQA loader drops a question (both records) when its English gold answer is longer than 10 words:
    8 of 302 removed, rows 20, 47, 123, 190, 199, 258, 285 and 290, as the 2026-10-03 probe expected
- Done: built both snapshots under `data/processed/` (not committed; rebuild with
  `uv run python -m crag.data.mkqa` and `uv run python -m crag.data.afriqa`)
  - `mkqa.jsonl`: 1,500 records, 500 each for en/de/fr; by answer type entity 326, date 72, number 39,
    number_with_unit 34, short_phrase 29; sha256 `a54b37d8e7332bc0905f1674840f45a8f9b714dc15c0f32757143e1be0d7bc5b`
  - `afriqa_sw.jsonl`: 588 records, 294 each for sw and en; sha256
    `0b9b7fa964043fc1e68b299802f3d83157dd603295c63cd7bd5033d1476da20c`
- Results: no evaluation results yet. Test suite: 42 passed; `ruff check` clean.
- Blockers: IMS server specs (see IMS server checklist); no Hugging Face access from the cloud container
- Next:
  1. Passage pool: decide the source and where it is stored, then build it
  2. BM25 and dense recall@k for en/de/fr/sw on the two snapshots
  3. The real bge-m3 sparse check (two sentences, `return_sparse=True`) once Hugging Face is reachable from
     a machine with the `gpu` extra, in the cloud container or on the first IMS node

## Open questions for chat review
- (add anything you want to discuss in the Claude chat here)
- SD-QA access + format: exact source (HF repo / GitHub release), the field names linking a clip to its
  TyDi question + gold answer/passage, and whether the cloud container can download it (huggingface.co was
  blocked here on 2026-10-04). Confirm the real eval-set count (questions with a gold passage AND
  recordings in both varieties) — do not reuse the old AfriQA numbers.
- Swahili Wikipedia passage pool: dump/source and how distractors are sampled (Phase 2).

<!-- Resolved by the 2026-11-22 reset: the old AfriQA/English-Wikipedia passage-pool question (the 18.9 GB
masakhane/afriqa_wiki_en_fr_100 corpus) is moot — the KB is now Swahili Wikipedia. -->

