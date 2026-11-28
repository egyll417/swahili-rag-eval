# P1 finish — Whisper WER glue (spec for Claude Code)

Context: ORP_SCOPE.md Phase 1, step 2. Google WER is done; this is the Whisper half.
**Runs on IMS** (or any Linux host with HF access + ideally a GPU). Not the Intel Mac, not the
cloud container (HF blocked → no large-v3 weights there).

## Goal
faster-whisper WER/CER for {kenya, tanzania}, written to `data/processed/asr_whisper_wer.json`
in the **same schema** as `asr_google_wer.json`, so the two sit side by side. Final table = 4 rows:
{kenya, tanzania} x {Google, Whisper}.

## Reuse — do NOT reimplement
- `crag.asr.transcribe.load_model(size, device, compute_type)` -> model (lazy faster-whisper import).
- `crag.asr.transcribe.transcribe_all(wav_paths: dict[int,Path], cache_path, model, language="sw",
  transcriber=transcribe_file)` -> {example_id: text}. Disk-cached + resumable; `transcriber` is
  injectable for tests.
- `crag.asr.evaluate.wer_by_condition(items, transcripts_of, reference_of=<gold_question>)`
  -> per-condition WER/CER. `read_items(path)` reads the snapshot.
- `crag.data.sdqa.fetch(relpath, cache_dir)` -> local Path, cached, retry/backoff (writes bytes, so
  fine for wav). Constants: `RAW_BASE`, `SDQA_SHA`, `SPLIT="test"`, `VARIETIES=("kenya","tanzania")`.
- Snapshot `data/processed/sdqa_sw_test.jsonl` (845 items): each has `example_id`, `gold_question`,
  `google_transcripts{kenya,tanzania}`, `varieties`.

## New module: `src/crag/asr/whisper_wer.py`, `main()`
1. `items = evaluate.read_items("data/processed/sdqa_sw_test.jsonl")`.
2. For each variety in VARIETIES: `wav_paths = {id: fetch(f"{SPLIT}/swa/{variety}/wav_swa/{id}.wav",
   cache_dir)}` for every eval id. `cache_dir = data/raw/sdqa/<SDQA_SHA>` (same as the loader).
3. Load the model once; `whisper[variety] = transcribe_all(wav_paths,
   cache_path=f"data/processed/whisper_{variety}.json", model=model)`. Reuse the one model across both.
4. `transcripts_of = lambda item: {v: whisper[v][item["example_id"]] for v in VARIETIES
   if item["example_id"] in whisper[v]}`.
5. `results = wer_by_condition(items, transcripts_of)` -> write `asr_whisper_wer.json` (schema
   identical to Google's); print the table.

Model size from `configs/config.yaml` (`asr_model: large-v3`); device/compute_type as args
(default cpu/int8; `--gpu` -> cuda/float16).

## Caching / rules (CLAUDE.md)
- Wavs cached under data/raw (never re-fetched); transcripts cached per variety (resumable).
  `data/` stays gitignored — never commit audio or result files.
- `fetch` already wraps retry/backoff/timeout — keep it. Record the exact model id + HF revision in
  the result file (engineering rule: result files record the exact model).

## Tests `tests/test_whisper_wer.py` — green in CI (no HF, no GPU, no network)
- Monkeypatch `fetch` to return dummy local paths (tmp_path); inject a fake `transcriber` returning
  canned text. No real model, no download.
- Assert: correct wav relpath per variety; second call skips re-transcription (cache); `transcripts_of`
  maps example_id -> text; result-file keys match Google's (n, wer, cer, word_edits, ref_words,
  char_edits, ref_chars).
- Tiny end-to-end: 3 fake items + known fake transcripts -> known WER.

## Run on IMS
`UV_HTTP_TIMEOUT=300 uv sync` (or `--extra gpu` for CUDA), snapshot first
(`uv run python -m crag.data.sdqa`), then `uv run python -m crag.asr.whisper_wer [--gpu]`.

## Decisions to confirm (rejected alt named)
1. New module vs extend `evaluate.py` -> **new module** (keeps the Google path clean;
   `wer_by_condition` is already the shared core).
2. Compute: CPU int8 (simple, but ~1,690 clips = likely hours) vs GPU float16 on IMS (fast, needs the
   `gpu` extra + CUDA) -> **smoke ~20 clips on CPU for correctness, full run on GPU once IMS specs land.**
3. Model reproducibility: bare `large-v3` tag vs a pinned HF revision hash -> **pin the revision**,
   record it in the result file.

Scale: 845 x 2 = 1,690 transcriptions. Cache makes it resumable; budget time accordingly.
