# swahili-rag-eval

[![CI](https://github.com/egyll417/swahili-rag-eval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/egyll417/swahili-rag-eval/actions/workflows/ci.yml)

Evaluation of a Swahili question-answering pipeline. Questions arrive as text or as speech through ASR, and get answered over a Swahili Wikipedia passage pool. The project measures where the pipeline loses answers across the ASR, retrieval, and generation stages, how much the Kenya/Tanzania dialect gap costs, and whether an LLM judge can be trusted in a low-resource language. Built as an Optional Research Module at IMS, University of Stuttgart.

Evaluated on SD-QA Swahili: 845 questions that have a TyDi gold passage and read recordings in both the Kenyan and Tanzanian varieties.

## ASR results

WER and CER against the read reference, over all 845 questions.

| System | Variety | WER | CER |
|---|---|---|---|
| Google | Kenya | 0.330 | 0.182 |
| Google | Tanzania | 0.408 | 0.238 |
| Whisper large-v3 | Kenya | 0.393 | 0.088 |
| Whisper large-v3 | Tanzania | 0.477 | 0.117 |

The Kenya/Tanzania gap is about 8 WER points on both systems, so it comes from the speech, not from one model. WER and CER also disagree on which system wins: Google has the lower WER, Whisper the much lower CER. Normalisation is NFKC, lowercased, punctuation stripped, so the gap is real rather than a formatting artifact. Whisper's errors are mostly word-boundary splits and phonetic spellings of names (`ni nini` becomes `ninini`), which WER over-penalises for an agglutinative language. Both metrics belong in the report.

## Retrieval results

Answer recall@k with bge-m3 dense retrieval over an 8,146-passage pool, same 845 questions.

| Condition | R@1 | R@5 | R@10 | R@20 | R@100 |
|---|---|---|---|---|---|
| Text | 0.567 | 0.825 | 0.873 | 0.905 | 0.964 |
| Whisper, Kenya | 0.432 | 0.641 | 0.705 | 0.768 | 0.882 |
| Whisper, Tanzania | 0.373 | 0.598 | 0.666 | 0.721 | 0.830 |
| Google, Kenya | 0.383 | 0.574 | 0.641 | 0.695 | 0.824 |
| Google, Tanzania | 0.337 | 0.530 | 0.599 | 0.650 | 0.766 |

1. ASR is expensive for retrieval. R@5 drops from 0.825 on text to 0.53 to 0.64 once a question passes through ASR, so retrieval becomes a real bottleneck in the speech path.
2. The dialect gap carries through. Kenya beats Tanzania in every speech pairing, matching the WER gap.
3. Whisper beats Google for retrieval by about 7 points of R@5 in both dialects, even though Google has the lower WER. Whisper's word-boundary errors keep CER low and dense retrieval tolerates them, while Google's errors are more character-level. The lower-WER system produces the worse queries, so WER mispredicts how useful an ASR system is downstream.

Caveat: this pool is the gold articles and their passages, so the absolute recall numbers are upper bounds. The comparisons across conditions are what the design is built to support, and those hold.

## Pipeline

Spoken question goes to ASR (faster-whisper large-v3, or the Google transcripts shipped with SD-QA), then dense retrieval (bge-m3, top 5), then generation (Gemini), then evaluation. Text questions enter at the retrieval stage.

Five conditions: Swahili text, plus Swahili speech for Kenya and Tanzania, each transcribed by Whisper and by Google.

## Status

- [x] ASR evaluation: WER/CER by variety and system across all 845 questions.
- [x] Retrieval evaluation: recall@k for all five conditions.
- [ ] Generation with Gemini, plus an LLM judge validated against 100+ human labels (Cohen's kappa).
- [ ] Per-question failure attribution: whether an answer is lost at ASR, retrieval, or generation.

## Data

SD-QA (Swahili) packages TyDi-QA questions, gold answers, and gold passages from Swahili Wikipedia, together with Kenyan and Tanzanian read speech at 16 kHz and Google ASR transcripts. The eval set is the Swahili test questions that have a gold passage and recordings in both varieties (845 of them).

## Reproduce

The project uses `uv`. Install and run the test suite:

```bash
uv sync
uv run pytest -q
```

Build the SD-QA eval set, then run each evaluation stage:

```bash
uv run python -m crag.data.sdqa            # build the 845-question eval set
uv run python -m crag.asr.evaluate         # Google WER/CER
uv run python -m crag.asr.whisper_wer --gpu  # Whisper WER/CER (CUDA host)
uv run python -m crag.retrieve.run --gpu   # bge-m3 encoding + recall@k (CUDA host)
```

Result files land in `data/processed/` (gitignored). The Whisper and bge-m3 steps need a CUDA host; everything else runs on CPU. Model ids and paths live in `configs/config.yaml`.

## Layout

```
src/crag/
  data/      SD-QA loader, snapshot IO
  asr/       WER/CER metrics, faster-whisper wrapper, Google + Whisper evaluation
  retrieve/  passage pool, bge-m3 encoder, recall@k scorer, runner
tests/       36 tests over the data, ASR, and retrieval code
```
