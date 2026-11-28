"""faster-whisper WER/CER over the SD-QA Swahili eval set (ORP_SCOPE.md, Phase 1 step 2).

The orchestration the Google-side `evaluate.py` doesn't cover: fetch each eval recording,
transcribe it with faster-whisper, and score the transcripts with the same `wer_by_condition`
used for Google. It produces the Whisper rows that sit next to Google's.

Runs on IMS or any Linux host with Hugging Face access: faster-whisper's large-v3 weights come
from HF, and the package is Linux-only. Not the Intel Mac, not the HF-blocked cloud container.

Wav source, either way (the CDN path works anywhere; a local checkout avoids ~1,690 downloads):
  --sdqa-dir PATH   read recordings from a local SD-QA checkout
  (default)         fetch each wav from the pinned SD-QA commit on the GitHub raw CDN, cached

Everything is cached: wavs under data/raw, transcripts per variety under data/processed. An
interrupted run resumes; a finished one is never recomputed.

Run (on IMS):
  uv run python -m crag.asr.whisper_wer             # CPU int8, fetch wavs from the CDN
  uv run python -m crag.asr.whisper_wer --gpu       # CUDA float16
  uv run python -m crag.asr.whisper_wer --limit 20  # smoke run on the first 20 questions
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from crag.asr.evaluate import read_items, wer_by_condition
from crag.asr.transcribe import MODEL_SIZE, load_model, transcribe_all, transcribe_file
from crag.data.sdqa import SDQA_SHA, SPLIT, VARIETIES, fetch

SNAPSHOT = Path("data/processed/sdqa_sw_test.jsonl")
RESULT = Path("data/processed/asr_whisper_wer.json")
CACHE_DIR = Path("data/raw/sdqa") / SDQA_SHA


def wav_relpath(variety: str, example_id: int) -> str:
    """Path of one recording inside the SD-QA repo / CDN."""
    return f"{SPLIT}/swa/{variety}/wav_swa/{example_id}.wav"


def wav_paths(
    items: list[dict],
    variety: str,
    sdqa_dir: Path | None,
    get: Callable[[str, Path], Path] = fetch,
) -> dict[int, Path]:
    """{example_id: local wav path} for one variety, from a local checkout or the CDN."""
    paths: dict[int, Path] = {}
    for item in items:
        example_id = item["example_id"]
        relpath = wav_relpath(variety, example_id)
        paths[example_id] = sdqa_dir / relpath if sdqa_dir is not None else get(relpath, CACHE_DIR)
    return paths


def transcribe_variety(
    items: list[dict],
    variety: str,
    model: object,
    sdqa_dir: Path | None,
    get: Callable[[str, Path], Path] = fetch,
    transcriber: Callable[[object, str | Path, str], str] = transcribe_file,
) -> dict[int, str]:
    """Transcribe one variety's recordings, caching to data/processed/whisper_<variety>.json."""
    paths = wav_paths(items, variety, sdqa_dir, get)
    cache_path = Path("data/processed") / f"whisper_{variety}.json"
    return transcribe_all(paths, cache_path=cache_path, model=model, transcriber=transcriber)


def whisper_transcripts(
    whisper: dict[str, dict[int, str]],
) -> Callable[[dict], dict[str, str]]:
    """Per item, {variety: whisper transcript} — the shape wer_by_condition expects."""

    def of(item: dict) -> dict[str, str]:
        example_id = item["example_id"]
        return {
            variety: whisper[variety][example_id]
            for variety in VARIETIES
            if example_id in whisper.get(variety, {})
        }

    return of


def evaluate(
    items: list[dict],
    whisper: dict[str, dict[int, str]],
    model_size: str,
    model_revision: str | None,
    device: str,
    compute_type: str,
) -> dict:
    """WER/CER per variety plus the model provenance, as one result record."""
    conditions = wer_by_condition(items, transcripts_of=whisper_transcripts(whisper))
    return {
        "asr": "whisper",
        "model": model_size,
        "model_revision": model_revision,
        "device": device,
        "compute_type": compute_type,
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="faster-whisper WER/CER over SD-QA Swahili.")
    parser.add_argument(
        "--sdqa-dir", type=Path, default=None,
        help="local SD-QA checkout; default fetches wavs from the pinned CDN",
    )
    parser.add_argument("--gpu", action="store_true", help="CUDA float16 (default: CPU int8)")
    parser.add_argument(
        "--model", default=MODEL_SIZE, help=f"faster-whisper model (default {MODEL_SIZE})"
    )
    parser.add_argument(
        "--model-revision", default=None,
        help="HF model revision to pin (passed to faster-whisper and recorded in the result)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="transcribe only the first N questions (smoke run)"
    )
    args = parser.parse_args()

    device, compute_type = ("cuda", "float16") if args.gpu else ("cpu", "int8")
    items = read_items(SNAPSHOT)
    if args.limit is not None:
        items = items[: args.limit]

    model = load_model(
        args.model, device=device, compute_type=compute_type, revision=args.model_revision
    )
    whisper = {v: transcribe_variety(items, v, model, args.sdqa_dir) for v in VARIETIES}

    result = evaluate(items, whisper, args.model, args.model_revision, device, compute_type)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Whisper {args.model} WER/CER over {len(items)} questions (reference = gold question):\n")
    print(f"  {'condition':16s} {'n':>5}  {'WER':>7}  {'CER':>7}")
    for cond, r in result["conditions"].items():
        print(f"  {cond:16s} {r['n']:>5}  {r['wer']:>7.3f}  {r['cer']:>7.3f}")
    print(f"\nwrote {RESULT}")


if __name__ == "__main__":
    main()
