import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Protocol


class SnapshotRecord(Protocol):
    """A record write_snapshot can serialise: dataclass-like, with to_dict() and a lang."""

    lang: str

    def to_dict(self) -> dict: ...


def write_snapshot(records: list[SnapshotRecord], out_dir: str | Path, name: str, meta: dict) -> Path:
    """Write records as JSONL plus a manifest recording where they came from."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in records)
    path = out_dir / f"{name}.jsonl"
    path.write_text(payload, encoding="utf-8")
    manifest = {
        **meta,
        "file": path.name,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "records": len(records),
        "records_per_lang": dict(sorted(Counter(r.lang for r in records).items())),
    }
    manifest_path = out_dir / f"{name}.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path
