"""Sample discovery. A sample is an audio file, optionally with a same-named .txt
containing the reference transcript (enables WER/CER)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm"}
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "samples"


@dataclass
class Sample:
    name: str
    path: Path
    reference: str | None


def discover(root: str | Path = DEFAULT_DIR) -> list[Sample]:
    root = Path(root)
    out = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in AUDIO_EXTS and p.is_file():
            ref_file = p.with_suffix(".txt")
            ref = ref_file.read_text(encoding="utf-8").strip() if ref_file.exists() else None
            out.append(Sample(name=str(p.relative_to(root)).replace("\\", "/"), path=p, reference=ref or None))
    return out
