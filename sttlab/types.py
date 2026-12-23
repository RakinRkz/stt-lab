"""Engine-neutral result types, so Whistle and Moonshine look identical to callers."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    word: str
    start: float                    # seconds from the start of the clip
    end: float
    confidence: float | None = None  # Whistle: probability, Moonshine: confidence


@dataclass
class Transcription:
    text: str
    words: list[Word]
    language: str | None
    wall_s: float                   # wall-clock time of the transcribe call only
    meta: dict = field(default_factory=dict)  # engine-reported extras (ttft_ms, decode_tps, ...)


@dataclass
class StreamUpdate:
    """One step of a live transcription.

    `committed` is final text that will never change; `pending` is the engine's
    current guess for the tail, which may still be revised.
    """
    audio_s: float                  # seconds of audio fed so far
    committed: str
    pending: str
    final: bool = False

    @property
    def partial(self) -> str:
        return f"{self.committed} {self.pending}".strip()
