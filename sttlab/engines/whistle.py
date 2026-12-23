"""Whistle (Cactus Compute) - 16.9 MB model on the Cactus engine.
Package: `cactus-compute` (import name `cactus`). Weights + engine are fetched from
Hugging Face on first use and cached under ~/.cache/cactus.

Facts this adapter relies on (verified against cactus-compute 4.1.0 on Windows x64):
  * cactus.transcribe(samples|wav_path, language, keywords, word_timestamps) -> dict
  * one pass handles <=30 s; longer audio is windowed internally
  * cactus.set_threads(n) only works BEFORE the engine is first used in a process
  * cactus.stream(chunks) re-transcribes the buffered audio on every chunk and yields the
    *newly committed* words (`text`) plus the unconfirmed tail (`pending`)
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..audio import SAMPLE_RATE
from ..types import StreamUpdate, Transcription, Word
from .base import Engine


class WhistleEngine(Engine):
    spec = "whistle"
    label = "Whistle (Cactus)"

    def __init__(self, *, keywords: list[str] | None = None, **kw):
        super().__init__(**kw)
        self.keywords = keywords

    def load(self) -> None:
        import cactus

        if self.threads:
            cactus.set_threads(self.threads)
        # The engine and weights load lazily on the first call; force it now so load time is honest.
        cactus.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), language=self.language)

    def transcribe(self, samples: np.ndarray) -> Transcription:
        import cactus

        t0 = time.perf_counter()
        r = cactus.transcribe(samples, language=self.language, keywords=self.keywords,
                              word_timestamps=self.word_timestamps)
        wall = time.perf_counter() - t0
        words = [Word(w["word"], float(w["start"]), float(w["end"]), w.get("probability"))
                 for w in r.get("words", [])]
        return Transcription(text=r["text"].strip(), words=words, language=r.get("language") or None,
                             wall_s=wall, meta={"ttft_ms": r.get("ttft_ms"), "decode_tps": r.get("decode_tps")})

    def stream(self, chunks: Iterable[np.ndarray]) -> Iterator[StreamUpdate]:
        import cactus

        committed: list[str] = []
        exhausted = False

        def source() -> Iterator[np.ndarray]:
            nonlocal exhausted
            yield from chunks
            exhausted = True  # cactus.stream then emits one more step for the unconfirmed tail

        for step in cactus.stream(source(), language=self.language, keywords=self.keywords):
            if step["text"]:
                committed.append(step["text"].strip())
            yield StreamUpdate(audio_s=float(step["received"]), committed=" ".join(committed),
                               pending=(step["pending"] or "").strip(), final=exhausted)

    def model_size_mb(self) -> float | None:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cactus" / "models" / "whistle"
        files = list(root.glob("*/whistle.cact"))
        return files[0].stat().st_size / 1e6 if files else None
