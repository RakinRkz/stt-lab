"""Moonshine Voice (Moonshine AI / Useful Sensors) on ONNX Runtime, CPU only.
Package: `moonshine-voice` (import name `moonshine_voice`). Models download to a local
cache on first use (override with MOONSHINE_VOICE_CACHE).

Variants (English): tiny, base (non-streaming); tiny-streaming, small-streaming,
medium-streaming. The library's own default for English is medium-streaming.

Facts this adapter relies on (verified against moonshine-voice 0.1.6 on Windows x64):
  * Transcriber(model_path, arch, options={"word_timestamps": "true"})
  * transcribe_without_streaming(list_of_floats, sample_rate) -> Transcript (.lines[].text/.words)
  * streaming = start() / add_audio() / stop() with event callbacks; there is no thread-count option
    (use CPU affinity from the worker to limit cores)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..audio import SAMPLE_RATE
from ..types import StreamUpdate, Transcription, Word
from .base import Engine

VARIANTS = ["tiny-streaming", "small-streaming", "medium-streaming", "tiny", "base"]


class MoonshineEngine(Engine):
    def __init__(self, variant: str = "tiny-streaming", **kw):
        super().__init__(**kw)
        if variant not in VARIANTS:
            raise ValueError(f"unknown Moonshine variant {variant!r}; choose from {VARIANTS}")
        self.variant = variant
        self.spec = f"moonshine:{variant}"
        self.label = f"Moonshine {variant}"
        self._tr = None
        self._path: Path | None = None
        self._silence = [0.0] * SAMPLE_RATE

    def load(self) -> None:
        import moonshine_voice as mv

        arch = getattr(mv.ModelArch, self.variant.upper().replace("-", "_"))
        path, arch = mv.get_model_for_language(self.language, arch, include_word_timestamps=self.word_timestamps)
        self._path = Path(path)
        options = {"word_timestamps": "true"} if self.word_timestamps else {}
        self._tr = mv.Transcriber(path, arch, options=options)

    def transcribe(self, samples: np.ndarray) -> Transcription:
        audio = samples.tolist()  # the binding wants a list of floats; keep that conversion out of the timer
        if self.variant.endswith("streaming"):
            # Gotcha (measured): streaming models keep audio context between transcribe_without_streaming()
            # calls, so the call after a clip that was cut mid-speech can start with a stray word
            # ("Okay", "Yeah"). start()/stop() does not clear it; one second of silence does. Do it
            # outside the timed region so every call starts from a clean state.
            self._tr.transcribe_without_streaming(self._silence, SAMPLE_RATE)
        t0 = time.perf_counter()
        tx = self._tr.transcribe_without_streaming(audio, SAMPLE_RATE)
        wall = time.perf_counter() - t0
        words = [Word(w.word, float(w.start), float(w.end), float(w.confidence))
                 for line in tx.lines for w in (line.words or [])]
        text = " ".join(line.text.strip() for line in tx.lines if line.text.strip())
        return Transcription(text=text, words=words, language=self.language, wall_s=wall,
                             meta={"lines": len(tx.lines)})

    def stream(self, chunks: Iterable[np.ndarray]) -> Iterator[StreamUpdate]:
        from moonshine_voice.transcriber import LineCompleted

        done: list[str] = []
        current = {"text": ""}

        def on_event(event) -> None:
            text = event.line.text.strip()
            if isinstance(event, LineCompleted):
                if text:
                    done.append(text)
                current["text"] = ""
            else:
                current["text"] = text

        self._tr.add_listener(on_event)
        self._tr.start()
        fed = 0.0
        try:
            for chunk in chunks:
                self._tr.add_audio(chunk.tolist(), SAMPLE_RATE)
                fed += len(chunk) / SAMPLE_RATE
                yield StreamUpdate(audio_s=fed, committed=" ".join(done), pending=current["text"])
            self._tr.stop()  # flushes the active line -> LineCompleted
            yield StreamUpdate(audio_s=fed, committed=" ".join(done), pending="", final=True)
        finally:
            self._tr.remove_listener(on_event)

    def model_size_mb(self) -> float | None:
        if not self._path:
            return None
        # exclude the optional attention decoder that only exists for word timestamps
        files = [f for f in self._path.rglob("*") if f.is_file() and "with_attention" not in f.name]
        return sum(f.stat().st_size for f in files) / 1e6

    def close(self) -> None:
        if self._tr is not None:
            self._tr.close()
            self._tr = None
