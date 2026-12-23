"""The one interface the bench, CLI and playground all talk to."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Iterator

import numpy as np

from ..types import StreamUpdate, Transcription


class Engine(ABC):
    spec: str    # registry key, e.g. "whistle" or "moonshine:tiny-streaming"
    label: str   # human-readable name

    def __init__(self, *, language: str = "en", threads: int | None = None, word_timestamps: bool = True):
        self.language = language
        self.threads = threads
        self.word_timestamps = word_timestamps

    @abstractmethod
    def load(self) -> None:
        """Download (first run only) and load the model. Must be called before use.
        Thread settings are applied here because some engines ignore them afterwards."""

    @abstractmethod
    def transcribe(self, samples: np.ndarray) -> Transcription:
        """Transcribe a whole clip (16 kHz mono float32). `wall_s` covers only the engine call."""

    @abstractmethod
    def stream(self, chunks: Iterable[np.ndarray]) -> Iterator[StreamUpdate]:
        """Pull chunks (16 kHz mono float32) from `chunks` and yield one update per chunk,
        plus a final update after the input ends. Work happens when the caller advances the iterator."""

    def model_size_mb(self) -> float | None:
        return None

    def close(self) -> None:
        pass

    def __enter__(self) -> "Engine":
        self.load()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
