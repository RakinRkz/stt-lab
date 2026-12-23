"""Live transcription sessions for push-style audio sources (a browser microphone, a socket, ...).

Engines expose a *pull* API (`engine.stream(chunks)` advances when you ask for the next update),
so each session runs that generator on a worker thread and feeds it from a queue.
No Gradio imports here: the module is testable with plain arrays.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE
from .engines import Engine
from .metrics import percentile
from .types import StreamUpdate

IDLE_TIMEOUT_S = 20.0  # a tab closed mid-recording must not hold the engine forever


@dataclass
class LiveStatus:
    committed: str
    pending: str
    fed_s: float       # audio handed to the engine's queue
    lag_s: float       # audio queued but not yet processed - grows when the engine cannot keep up
    last_ms: float     # processing time of the latest chunk
    p95_ms: float
    finished: bool
    error: str | None


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    x = np.asarray(data)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    else:
        x = x.astype(np.float32)
    return x.mean(axis=1) if x.ndim > 1 else x


class LiveSession:
    def __init__(self, engine: Engine, lock: threading.Lock, chunk_s: float = 1.0):
        self.engine = engine
        self._lock = lock
        self._chunk_len = max(1, int(chunk_s * SAMPLE_RATE))
        self._q: queue.Queue = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._resampler = None
        self._in_rate: int | None = None
        self._last_feed = time.monotonic()
        self._got_at = time.perf_counter()
        self._stopped = False
        self.fed_s = 0.0
        self.latest = StreamUpdate(0.0, "", "")
        self.proc_ms: list[float] = []
        self.error: str | None = None
        self.finished = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    # -- producer side (called from the UI thread) ---------------------------------------------
    def feed(self, sample_rate: int, data: np.ndarray) -> None:
        if self._stopped:
            return
        self._last_feed = time.monotonic()
        x = _to_float_mono(data)
        if sample_rate != SAMPLE_RATE:
            if self._resampler is None or self._in_rate != sample_rate:
                import soxr  # streaming resampler keeps filter state across chunk boundaries
                self._resampler = soxr.ResampleStream(sample_rate, SAMPLE_RATE, 1, dtype="float32")
                self._in_rate = sample_rate
            x = self._resampler.resample_chunk(np.ascontiguousarray(x))
        self._buf = np.concatenate([self._buf, x])
        while len(self._buf) >= self._chunk_len:
            self._push(self._buf[: self._chunk_len])
            self._buf = self._buf[self._chunk_len:]

    def _push(self, chunk: np.ndarray) -> None:
        self._q.put(np.ascontiguousarray(chunk, dtype=np.float32))
        self.fed_s += len(chunk) / SAMPLE_RATE

    def stop(self, timeout: float = 60.0) -> None:
        """Flush the leftover audio, let the engine finish its last words, and wait for it."""
        if not self._stopped:
            self._stopped = True
            if len(self._buf):
                self._push(self._buf)
                self._buf = np.zeros(0, dtype=np.float32)
            self._q.put(None)
        self.finished.wait(timeout)

    # -- consumer side (worker thread) ----------------------------------------------------------
    def _chunks(self):
        while True:
            try:
                c = self._q.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() - self._last_feed > IDLE_TIMEOUT_S:
                    return
                continue
            if c is None:
                return
            self._got_at = time.perf_counter()
            yield c

    def _run(self) -> None:
        try:
            with self._lock:  # one stream per engine at a time (native state is not shareable)
                for u in self.engine.stream(self._chunks()):
                    if not u.final:
                        self.proc_ms.append((time.perf_counter() - self._got_at) * 1000.0)
                    self.latest = u
        except Exception as e:  # surface engine errors in the UI instead of dying silently
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.finished.set()

    def status(self) -> LiveStatus:
        u = self.latest
        return LiveStatus(
            committed=u.committed, pending=u.pending, fed_s=self.fed_s,
            lag_s=max(0.0, self.fed_s - u.audio_s) if not self.finished.is_set() else 0.0,
            last_ms=self.proc_ms[-1] if self.proc_ms else 0.0,
            p95_ms=percentile(self.proc_ms, 95) if self.proc_ms else 0.0,
            finished=self.finished.is_set(), error=self.error,
        )
