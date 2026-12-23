"""Audio helpers: everything is normalised to 16 kHz mono float32 in [-1, 1],
which is what both Whistle and Moonshine want."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16_000


def _read_wav_fast(path: Path) -> np.ndarray | None:
    """Stdlib fast path for 16 kHz PCM16 WAVs. Returns None if the file needs ffmpeg."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
                return None
            raw = w.readframes(w.getnframes())
            channels = w.getnchannels()
    except (wave.Error, EOFError):
        return None
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x.reshape(-1, channels).mean(axis=1) if channels > 1 else x


def decode_with_ffmpeg(source: str | Path | bytes) -> np.ndarray:
    """Decode any audio/video container to 16 kHz mono float32 using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed for non-16kHz-WAV input. Install it (winget install Gyan.FFmpeg) and retry.")
    from_bytes = isinstance(source, (bytes, bytearray))
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0" if from_bytes else str(source),
           "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    proc = subprocess.run(cmd, input=source if from_bytes else None, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')[:400]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".wav":
        x = _read_wav_fast(path)
        if x is not None:
            return x
    return decode_with_ffmpeg(path)


def from_array(sample_rate: int, data: np.ndarray) -> np.ndarray:
    """Convert a raw array (e.g. from Gradio: int16 or float, mono or stereo, any rate) to 16 kHz mono float32."""
    x = np.asarray(data)
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        import soxr  # installed through cactus-compute[mic]
        x = soxr.resample(x, sample_rate, SAMPLE_RATE)
    return np.ascontiguousarray(x, dtype=np.float32)


def write_wav(path: str | Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def duration_s(samples: np.ndarray) -> float:
    return len(samples) / SAMPLE_RATE


def iter_chunks(samples: np.ndarray, seconds: float) -> Iterator[np.ndarray]:
    n = max(1, int(seconds * SAMPLE_RATE))
    for i in range(0, len(samples), n):
        yield samples[i:i + n]
