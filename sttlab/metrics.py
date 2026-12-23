"""Accuracy and resource metrics."""
from __future__ import annotations

import re
import statistics

import psutil

_KEEP = re.compile(r"[^a-z0-9' ]+")


_ABBREVIATIONS = {"mr": "mister", "mrs": "missus", "dr": "doctor"}  # LibriSpeech spells these out


def normalize(text: str) -> str:
    """Lower-case, drop punctuation, keep apostrophes, expand a few titles. Deliberately simple:
    it does NOT convert digits <-> number words, so '9' vs 'nine' still counts as an error.
    For publishable numbers use a full normalizer (e.g. whisper-normalizer)."""
    t = text.lower().replace("’", "'").replace("-", " ")
    words = _KEEP.sub(" ", t).split()
    return " ".join(_ABBREVIATIONS.get(w, w) for w in words)


def error_rates(refs: list[str], hyps: list[str]) -> tuple[float, float] | None:
    """Corpus-level (WER, CER) in percent over all pairs that have a non-empty reference."""
    import jiwer

    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return None
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    return 100.0 * jiwer.wer(r, h), 100.0 * jiwer.cer(r, h)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * pct / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def peak_rss_mb() -> float:
    """Peak working set of this process (Windows exposes it; elsewhere fall back to current RSS)."""
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1e6


def timestamps_sane(words: list, audio_s: float) -> bool:
    """Cheap sanity check on word timings (there is no ground-truth alignment here):
    non-empty, ordered, and inside the clip."""
    if not words:
        return False
    starts = [w.start for w in words]
    in_clip = all(0.0 <= w.start <= w.end <= audio_s + 0.5 for w in words)
    return in_clip and all(a <= b + 1e-6 for a, b in zip(starts, starts[1:]))
