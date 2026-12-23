"""Benchmark worker: runs ONE engine in a fresh process and writes a JSON result.

Separate processes give honest load-time / peak-memory numbers and keep the two
native runtimes (ONNX Runtime and the Cactus engine) from interfering with each other.
Normally launched by `sttlab bench`; runnable by hand:
    python -m sttlab.worker --spec whistle --out result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import psutil

from . import audio, metrics
from .engines import make_engine
from .samples import DEFAULT_DIR, discover


def apply_cpu_limit(n: int) -> None:
    """Restrict this process to the first n logical CPUs (Moonshine has no thread-count option,
    so affinity is the only uniform way to give both engines the same budget)."""
    total = os.cpu_count() or 1
    if n and n < total:
        try:
            psutil.Process().cpu_affinity(list(range(n)))
        except Exception as e:  # pragma: no cover - platform dependent
            print(f"warning: could not set CPU affinity: {e}", file=sys.stderr)


def run_stream(engine, x, chunk_s: float) -> dict:
    """Feed the clip in chunk_s pieces as fast as the engine will take them and time every update.
    `keeps_up` asks: would p95 update time fit inside one chunk of real audio?"""
    audio_s = audio.duration_s(x)
    update_ms: list[float] = []
    first_text_at = None
    last = None
    t_start = t_prev = time.perf_counter()
    for u in engine.stream(audio.iter_chunks(x, chunk_s)):
        now = time.perf_counter()
        update_ms.append((now - t_prev) * 1000.0)
        t_prev = now
        if first_text_at is None and u.partial:
            first_text_at = u.audio_s
        last = u
    total = time.perf_counter() - t_start
    return {
        "chunk_s": chunk_s,
        "total_wall_s": total,
        "update_ms": update_ms,
        "first_text_at_audio_s": first_text_at,
        "text": last.partial if last else "",
        "audio_s": audio_s,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--samples", default=str(DEFAULT_DIR))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="0 = engine default")
    ap.add_argument("--language", default="en")
    ap.add_argument("--no-words", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--chunk-s", type=float, default=1.0)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--prepare", action="store_true", help="only download/load the model, then exit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    apply_cpu_limit(a.threads)
    engine = make_engine(a.spec, language=a.language, threads=a.threads or None, word_timestamps=not a.no_words)

    rss_before = metrics.rss_mb()
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0
    if a.prepare:
        json.dump({"spec": a.spec, "prepared": True, "load_s": load_s}, open(a.out, "w"))
        return

    clips_in = discover(a.samples)
    if a.max_clips:
        clips_in = clips_in[: a.max_clips]
    if not clips_in:
        sys.exit(f"no audio found in {a.samples}")
    audios = {s.name: audio.load_audio(s.path) for s in clips_in}

    # The first real transcription pays for lazy allocations; time it separately.
    first = audios[clips_in[0].name][: 3 * audio.SAMPLE_RATE]
    t0 = time.perf_counter()
    engine.transcribe(first)
    first_call_s = time.perf_counter() - t0

    clips = []
    for i, s in enumerate(clips_in, 1):
        x = audios[s.name]
        walls, tx = [], None
        for _ in range(max(1, a.runs)):
            tx = engine.transcribe(x)
            walls.append(tx.wall_s)
        rec = {
            "name": s.name, "audio_s": audio.duration_s(x), "walls": walls, "text": tx.text,
            "ref": s.reference, "n_words": len(tx.words),
            "ts_ok": metrics.timestamps_sane(tx.words, audio.duration_s(x)) if not a.no_words else None,
            "meta": tx.meta,
        }
        if a.stream:
            rec["stream"] = run_stream(engine, x, a.chunk_s)
        clips.append(rec)
        if i % 10 == 0 or i == len(clips_in):
            print(f"[{a.spec}] {i}/{len(clips_in)} clips", file=sys.stderr, flush=True)

    result = {
        "spec": a.spec, "label": engine.label, "threads": a.threads or None, "language": a.language,
        "word_timestamps": not a.no_words, "runs": a.runs, "model_mb": engine.model_size_mb(),
        "load_s": load_s, "first_call_s": first_call_s,
        "rss_before_load_mb": rss_before, "peak_rss_mb": metrics.peak_rss_mb(),
        "clips": clips,
    }
    engine.close()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
