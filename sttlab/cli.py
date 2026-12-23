"""Command line entry point:  python -m sttlab <command> --help"""
from __future__ import annotations

import argparse
import queue
import sys
import time

from . import audio
from .engines import ALL_SPECS, DEFAULT_SPECS, make_engine
from .samples import DEFAULT_DIR


def _engines_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("-e", "--engines", nargs="+", metavar="SPEC",
                   help=f"engines to use. Known: {', '.join(ALL_SPECS)} (default: {', '.join(DEFAULT_SPECS)})")


def cmd_transcribe(a) -> int:
    x = audio.load_audio(a.file)
    dur = audio.duration_s(x)
    print(f"{a.file}  ({dur:.1f} s)\n")
    for spec in a.engines or DEFAULT_SPECS:
        eng = make_engine(spec, language=a.language, threads=a.threads or None, word_timestamps=a.words)
        t0 = time.perf_counter()
        eng.load()
        load_s = time.perf_counter() - t0
        eng.transcribe(x[: 3 * audio.SAMPLE_RATE])  # warm-up so the timed call is steady-state
        tx = eng.transcribe(x)
        print(f"--- {eng.label}   load {load_s:.2f}s | transcribe {tx.wall_s:.2f}s | RTF {tx.wall_s / dur:.3f} "
              f"({dur / tx.wall_s:.1f}x realtime) | {len(tx.words)} timed words")
        print(tx.text)
        if a.words:
            for w in tx.words:
                conf = "" if w.confidence is None else f"  p={w.confidence:.2f}"
                print(f"   {w.start:7.2f} -> {w.end:7.2f}  {w.word}{conf}")
        print()
        eng.close()
    return 0


def _mic_chunks(chunk_s: float):
    import sounddevice as sd

    q: queue.Queue = queue.Queue()
    block = int(chunk_s * audio.SAMPLE_RATE)

    def callback(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=audio.SAMPLE_RATE, channels=1, dtype="float32", blocksize=block, callback=callback):
        try:
            while True:
                try:
                    yield q.get(timeout=0.25)
                except queue.Empty:
                    continue
        except KeyboardInterrupt:
            return  # ends the stream so the engine can flush its last words


def cmd_mic(a) -> int:
    eng = make_engine(a.engine, language=a.language, threads=a.threads or None, word_timestamps=False)
    print(f"Loading {eng.label} ...", file=sys.stderr)
    eng.load()
    print("Listening - speak now. Ctrl+C to stop.\n", file=sys.stderr)
    last = None
    try:
        for u in eng.stream(_mic_chunks(a.chunk_s)):
            last = u
            line = f"{u.committed} [{u.pending}]" if u.pending else u.committed
            print("\r" + line[-118:].ljust(118), end="", flush=True)
    except KeyboardInterrupt:
        pass
    print("\n\nFinal:", last.partial if last else "")
    eng.close()
    return 0


def cmd_fetch_samples(a) -> int:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is required:  uv sync --extra data", file=sys.stderr)
        return 1
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("hf-internal-testing/librispeech_asr_dummy", "clean/validation-00000-of-00001.parquet",
                           repo_type="dataset")
    rows = pq.read_table(path).to_pylist()[: a.n]
    out = DEFAULT_DIR / "librispeech"
    for i, row in enumerate(rows):
        name = str(row.get("id") or f"{i:03d}")
        audio.write_wav(out / f"{name}.wav", audio.decode_with_ffmpeg(row["audio"]["bytes"]))
        (out / f"{name}.txt").write_text(row["text"].lower(), encoding="utf-8")
    print(f"Wrote {len(rows)} LibriSpeech clips (+ reference .txt) to {out}")
    return 0


def cmd_prepare(a) -> int:
    for spec in a.engines or DEFAULT_SPECS:
        print(f"Preparing {spec} ...", file=sys.stderr)
        eng = make_engine(spec, language=a.language)
        t0 = time.perf_counter()
        eng.load()
        print(f"  ready in {time.perf_counter() - t0:.1f}s, model {eng.model_size_mb() or 0:.1f} MB")
        eng.close()
    return 0


def cmd_bench(a) -> int:
    from . import bench

    return bench.run(a)


def cmd_report(a) -> int:
    from . import bench

    return bench.rerender(a.path)


def cmd_playground(a) -> int:
    try:
        from .playground import launch
    except ImportError as e:
        print(f"Gradio is required for the playground:  uv sync --extra ui   ({e})", file=sys.stderr)
        return 1
    launch(port=a.port, share=False)
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sttlab", description="Try and benchmark on-device STT: Whistle vs Moonshine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("transcribe", help="transcribe one file with several engines and compare")
    p.add_argument("file")
    _engines_arg(p)
    p.add_argument("--language", default="en")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--words", action="store_true", help="print word-level timestamps")
    p.set_defaults(fn=cmd_transcribe)

    p = sub.add_parser("bench", help="benchmark engines on the clips in samples/ (speed, memory, accuracy)")
    _engines_arg(p)
    p.add_argument("--samples", default=str(DEFAULT_DIR), help="folder of audio (+ optional same-name .txt references)")
    p.add_argument("--runs", type=int, default=3, help="timed repetitions per clip (median is used)")
    p.add_argument("--threads", type=int, default=0, help="CPU budget for every engine; 0 = engine defaults")
    p.add_argument("--language", default="en")
    p.add_argument("--stream", action="store_true", help="also run the simulated-live streaming benchmark")
    p.add_argument("--chunk-s", type=float, default=1.0)
    p.add_argument("--no-words", action="store_true", help="disable word timestamps (measures their overhead)")
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--no-prepare", action="store_true", help="skip the model download/warm pass")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("report", help="re-render a saved benchmark (newest in results/ by default)")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("mic", help="live microphone transcription with one engine")
    p.add_argument("-e", "--engine", default="moonshine:tiny-streaming")
    p.add_argument("--language", default="en")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--chunk-s", type=float, default=1.0)
    p.set_defaults(fn=cmd_mic)

    p = sub.add_parser("fetch-samples", help="download a small LibriSpeech subset with reference transcripts")
    p.add_argument("-n", type=int, default=40)
    p.set_defaults(fn=cmd_fetch_samples)

    p = sub.add_parser("prepare", help="download and load models ahead of time")
    _engines_arg(p)
    p.add_argument("--language", default="en")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("playground", help="web UI: record or upload audio and compare engines side by side")
    p.add_argument("--port", type=int, default=7860)
    p.set_defaults(fn=cmd_playground)


    a = ap.parse_args(argv)
    sys.exit(a.fn(a))
