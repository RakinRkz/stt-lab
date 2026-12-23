"""Benchmark orchestrator: one worker subprocess per engine, then one comparable report."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import metrics, sysinfo
from .samples import DEFAULT_DIR

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def run_worker(spec: str, *, samples: str, runs: int, threads: int, language: str, words: bool,
               stream: bool, chunk_s: float, max_clips: int, prepare: bool = False) -> dict | None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        cmd = [sys.executable, "-m", "sttlab.worker", "--spec", spec, "--samples", str(samples),
               "--runs", str(runs), "--threads", str(threads), "--language", language,
               "--chunk-s", str(chunk_s), "--max-clips", str(max_clips), "--out", str(out)]
        if not words:
            cmd.append("--no-words")
        if stream:
            cmd.append("--stream")
        if prepare:
            cmd.append("--prepare")
        proc = subprocess.run(cmd, cwd=ROOT)  # stderr/stdout pass through so progress is visible
        if proc.returncode != 0 or not out.exists():
            print(f"!! {spec}: worker failed (exit {proc.returncode}); skipping", file=sys.stderr)
            return None
        return json.loads(out.read_text(encoding="utf-8"))


def summarize(res: dict) -> dict:
    clips = res["clips"]
    audio_total = sum(c["audio_s"] for c in clips)
    wall_total = sum(metrics.median(c["walls"]) for c in clips)
    rtf_per_clip = [metrics.median(c["walls"]) / c["audio_s"] for c in clips]
    ref_pairs = [(c["ref"], c["text"]) for c in clips if c["ref"]]
    er = metrics.error_rates([p[0] for p in ref_pairs], [p[1] for p in ref_pairs]) if ref_pairs else None
    row = {
        "spec": res["spec"], "label": res["label"], "model_mb": res["model_mb"], "load_s": res["load_s"],
        "first_call_s": res["first_call_s"],
        "ram_mb": res["peak_rss_mb"] - res["rss_before_load_mb"], "peak_rss_mb": res["peak_rss_mb"],
        "rtf": wall_total / audio_total, "worst_rtf": max(rtf_per_clip),
        "wer": er[0] if er else None, "cer": er[1] if er else None, "n_ref": len(ref_pairs),
        "ts_ok_pct": (100.0 * sum(1 for c in clips if c["ts_ok"]) / len(clips)) if res["word_timestamps"] else None,
    }
    streams = [c["stream"] for c in clips if "stream" in c]
    if streams:
        all_ms = [m for s in streams for m in s["update_ms"]]
        chunk_ms = streams[0]["chunk_s"] * 1000.0
        keep = [metrics.percentile(s["update_ms"], 95) < chunk_ms for s in streams]
        firsts = [s["first_text_at_audio_s"] for s in streams if s["first_text_at_audio_s"] is not None]
        s_pairs = [(c["ref"], c["stream"]["text"]) for c in clips if c["ref"] and "stream" in c]
        s_er = metrics.error_rates([p[0] for p in s_pairs], [p[1] for p in s_pairs]) if s_pairs else None
        row["stream"] = {
            "chunk_s": streams[0]["chunk_s"],
            "rtf": sum(s["total_wall_s"] for s in streams) / sum(s["audio_s"] for s in streams),
            "p95_ms": metrics.percentile(all_ms, 95), "max_ms": max(all_ms),
            # Time from handing over the LAST chunk to having final text: the last chunk's update plus the
            # end-of-stream flush. (Whistle does its work in the last chunk's pass and its tail step is free;
            # Moonshine's last chunk is cheap and the flush does the rest - only the sum is comparable.)
            "end_ms": metrics.median([sum(s["update_ms"][-2:]) for s in streams]),
            "keeps_up_pct": 100.0 * sum(keep) / len(keep),
            "first_text_s": metrics.median(firsts), "wer": s_er[0] if s_er else None,
        }
    return row


def _f(v, fmt="{:.2f}", none="-") -> str:
    return none if v is None else fmt.format(v)


def render_markdown(report: dict) -> str:
    si, rows, cfg = report["system"], report["rows"], report["config"]
    out = [f"# STT benchmark - {report['timestamp']}", "",
           f"**Machine:** {si['cpu']} - {si['logical_cpus']} logical / {si['physical_cpus']} physical cores, "
           f"{si['ram_gb']} GB RAM, {si['os']}  ",
           f"**Packages:** moonshine-voice {si['moonshine-voice']}, cactus-compute {si['cactus-compute']}, Python {si['python']}  ",
           f"**Config:** language={cfg['language']}, runs/clip={cfg['runs']}, "
           f"CPU budget={cfg['threads'] or 'default (all cores)'}, word timestamps={'on' if cfg['words'] else 'off'}, "
           f"{cfg['n_clips']} clips ({cfg['n_ref']} with reference), {cfg['audio_s']:.0f} s of audio", "",
           "## Batch (whole clip per call)", "",
           "| Engine | Model MB | Load s | 1st call s | Engine RAM MB | RTF | x realtime | Worst-clip RTF | WER % | CER % | Word-ts sane |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['label']} | {_f(r['model_mb'], '{:.1f}')} | {_f(r['load_s'])} | {_f(r['first_call_s'])} | "
                   f"{r['ram_mb']:.0f} | {r['rtf']:.3f} | {1 / r['rtf']:.1f}x | {r['worst_rtf']:.3f} | "
                   f"{_f(r['wer'], '{:.2f}')} | {_f(r['cer'], '{:.2f}')} | {_f(r['ts_ok_pct'], '{:.0f}%')} |")
    if any("stream" in r for r in rows):
        cs = next(r["stream"]["chunk_s"] for r in rows if "stream" in r)
        out += ["", f"## Streaming ({cs:g} s chunks, fed as fast as the engine accepts them)", "",
                "| Engine | Stream RTF | Update p95 ms | Update max ms | End-of-input ms (median) | Keeps up (p95 < chunk) | First text @ audio s | Stream WER % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            s = r.get("stream")
            if s:
                out.append(f"| {r['label']} | {s['rtf']:.3f} | {s['p95_ms']:.0f} | {s['max_ms']:.0f} | {s['end_ms']:.0f} | "
                           f"{s['keeps_up_pct']:.0f}% of clips | {_f(s['first_text_s'], '{:.1f}')} | {_f(s['wer'], '{:.2f}')} |")
    out += ["", "_RTF = processing time / audio time (lower is better; 0.1 means 10x faster than real time). "
            "Engine RAM = peak working set minus the empty-Python baseline. "
            "Word-ts sane = timings are ordered and inside the clip (no ground-truth alignment is available)._", ""]
    no_ref = [n for n in report["transcripts"] if not report["transcripts"][n]["ref"]]
    if no_ref:
        out += ["## Transcripts for clips without a reference", ""]
        for n in no_ref:
            out.append(f"**{n}**")
            for spec, text in report["transcripts"][n]["by_engine"].items():
                out.append(f"- `{spec}`: {text}")
            out.append("")
    return "\n".join(out)


def rerender(path: str | None) -> int:
    """Rebuild the summary + markdown from a saved JSON (newest by default) without re-running anything."""
    p = Path(path) if path else max(RESULTS_DIR.glob("bench-*.json"), key=lambda f: f.stat().st_mtime, default=None)
    if p is None or not p.exists():
        print("no results found; run `sttlab bench` first", file=sys.stderr)
        return 1
    report = json.loads(p.read_text(encoding="utf-8"))
    report["rows"] = [summarize(r) for r in report["raw"]]
    p.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = render_markdown(report)
    p.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def run(args) -> int:
    from .engines import DEFAULT_SPECS

    specs = args.engines or DEFAULT_SPECS
    kw = dict(samples=args.samples, runs=args.runs, threads=args.threads, language=args.language,
              words=not args.no_words, stream=args.stream, chunk_s=args.chunk_s, max_clips=args.max_clips)
    if not args.no_prepare:
        print("== Preparing models (downloads on first run; not included in timings) ==", file=sys.stderr)
        for spec in specs:
            run_worker(spec, prepare=True, **kw)
    results = []
    for spec in specs:
        print(f"== Benchmarking {spec} ==", file=sys.stderr)
        res = run_worker(spec, **kw)
        if res:
            results.append(res)
    if not results:
        print("no engine produced results", file=sys.stderr)
        return 1

    rows = [summarize(r) for r in results]
    transcripts: dict = {}
    for r in results:
        for c in r["clips"]:
            t = transcripts.setdefault(c["name"], {"ref": c["ref"], "by_engine": {}})
            t["by_engine"][r["spec"]] = c["text"]
    first = results[0]["clips"]
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "system": sysinfo.collect(),
        "config": {"language": args.language, "runs": args.runs, "threads": args.threads, "words": not args.no_words,
                   "n_clips": len(first), "n_ref": sum(1 for c in first if c["ref"]),
                   "audio_s": sum(c["audio_s"] for c in first)},
        "rows": rows, "transcripts": transcripts, "raw": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"bench-{time.strftime('%Y%m%d-%H%M%S')}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = render_markdown(report)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved: {stem.with_suffix('.md')}  and  {stem.with_suffix('.json')}", file=sys.stderr)
    return 0
