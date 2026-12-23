"""Web playground. Two tabs:
  Live               speak into the microphone and watch each engine's text appear as you talk
  Record & compare   record or upload a clip, run it through several engines, compare speed and text

    python -m sttlab playground        # opens http://127.0.0.1:7860
"""
from __future__ import annotations

import threading
import time

import gradio as gr

from . import audio, metrics
from .engines import ALL_SPECS, DEFAULT_SPECS, Engine, make_engine
from .live import LiveSession
from .samples import DEFAULT_DIR

_engines: dict[tuple[str, str], Engine] = {}
_warm: set[tuple[str, str]] = set()
_locks: dict[tuple[str, str], threading.Lock] = {}
_registry_lock = threading.Lock()

LANGS = ["en", "es", "de"]  # the languages BOTH engines support; use the CLI --language for the rest
LIVE_CHUNK_S = {"whistle": 1.0}  # Whistle wants ~1 s chunks; Moonshine copes with finer ones
LIVE_DEFAULT = ["whistle", "moonshine:medium-streaming"]


def _get(spec: str, language: str) -> Engine:
    """One loaded instance per (engine, language), shared by both tabs."""
    key = (spec, language)
    with _registry_lock:
        if key not in _engines:
            eng = make_engine(spec, language=language)
            eng.load()  # first use downloads the model
            _engines[key] = eng
        return _engines[key]


def _lock_for(spec: str, language: str) -> threading.Lock:
    """An engine's native state handles one job at a time; both tabs take this lock around their use."""
    with _registry_lock:
        return _locks.setdefault((spec, language), threading.Lock())


# ------------------------------------------------------------------ Record & compare
def transcribe_clip(clip, specs: list[str], language: str, reference: str):
    if clip is None:
        raise gr.Error("Record something or upload a file first.")
    if not specs:
        raise gr.Error("Pick at least one engine.")
    x = audio.from_array(*clip)
    dur = audio.duration_s(x)
    rows, texts, word_rows = [], [], []
    for spec in specs:
        try:
            eng = _get(spec, language)
            with _lock_for(spec, language):  # waits if the Live tab is still using this engine
                if (spec, language) not in _warm:  # first call pays lazy-init costs; don't report them as speed
                    eng.transcribe(x[: 3 * audio.SAMPLE_RATE])
                    _warm.add((spec, language))
                tx = eng.transcribe(x)
        except Exception as e:  # e.g. language not supported by this model
            texts.append(f"**{spec}** - failed: `{e}`")
            continue
        er = metrics.error_rates([reference], [tx.text]) if reference.strip() else None
        rows.append([eng.label, round(tx.wall_s, 3), round(tx.wall_s / dur, 3), round(dur / tx.wall_s, 1),
                     None if er is None else round(er[0], 1), len(tx.words)])
        texts.append(f"**{eng.label}**\n\n> {tx.text or '_(no speech detected)_'}")
        word_rows += [[eng.label, round(w.start, 2), round(w.end, 2), w.word,
                       None if w.confidence is None else round(w.confidence, 2)] for w in tx.words]
    note = f"Clip length: {dur:.1f} s. RTF = processing time / audio time (lower is faster)."
    return rows, "\n\n".join(texts), word_rows, note


def save_sample(clip, reference: str) -> str:
    if clip is None:
        return "Nothing to save."
    x = audio.from_array(*clip)
    name = time.strftime("rec-%Y%m%d-%H%M%S")
    out = DEFAULT_DIR / "recorded"
    audio.write_wav(out / f"{name}.wav", x)
    if reference.strip():
        (out / f"{name}.txt").write_text(reference.strip(), encoding="utf-8")
    suffix = "with reference - it will count towards WER in `bench`" if reference.strip() else "without a reference"
    return f"Saved samples/recorded/{name}.wav ({suffix})."


# ------------------------------------------------------------------ Live
def _render_live(sessions: dict, listening: bool) -> str:
    parts = []
    for spec, s in sessions.items():
        if isinstance(s, str):  # engine failed to load
            parts.append(f"### {spec}\n\n:warning: {s}")
            continue
        st = s.status()
        text = st.committed
        if st.pending:
            text += f" *{st.pending}*"  # italics = still a guess, may change
        meta = (f"heard {st.fed_s:.1f} s | behind by {st.lag_s:.1f} s | last chunk {st.last_ms:.0f} ms | "
                f"p95 {st.p95_ms:.0f} ms")
        if st.error:
            meta += f" | ERROR {st.error}"
        parts.append(f"### {s.engine.label}\n\n{text.strip() or ('…' if listening else '_(nothing heard)_')}\n\n"
                     f"<sub>{meta}</sub>")
    return "\n\n---\n\n".join(parts)


def _stop_all(sessions) -> None:
    for s in (sessions or {}).values():
        if isinstance(s, LiveSession):
            s.stop()


def live_start(specs: list[str], language: str, previous):
    _stop_all(previous)  # a recording that was never stopped would keep its engine locked
    if not specs:
        raise gr.Error("Pick at least one engine.")
    sessions: dict = {}
    for spec in specs:
        try:
            sessions[spec] = LiveSession(_get(spec, language), _lock_for(spec, language), LIVE_CHUNK_S.get(spec, 0.5))
        except Exception as e:
            sessions[spec] = f"{type(e).__name__}: {e}"
    return sessions, _render_live(sessions, listening=True)


def live_chunk(clip, sessions):
    if not sessions or clip is None:
        return gr.skip()
    for s in sessions.values():
        if isinstance(s, LiveSession):
            s.feed(*clip)
    return _render_live(sessions, listening=True)


def live_stop(sessions):
    if not sessions:
        return gr.skip()
    _stop_all(sessions)
    return _render_live(sessions, listening=False)


# ------------------------------------------------------------------ UI
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="sttlab") as demo:
        gr.Markdown("# sttlab - Whistle vs Moonshine\nFirst use of an engine loads (and, the first time ever, downloads) "
                    "its model, which can take a moment.")
        lang = gr.Dropdown(LANGS, value="en", label="Language")
        with gr.Tabs():
            with gr.Tab("Live"):
                gr.Markdown("Tick the engines, press the microphone button, and talk. **Plain text is final; "
                            "*italic* text is the engine's current guess and may change.** "
                            "Several engines at once share the CPU, so each is slower than it would be alone - "
                            "tick a single engine for honest latency. Press stop to flush the last words.")
                live_specs = gr.CheckboxGroup(ALL_SPECS, value=LIVE_DEFAULT, label="Engines")
                mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Microphone")
                live_out = gr.Markdown()
                live_state = gr.State(None)
                mic.start_recording(live_start, [live_specs, lang, live_state], [live_state, live_out])
                mic.stream(live_chunk, [mic, live_state], [live_out], stream_every=0.5, time_limit=None,
                           show_progress="hidden")
                mic.stop_recording(live_stop, [live_state], [live_out])

            with gr.Tab("Record & compare"):
                with gr.Row():
                    with gr.Column(scale=1):
                        clip = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Audio")
                        specs = gr.CheckboxGroup(ALL_SPECS, value=DEFAULT_SPECS[:2] + ["moonshine:medium-streaming"],
                                                 label="Engines")
                        ref = gr.Textbox(label="Reference text (optional - enables WER; also saved with the clip)",
                                         lines=2)
                        run = gr.Button("Transcribe", variant="primary")
                        save = gr.Button("Save clip to samples/recorded")
                        save_msg = gr.Markdown()
                    with gr.Column(scale=2):
                        summary = gr.Dataframe(headers=["Engine", "Time s", "RTF", "x realtime", "WER %", "Timed words"],
                                               label="Comparison", interactive=False)
                        note = gr.Markdown()
                        texts = gr.Markdown()
                        words = gr.Dataframe(headers=["Engine", "Start s", "End s", "Word", "Confidence"],
                                             label="Word timestamps", interactive=False, max_height=360)
                run.click(transcribe_clip, [clip, specs, lang, ref], [summary, texts, words, note])
                save.click(save_sample, [clip, ref], save_msg)
    return demo


def launch(port: int = 7860, share: bool = False, open_browser: bool = True, block: bool = True):
    demo = build_ui()
    demo.queue()
    return demo.launch(server_name="127.0.0.1", server_port=port, share=share, inbrowser=open_browser,
                       prevent_thread_lock=not block)
