# sttlab — Whistle vs Moonshine speech-to-text lab

A small harness for trying two on-device speech-to-text engines and benchmarking them on **this machine**:

| | Whistle (Cactus Compute) | Moonshine Voice (Moonshine AI) |
|---|---|---|
| pip package | `cactus-compute` (`import cactus`) | `moonshine-voice` (`import moonshine_voice`) |
| runtime | Cactus engine, CPU | ONNX Runtime, CPU |
| model | one 16.9 MB file, 2–4 bit | tiny / small / medium streaming (+ older tiny, base) |
| languages | en de fr es it nl pl | en es de ar ja zh ko vi tl uk |

Read [PLAN.md](PLAN.md) for the research, the findings, the method and the roadmap.

## Setup (Windows, PowerShell or Git Bash)

Prerequisites: [uv](https://docs.astral.sh/uv/), and `ffmpeg` on PATH (only needed for non-16 kHz-WAV input and `fetch-samples`).

```powershell
uv sync --extra ui --extra data          # creates .venv with everything
uv run python -m sttlab fetch-samples    # 40 LibriSpeech clips + reference transcripts
uv run python -m sttlab prepare          # download all default models once (~0.8 GB: three Moonshine sizes; Whistle is 17 MB)
```

The first run of each engine downloads its model (Whistle from Hugging Face, Moonshine from its CDN); after that everything runs offline.
`CACTUS_TELEMETRY=0` is set by default (see `sttlab/__init__.py`).

## Try it

```powershell
uv run python -m sttlab playground                          # web UI at http://127.0.0.1:7860
#   Live tab:             talk and watch each engine's text appear as you speak (plain = final, italic = guess)
#   Record & compare tab: record/upload a clip, compare engines side by side, optional WER, save clips as samples
uv run python -m sttlab transcribe samples\beckett.wav --words   # CLI comparison with word timestamps
uv run python -m sttlab mic -e whistle                      # live microphone, streaming (Ctrl+C to stop)
uv run python -m sttlab mic -e moonshine:medium-streaming
```

Engine names: `whistle`, `moonshine:tiny-streaming`, `moonshine:small-streaming`, `moonshine:medium-streaming`, `moonshine:tiny`, `moonshine:base`.

## Dictation

For a desktop dictation tool built on these findings, see [sayyit](https://github.com/RakinRkz/sayyit): a native Rust Windows tray app (Ctrl+Alt+D, live overlay, auto-paste) using the same two engines.

## Benchmark

```powershell
uv run python -m sttlab bench --runs 3 --stream           # all default engines, all clips in samples\
uv run python -m sttlab bench -e whistle moonshine:tiny-streaming --threads 4   # same 4-core budget for both
uv run python -m sttlab bench --samples C:\my\clips       # your own audio (+ same-name .txt references)
uv run python -m sttlab report                            # re-render the newest results\*.json (no re-run)
```

Close heavy apps first and keep the laptop on mains power: results are only comparable when the CPU is quiet.
Each engine runs in its **own process** (clean memory and load-time numbers); output goes to `results\bench-<time>.md` and `.json`.

| Metric | Meaning |
|---|---|
| RTF / x realtime | processing time ÷ audio time (0.1 = 10× faster than real time); median of `--runs` per clip |
| Engine RAM | peak working set minus the empty-Python baseline |
| WER / CER | corpus-level error rate over clips that have a `.txt` reference (simple normalisation, see below) |
| Streaming: update p95 / keeps up | audio is fed in 1 s chunks as fast as the engine accepts; "keeps up" = p95 update time < chunk length |
| Word-ts sane | timings ordered and inside the clip (no ground-truth alignment exists in this repo) |

## Your own test data

Accuracy on LibriSpeech (clean audiobook speech) says little about your use case. The most valuable test set is **your own speech**:
record clips in the playground, type what you said into *Reference text*, press *Save clip* → `samples\recorded\*.wav` + `.txt`, and re-run `bench`.

## Layout

```
sttlab/
  engines/        base.py (interface) · whistle.py · moonshine.py · __init__.py (registry)
  audio.py        load / convert / chunk audio (16 kHz mono float32)
  metrics.py      normalisation, WER/CER, peak RSS
  worker.py       one engine, one process -> JSON
  bench.py        orchestrates workers, writes the report
  cli.py          transcribe · bench · mic · fetch-samples · prepare · playground
  playground.py   Gradio UI
samples/          audio + optional .txt references   (samples/librispeech and samples/recorded are git-ignored)
results/          benchmark reports                   (git-ignored)
docs/             the baseline benchmark report quoted in PLAN.md
```

To add an engine (e.g. faster-whisper as a baseline): subclass `Engine` in `sttlab/engines/`, implement `load / transcribe / stream`, and register it in `engines/__init__.py`. Everything else (bench, CLI, UI) picks it up.

## Things worth knowing (all measured here, details in PLAN.md)

- **Whistle thread count must be set before the model loads** (`cactus.set_threads`); afterwards it is silently ignored. The harness does this in `load()`. Moonshine has no thread option, so `--threads N` also pins the process to N logical CPUs.
- **Moonshine streaming models are not stateless across `transcribe_without_streaming` calls**: after a clip cut mid-speech, the next call can start with a stray word ("Okay"). The adapter feeds 1 s of silence first (outside the timer) to avoid it.
- **Whistle streaming re-transcribes the whole buffer on every chunk**, so update time grows with utterance length. Compare the *Streaming* table, not only the batch one.
- WER normalisation is deliberately simple (lower-case, strip punctuation, `mr/mrs/dr`); digits vs spelled-out numbers still count as errors. Use `whisper-normalizer` before publishing numbers.
- Neither engine is GPU-accelerated here; the RTX 4050 is not used by either.
- Older blog posts say `pip install cactus-needle` / `import needle`. Current package is `cactus-compute` / `import cactus`.

## Credits and licence

- `samples/beckett.wav` and `samples/two_cities_16k.wav` (resampled to 16 kHz) are the test clips shipped with [Moonshine](https://github.com/moonshine-ai/moonshine) (MIT). `fetch-samples` downloads clips from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0); they are not redistributed here.
- Engines: [Cactus / Whistle](https://huggingface.co/Cactus-Compute/whistle) (Apache-2.0) and [Moonshine Voice](https://github.com/moonshine-ai/moonshine) (MIT). This repo only calls them; it does not include their code or weights.
- This repo: MIT, see [LICENSE](LICENSE).
