# Speech-to-text R&D plan — Whistle vs Moonshine

**Question to answer:** which on-device engine (or which size of it) should power a local speech-to-text feature, and what does that choice cost in speed, memory, accuracy and risk?
**Status:** Phase 0 and 1 done (harness + first benchmark on one laptop). Phases 2–5 are open. The dictation app that grew out of this work lives in its own repo, [sayyit](https://github.com/RakinRkz/sayyit) (§8).

---

## 1. What the two engines are (from primary sources)

| | **Whistle** (Cactus Compute) | **Moonshine Voice** (Moonshine AI) |
|---|---|---|
| Released | model repo created 30 Sep 2026, announced 2–3 Oct 2026 | v0.1.6 on PyPI; models refreshed regularly |
| License | Apache-2.0 | MIT (legacy non-English non-streaming models: non-commercial) |
| Install | `pip install cactus-compute` (pure-Python wheel; fetches a 1.9 MB engine DLL + weights from Hugging Face on first use) | `pip install moonshine-voice` (native `win_amd64` wheel; models from its CDN on first use) |
| Model size | **16,919,407 bytes** (verified), 2–4 bit quantised, depth-adjustable decoder | tiny-streaming 45 MB, small-streaming 143 MB, medium-streaming 269 MB (measured on disk); older tiny/base |
| Parameters | not published on the card | tiny 34 M · small 123 M · medium 245 M (streaming); base 58 M · tiny 26 M |
| Languages | en de fr es it nl pl (auto-detect or pinned) | en es de ar ja zh vi tl uk ko; streaming models: en, ar, de, ja, zh, es, tl, vi |
| Word timestamps | yes, 80 ms resolution, with probability (decoder attention) | yes, cross-attention + DTW, with confidence; needs an extra decoder file (auto-downloaded) |
| Streaming | `cactus.stream(chunks)`: **re-transcribes the buffered audio each chunk**, commits words two passes agree on | native streaming encoder + event model (`LineStarted/TextChanged/Completed`), built-in VAD segmenter; does work while you speak |
| Long audio | ≤30 s per pass, longer is windowed | segmented by VAD (max line 15 s) |
| Domain biasing | `keywords=[...]` — vendor reports B-WER 18.4 % → 4.5 % with 100 keywords (LibriSpeech) | `set_keyterms([...])` / `set_context(text)` — streaming models only |
| Hardware | CPU engine | CPU only by design (docs explain why CoreML/NNAPI were dropped) |
| Extras | speech embeddings, Needle tool-calling model on the same engine | TTS, voice cloning, diarization, agent flows |
| Vendor accuracy claim | 4.31 % WER LibriSpeech test-clean | Open-ASR-leaderboard average: medium 6.65 %, small 7.84 %, tiny 12.0 % (base 10.07 %, tiny 12.66 %) |
| Vendor speed claim | 11.1 ms to first token, 1,319 tok/s on **Apple M4 Pro**; Whisper base 266 tok/s, Moonshine tiny v2 262 tok/s | latency measured on MacBook/Pixel/iPad/Pi; no x86 Windows figure |

Vendor numbers are **not comparable across vendors** (different datasets, hardware, runtimes). That is the reason for this repo.
Sources: [Whistle model card](https://huggingface.co/Cactus-Compute/whistle) · [Whistle guide](https://cactuscompute.com/blog/whistle-best-practices) · [cactus-compute Python docs](https://cactuscompute.com/blog/needle-python-docs) · [Moonshine README](https://github.com/moonshine-ai/moonshine) · [Moonshine docs](https://moonshine-voice.readthedocs.io/) · [Moonshine model table](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md).

**Check first:** neither engine lists Bengali (or Hindi, Urdu, Tamil …). If the product needs a language outside the table above, neither is the answer and the plan changes (see Phase 5).

## 2. Verified on this machine (hands-on, not from docs)

Machine: AMD Ryzen 7 7445HS (6 cores / 12 threads), 31 GB RAM, Windows 11, RTX 4050 (unused by both engines).

- Both install with plain `pip`/`uv` and run natively on Windows x64 — no WSL, no compiler, no CUDA.
- Whistle's file size claim holds exactly (16,919,407 bytes). Word timestamps work on both (Moonshine has an occasional out-of-order pair, see section 6).
- **Vendor speed does not transfer.** Whistle decodes at ~250 tok/s here versus the vendor's 1,319 tok/s on an Apple M4 Pro (about 5× lower; different CPU and engine build, so not like-for-like, but it shows the headline figure cannot be assumed on x86 Windows). Measure, don't quote.
- **Whistle thread count only works before the engine loads.** `cactus.set_threads(n)` after first use is silently ignored. Fresh-process sweep on a 44 s clip: 1 thread RTF 0.32 · 2 → 0.25 · 6 → 0.12 · default → 0.09. Defaults already use the machine well.
- **Moonshine streaming models leak state between `transcribe_without_streaming` calls.** After a clip cut mid-speech, the next call began with a stray word ("Okay" on tiny-streaming, "Yeah" on medium-streaming). A `start()/stop()` reset does not clear it; feeding 1 s of silence does. The non-streaming `tiny` model is unaffected. The adapter applies the silence flush (0/5 poisoned calls afterwards). *Relevance:* a real module that reuses one transcriber across recordings needs this guard.
- **Whistle streaming cost grows with the buffered utterance** (pass time 42 ms at 1 s of audio → 683 ms at 6 s in a probe), because each chunk re-decodes the buffer. Moonshine's streaming does the work incrementally.
- Early *pending* guesses can be wrong and are later replaced: after the first second of the 44 s clip Whistle's pending text was "Thank you."; committed text was never affected. Its docs say silence/steady noise returns empty but music and other sounds can still become text, so a VAD in front of an always-on mic is advisable for either engine — to be tested properly in Phase 3.
- Package naming trap: blog posts and secondary articles use `cactus-needle` / `import needle` (3.x). Cactus renamed it; current is `cactus-compute` / `import cactus` (4.1.0).
- Moonshine's Python binding converts audio with `(c_float * n)(*list)` — a Python-speed copy on every call; it is inside our timings because a real Python module pays it too.

## 3. Method (what makes the comparison fair)

- One **process per engine** → clean peak-memory and load-time numbers, no native-runtime interference.
- Model download happens in a separate prepare pass; **load time** and **first-call time** are reported separately from steady-state speed.
- Steady state = **median of N runs per clip**, after a warm-up; RTF aggregated as total processing time ÷ total audio.
- Same language pinned for both (`en`), same audio (16 kHz mono float32), word timestamps on for both (their cost is small: Moonshine documents 0–12 %).
- Same CPU budget with `--threads N` (Whistle: `set_threads` before load; both: CPU affinity). Default run = each engine's own defaults.
- Accuracy: corpus-level WER/CER over clips with a reference, simple normalisation (documented limits in README).
- Streaming: 1 s chunks fed as fast as accepted; judged by update-time percentiles vs chunk length, end-of-input latency (last chunk + flush), time to first text, and streamed-vs-batch WER. This is a *throughput* proxy for liveness — real-time pacing and VAD come in Phase 3.
- Every report stores CPU, cores, RAM, OS and package versions.
- Known weakness: LibriSpeech is read audiobook speech. It validates the vendor claims, not real-world dictation.

## 4. Roadmap

| Phase | What | Output | Status |
|---|---|---|---|
| 0 | Scaffold: engine interface, adapters, CLI, bench, Gradio playground | this repo | done |
| 1 | Baseline benchmark on this laptop (speed, RAM, WER, streaming) | `results/bench-*.md` + section 6 below | done |
| 1b | *(optional)* Full LibriSpeech test-clean (2,620 clips, ~350 MB) to confirm or refute the vendors' WER claims on this machine; add `whisper-normalizer` so numbers are publishable | confirmation of 4.31 % / 2.17 % claims | optional |
| 2 | **Our own test set**: 30–50 clips of real users/real mics/real vocabulary, with references (playground → *Save clip*). Re-run bench. Add `keywords` / `set_keyterms` with our domain terms and measure the gain | WER on our data, per engine and size | next |
| 3 | **Live behaviour**: mic streaming with a VAD in front; measure end-of-speech → final-text latency with real-time pacing, partial-text stability, hallucination on silence/noise/music, long utterances (>30 s) | latency + stability table | |
| 4 | **Robustness & cost**: noisy/accented/far-field audio; thread sweep (1/2/4/6/12); on battery vs mains; cold start (spawn → first text); 1-hour soak for memory growth; optionally a CUDA faster-whisper baseline to calibrate "good enough" | robustness table | |
| 5 | **Decision + integration design**: pick engine/size per use case, define the module API (batch + streaming, timestamps, keywords), packaging (in-process vs sidecar service), model download/caching, fallback if a language is unsupported | decision record + module skeleton | |
| R | **Native Rust app** (parallel track): bind both engines' C APIs directly, no Python at runtime | [sayyit](https://github.com/RakinRkz/sayyit) (§8) | spun out |

## 5. Decision criteria (fill in thresholds after Phase 2)

1. **Accuracy on our audio** — WER target: ___ % (must beat the alternative by a margin we can hear, not just a decimal).
2. **Live latency** — end-of-speech → final text ≤ ___ ms on the minimum target hardware.
3. **Keeping up** — streaming p95 update time < chunk length with headroom for the rest of the app.
4. **Footprint** — RAM and download size acceptable for how we ship (installer vs first-run download).
5. **Languages** — covers every language we promise.
6. **Timestamps** — quality sufficient for the feature (alignment, highlighting, subtitles); needs a manually aligned mini-set to verify.
7. **Licence and maintenance risk** — both are weeks-to-months old with fast-moving APIs (Moonshine already renamed `DialogFlow` → `AgentFlow`; Cactus renamed its package from `cactus-needle` to `cactus-compute`). Pin versions; budget for upgrades.

## 6. First measured results (Phase 1)

One session on one machine ([docs/bench-20261109-171341.md](docs/bench-20261109-171341.md)): 42 clips, 334 s of audio, 3 timed runs per clip, English pinned, every engine on its default threads, word timestamps on. 40 clips have references (678 words, a LibriSpeech subset); the other two are long recordings without references.

**Batch (whole clip per call)**

| Engine | Model MB | Engine RAM MB | Load s | RTF | × realtime | WER % | CER % | Word-ts sane |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whistle | 16.9 | 124 | 0.60 | 0.081 | 12.4× | 7.67 | 3.06 | 100 % |
| Moonshine tiny-streaming | 45.4 | 328 | 0.38 | 0.037 | 27.2× | 10.47 | 5.04 | 95 % |
| Moonshine small-streaming | 142.5 | 582 | 0.66 | 0.090 | 11.1× | 5.90 | 2.70 | 95 % |
| Moonshine medium-streaming | 269.3 | 844 | 1.27 | 0.108 | 9.3× | 4.87 | 2.07 | 95 % |

**Streaming (1 s chunks fed as fast as accepted)**

| Engine | Stream RTF | Update p95 ms | End-of-input ms (median) | Keeps up (p95 < 1 s) | Stream WER % |
|---|---:|---:|---:|---:|---:|
| Whistle | 0.487 | 1218 | 490 | 81 % of clips | 10.03 |
| Moonshine tiny-streaming | 0.077 | 126 | 57 | 100 % | 11.65 |
| Moonshine small-streaming | 0.179 | 306 | 137 | 100 % | 6.64 |
| Moonshine medium-streaming | 0.228 | 411 | 161 | 100 % | 5.46 |

*End-of-input* = time from handing over the last chunk to having final text (last update + end-of-stream flush). Whistle does its work in the last chunk's pass and its tail step is free; Moonshine's last chunk is cheap and the flush does the rest — only the sum is comparable.

**What the numbers say (provisional — one machine, one session, small sample)**

1. **Everything is far faster than real time in batch** (9–27×). Speed alone will not separate these engines for file or short-utterance transcription. Whistle ≈ Moonshine small in speed, 2.2× slower than Moonshine tiny.
2. **Whistle is the lightest by a wide margin**: 124 MB RAM against 328–844 MB, 16.9 MB model against 45–269 MB. It is also more accurate than Moonshine tiny (7.67 % vs 10.47 %, ~27 % fewer errors) with 37 % of the file size.
3. **Moonshine medium and small are the most accurate** (4.87 % / 5.90 %), at 5–7× Whistle's memory.
4. **Live behaviour favours Moonshine on long utterances.** Whistle's streaming mode keeps up with 1 s chunks only for utterances up to ~12 s on this CPU (8 of 42 clips — all ≥10 s — had p95 updates over 1 s; the 44 s clip reached ~1.3 s spikes and a 1.2 s last update, vs 46 ms for Moonshine medium). Moonshine kept up on every clip. This matches Whistle's design (it re-decodes the buffer each chunk). *Hypothesis for Phase 3:* Whistle will do fine if a VAD cuts speech into short utterances (≲10 s) and each is transcribed as a batch.
5. **Timestamps:** Whistle's were ordered and inside the clip on all 42 clips. Moonshine had one out-of-order word pair on 2 clips (`1272-135031-0001`, `-0024`; deterministic and identical across all three sizes — a word starts 0.3–0.45 s after the next word starts, at a line boundary). Fixable by post-processing, but check it if word timing matters. Neither has been checked against hand-aligned ground truth yet.
6. **Vendor ranking reproduces, vendor levels do not.** On LibriSpeech test-clean the vendors report medium 2.17 < small 2.61 < Whistle 4.31 < tiny 4.83; we get the same order (4.87 < 5.90 < 7.67 < 10.47). Absolute errors are roughly 1.8–2.3× the vendor figures for *every* engine, which points at the sample (40 clips from two chapters, 678 words, standard error roughly ±1 point) and the simple normaliser, not at one engine. For example the reference spells a character "Kaliko", all engines write "calico": forgiving that spelling lowers WER by 0.4–0.9 points (Whistle 6.78, tiny 10.03, small 5.16, medium 4.13) and changes no ranking. **We cannot confirm or refute Whistle's 4.31 %** without the full test-clean set (2,620 clips).
7. Load time (≤1.3 s) and first-call overhead (≤0.3 s) are small for all; cold start is not a differentiator on this machine.

Caveats: power state/background load were not controlled; one run of the whole matrix; accuracy is on read audiobook speech, not our use case. Treat differences under ~10 % in speed or ~1 point in WER as noise until repeated.

## 7. Open questions

- Which languages and which audio conditions (headset, laptop mic, phone, call audio) does the module really face? This decides Phase 2's data and whether either engine qualifies.
- Live or batch first? Moonshine's streaming design and Whistle's re-decode design behave very differently as utterances get long.
- Minimum target hardware? Numbers here come from one mid-range 6-core laptop CPU; weaker machines will be slower, and Phase 4's thread sweep (1 thread ≈ 3.5× slower for Whistle) gives a first idea.
- Should the module be able to swap engines at runtime (the adapter interface already allows it) or commit to one?

---

## 8. Rust track (spun out)

Inference runs in native code either way (ONNX Runtime for Moonshine, the Cactus engine for Whistle), so Rust can only remove the Python wrapper around them. A `cProfile` run on this machine put that wrapper at **~7–8 % of transcription time for Moonshine tiny** (list→C copy and result parsing), ~2–3 % for small/medium, and ~0 for Whistle (zero-copy `ctypes`). Expect a latency gain of 0–8 % and none in engine memory; the real wins are operational (one native binary, no interpreter, runtime-loaded engine DLLs).

Both C APIs are small (Cactus 13 functions, Moonshine 48) and ship prebuilt for Windows x64, which made a zero-dependency Rust binding practical. That work became [sayyit](https://github.com/RakinRkz/sayyit), a Windows tray dictation app. This harness stays the judge: a native implementation should match the WER and latency measured here on the same clips.
