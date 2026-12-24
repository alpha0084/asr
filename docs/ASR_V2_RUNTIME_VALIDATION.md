# ASR_V2_RUNTIME_VALIDATION

Commit `4bec7dd`, Dec 2026. Records the status of real-model runtime validation. **Current status: NOT_STARTED.** No fabricated runtime values.

## Nighttime GPU smoke — NOT_STARTED
Per the box's last report:
- Idle gate **FAILED** during production hours (05:25 UTC / 09:25 local; V1 busy, 8 tasks in 30 min; V1 + tunnel healthy).
- Nothing built or run; box only pulled `4bec7dd` baseline and read files.
- An idle-gated check is **queued for 18:00 UTC** (22:00 local) to fire once production is quiet ≥30 min (historically near-idle after ~15:00 UTC).

Therefore all of the following are **NOT_VERIFIED**:
- Execution date/commit/image, GPU hardware, pre-run VRAM/queue/API/tunnel/watchdog state.
- Per-recording: detected language, recording/speaker/segment language decisions, ASR engine per chunk, native transcript, English translation, speaker count + attribution availability, V1 roles output, quality warnings, model_attempts, overlap info, per-stage + total time, RTF, peak VRAM.
- Whether real Core/Whisper/pyannote/SpeechBrain/Qwen inference actually ran.

## What must hold on the box run (pre-flight, from the approved plan)
Abort unless: prod queue idle + no active jobs + no recent incoming; `/healthz` + tunnel healthy; ≥14 GB free VRAM (conservative floor, not proof); `ollama-v2` up with qwen2.5:7b; disk ok. `V2_GPU_FAIL_OPEN` unset (admission fail-closed — verify a deliberate over-estimate raises `GpuAdmissionError`). Watchdog on; stop all V2 on any V1/tunnel/VRAM uncertainty. Commit under test recorded = `4bec7dd`.

## Known runtime risk flagged by the box (not a blocker to running)
GPU admission needs ~7.6 GB free (ollama est 5600 + reserve 2000) before translation/roles. In the idle window V1's Qwen should be unloaded (KEEP_ALIVE 5m) leaving ample VRAM; if it still trips, translation/roles are skipped with `translation_skipped:gpu_admission` / role `gpu_admission_skipped` — that is the fail-closed guard protecting production and must be reported, not worked around. Not tuned during the freeze.

## Production safety during testing — NOT_VERIFIED
No testing has run, so there are no before/during/after production metrics. Code-level isolation is VERIFIED (V1 files unchanged, V2 dormant, dedicated-Ollama code guard), but **zero-impact cannot be claimed without the watchdog metrics from an actual run.**

## Next
Box runs the 18:00 UTC idle-gated smoke (2–3 calls) + A–E on `4bec7dd`, then STOPS and reports. Fill `ASR_V2_PLAYGROUND_COMPARISON.md` + this doc with measured values. Full Experiment B stays gated.
