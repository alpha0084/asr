# ASR V2 audio-quality candidate — Box handover

**Branch:** `fix/asr-v2-audio-quality`  **Base:** frozen production `25760d2` (pipeline == `6140a24`).
**Status:** implemented + CPU-tested on the Mac; **NOT deployed**. Deployment requires independent GPU
quality validation (A0–A5 on identical audio) and explicit approval.

> ## Revision 3 — candidate `2726fc6` (for the GPU window)
> Box's 99-call CPU validation of `0483dc7`: ringing-to-speaker **256→25s**, duplicate audio
> **1281→0s**, baseline equivalence **99/99**, candidate E confirmed — but a new critical defect:
> ~35s (3 calls) / 13s (4 historical) of **quiet-speaker audio present in the exclusive diarization
> output disappeared during chunk construction**.
> **Root cause:** `_clamp_to_speech` in the playground (candidate-E) chunker could pull a chunk bound
> INSIDE the diarized interval when VAD missed a quiet speaker (or caught only a neighbour's edge bleed)
> → real speaker audio trimmed. **Fix:** a coverage invariant (`_enforce_coverage`, both chunkers) — the
> diarized interval is always fully covered; clamping may trim only the PADDING, never the interval;
> chunk kept within the ASR limit by trimming padding back toward the interval. Quiet speech / short
> greetings / first words preserved; zero cross-speaker duplication maintained. New diagnostic
> `coverage_loss()` → runner warning `chunk_coverage_loss_s:<n>` flags any unexplained loss per recording.
> Short-overlap recovery stays default-OFF; role resolver / models / language guard unchanged.
> Tests: `test_v2_speech_preservation.py` (6) + corrected playground-chunking test; full CPU 55 +
> candidate_arms green, contract 14/14. **Validate A2 (exclusive) on the affected calls — expect
> `chunk_coverage_loss_s` ~0 and the ~35s/13s restored with duplicate audio still 0.**

> ## Revision 2 — resolves the CPU NO-GO on `0dca827`
> Production is **`V2_CANDIDATE=E` = playground chunker + core LID + indictrans2** (not the config.py
> `speaker_v2` defaults), so Rev-1 corrections mostly hit the wrong path. Fixes (commit `5f19b1b`):
>
> | Box finding | Root cause | Fix | Proof (CPU) |
> |---|---|---|---|
> | ringback turns 75→**106** | removing only tonal frames left inter-ring silences as separate fragments → extra hallucinated turns | bridge tones across no-speech gaps (`V2_RING_MAX_BRIDGE_S=6`) → remove the whole ring region as one block; never bridge across speech | `test_ring_cadence_not_fragmented`, `test_ring_bridge_respects_speech_gap` |
> | pause-aware **no effect** | flag only touched `speaker_v2`; production uses the playground splitter, which ALREADY quiet-cuts | confirmed production quiet-cuts; integration test proves it, and that the splitter choice changes boundaries | `test_production_splitter_quiet_vs_fixed` |
> | duplicate audio 353→**13s** residual | `strict_boundaries` wasn't passed to the playground chunker | `chunk_speakers_playground(strict_boundaries=…)` wired on the production path | `test_playground_strict_removes_cross_speaker_overlap` |
> | short-utterance retention 94%→**74%** | exclusive partition drops the non-dominant speaker in overlaps (genuine backchannels) | MEASURE dropped shorts (`exclusive_short_overlap_dropped:N`); optional bounded recovery `V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S` restores only SHORT backchannels; `hi<=lo` fallback stops strict clamping zeroing a short turn | `test_short_overlap_drop_is_measured`, `test_short_overlap_recovered_when_enabled`, `test_long_overlap_not_recovered` |
>
> New switches/diagnostics: `V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S` (default 0 = measure only, no restore),
> `V2_RING_MAX_BRIDGE_S` (6s). Warnings: `exclusive_short_overlap_dropped/recovered`, `ringback_suppressed_s`.
> **Candidate head is now `5f19b1b`** (code) — the branch head includes this handover doc.
> Role resolver still unchanged (P4). Measure false-ring DURATION + short-drop COUNTS on CPU/chunk level
> before GPU validation; hallucinated-word counts still need GPU.

Every correction is behind an **independent config switch, default OFF**, so the branch's default
behaviour is byte-identical to `25760d2` (experiment A0). Enable per arm with env vars.

## Commits (one per correction, independently testable)

| Commit | Correction | Flag | Files |
|---|---|---|---|
| `e8588fb` | **P0-A** exclusive diarization + strict chunk attribution (no interval under 2 speakers; strict padding; talk-time consistent; overlap loss measured) | `V2_EXCLUSIVE_DIARIZATION` | diarize.py, engines/speaker/diarization.py, speaker_chunker.py, runner_v2.py, config.py |
| `ec50d50` | **P0-B** ringback suppression (tone+VAD; drop confirmed ring only; preserve greeting/IVR/first-words; no fixed trim) | `V2_RINGBACK_SUPPRESS` | pipeline/toneguard.py (new), runner_v2.py |
| `db129f3` | **P0-C** short-turn language guard (don't route short/uncertain turns to English by inherited speaker language on non-English calls; auto-detect instead) | `V2_SHORT_TURN_LANG_GUARD` | engines/language/language_profile.py |
| `b3889c4` | **P0-D** pause-aware splitting (quiet-cut instead of fixed 25s; respects speaker boundaries + ASR limit) | `V2_PAUSE_AWARE_SPLIT` | speaker_chunker.py (param), runner_v2.py |

Note: the **B2 padding-leak** correction is folded into P0-A (`strict_boundaries`, activated by
`V2_EXCLUSIVE_DIARIZATION`) because padding leakage is only safely correctable alongside the exclusive
partition — there is no separate padding flag. **B3 (role collapse) is NOT fixed** here; the Qwen role
resolver is unchanged, to be re-evaluated after A1–A4 (per instruction).

## Configuration matrix (env vars; all default off)

| Arm | Env | Isolates |
|---|---|---|
| **A0** | *(none)* | baseline = `25760d2` |
| **A1** | `V2_RINGBACK_SUPPRESS=1` | ringback hallucinations |
| **A2** | `V2_EXCLUSIVE_DIARIZATION=1` | overlap duplication + padding leak (B1+B2) |
| **A-C** | `V2_SHORT_TURN_LANG_GUARD=1` | short-turn English mis-routing |
| **A4** | `V2_PAUSE_AWARE_SPLIT=1` | mid-word cuts |
| **A5** | all four `=1` | combined, interactions |

Tunable tone thresholds (P0-B): `V2_TONE_BAND_LOW_HZ` (380), `V2_TONE_BAND_HIGH_HZ` (480),
`V2_TONE_BAND_ENERGY_MIN` (0.6), `V2_TONE_FLATNESS_MAX` (0.25). Prereq: the installed pyannote must
expose an exclusive diarization output for A2 (community-1 does; if absent the runner logs and falls
back to regular segments — A2 then behaves as A0 for chunking).

New per-recording diagnostics (warnings, additive — no contract change): `ringback_suppressed_s:<n>`,
`exclusive_diarization_overlap_reassigned_s:<n>`; per-chunk routing already carries `short_turn_autodetect`.

## Test instructions

CPU regression (any host; standalone scripts — pytest collection breaks on module-level `sys.exit`):
```bash
source .venv/bin/activate
for f in tests/test_*.py; do [ "$f" = "tests/test_candidate_arms_e2e.py" ] && continue; \
  python "$f" >/dev/null 2>&1 && echo "ok $f" || echo "FAIL $f"; done
python tests/test_candidate_arms_e2e.py          # run separately
```
Expected: all green (54 files). New defect suites:
`test_v2_exclusive_diarization.py` (6), `test_v2_ringback_suppress.py` (6),
`test_v2_short_turn_lang.py` (6), `test_v2_pause_aware_split.py` (4). Rhymecall contract:
`test_rhymecall_contract.py` (14/14). No public-API/webhook/Rhymecall/schema/model/acquisition change;
no Gemini.

GPU A/B validation (Box, isolated V2 container, after approval): run the **same recordings** through
A0–A5 and compare per `docs/ASR_V2_QUALITY_EXPERIMENTS.md` metrics — speech preservation, duplication,
speaker attribution, native WER/CER, English chrF/BLEU, role accuracy, throughput. A0 must reproduce
current output (flags truly off). Do not promote a flag to default on a single metric.

## Candidate commit for Box
`b3889c4` (branch `fix/asr-v2-audio-quality`, head). Preserve `25760d2` and dashboard `17ef966`.
