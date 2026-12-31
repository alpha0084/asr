# ASR V2 quality R1/R1a — Box handover

> ## Release candidate (corrected baseline, R1b)
> **Release branch:** `release/asr-v2-quality-r1` — base **`9f69209`** (dashboard `ddacbf7` + ASR
> `5df5110`), merged with the ASR quality candidate `cadaf04`. This is the commit for validation; the
> earlier `fix/asr-v2-quality-r1` lineage lacked the 15 production dashboard/admin/security commits.
> **Ancestry verified** — all of `25760d2` (speaker-label compat), `17ef966` (validated dashboard),
> `ddacbf7`, `5df5110`, `cadaf04`, `9f69209` are ancestors of HEAD.
> **Preserved (verified):** login rate-limit + trusted-proxy (`admin_ratelimit`), CSRF guard
> (`admin_api._csrf_guard` + `jsq` in admin.html), secure cookies (`ADMIN_COOKIE_*`, SameSite=strict),
> dashboard corrections (tz filters, V2 capacity, XSS `jsq`), speaker-label compat (`public.py`), durable
> acquisition + queue (`ingest_status`/`next_attempt_at`), webhook behaviour (`webhook_events`).
> **R1b ringing** replaces the R1a pitch-spread test with Box's validated MEDIAN SPECTRAL PURITY
> (360–500 Hz / f>100, anchor ≥0.98, near ≥0.95 within 60 Hz/3 s). Flags still all default OFF.
> Full CPU **72 + candidate_arms green**, contract **14/14**, admin.html `node --check` OK.
> **P1 (voice evidence for R3)** and **P2 (Malayalam, kept disabled — possible negation reversals)** are
> tracked separately; do not block ringing+baseline validation on them.

---

**Original candidate branch:** `fix/asr-v2-quality-r1`  **Base:** `3f925a0` (quality baseline).
**Status:** implemented + CPU-tested; **NOT deployed, NOT merged to main.** Every item behind its own
switch, **default OFF**. No public API / Rhymecall / webhook / acquisition / queue / schema change; no
Gemini; role resolution unchanged; relaxed-language routing NOT enabled.

Candidate E behaviour is preserved when all new flags are off (default `candidate_config()` =
speaker_v2 / speechbrain / qwen; production selects E via `V2_CANDIDATE=E` env, speakers=2).

## Feature flags (all default OFF)
| Task | Flag(s) | Default |
|---|---|---|
| **R1/R1a** ringing confirm-tone | `V2_RINGBACK_CONFIRM_TONE` (within `V2_RINGBACK_SUPPRESS`); `V2_RING_MIN_CONFIRM_S`=0.30, `V2_RING_NEAR_S`=3.0, `V2_RING_PITCH_TOL_HZ`=60, `V2_RING_PITCH_STD_MAX_HZ`=12, `V2_RING_PURE_BAND_MIN`=0.65, `V2_RING_LEFTOVER_MAX_S`=0.10, `V2_RING_EDGE_TOL_S`=0.02 | off |
| **R2** Malayalam appam/then | `V2_ML_APPAM_FIX`; `V2_ML_FOOD_CUES`="" (comma-sep Malayalam cues — MUST be reviewed) | off |
| **R3** duplicate speech | `V2_DEDUPE_OVERLAP_TURNS`; `V2_DEDUPE_OVERLAP_MIN`=0.5, `_WORD_MIN`=0.5, `_EXCL_MIN`=0.5, `_VOICE_MAX_COS`=0.10, `_MIN_DUR_S`=0.5 | off |

All thresholds configurable and **NOT universally validated**.

## UNCONDITIONAL behaviour changes (inherited from base 3f925a0 — NOT gated)
Disabling the flags above is **not** a full rollback. The base already carries, always-on:
- the **coverage invariant** (`_enforce_coverage`) — chunk clamping trims only padding, never the
  diarized interval;
- the **script-aware translation src_lang** — unknown-LID turns use native-script evidence / recording
  primary, not a forced Malayalam source.
Full rollback = restore the previous production image + configuration.

## Known limitations (do NOT claim complete success)
- **R1a:** speech mixed with LOUD ringing can still be lost (Box worst synthetic 1.4s). No
  complete-speech-preservation claim.
- **R2:** protects only 6/10 genuine food cases; the Malayalam food-cue list must be completed +
  reviewed by a Malayalam speaker before enabling. Not production-ready.
- **R3:** BLOCKED — the independent voice-comparison evidence (diarization embeddings) is not available
  Mac-side, so with the flag on NOTHING is dropped (`dedupe_voice_evidence_unavailable`). Wiring
  pyannote per-turn embeddings is box work. Tests inject a synthetic voice margin only to exercise the
  gate — that is not independent proof of correctness.

## Tests (CPU)
Full suite **60 standalone + candidate_arms green**; Rhymecall contract **14/14**. New suites:
`test_v2_ringback_r1a.py` (10), `test_v2_ml_appam.py` (8), `test_v2_dedupe.py` (8). Run as standalone
scripts (pytest collection breaks on module-level `sys.exit`); `candidate_arms` separately.

## GPU validation (box, isolated, speakers=2)
Per-stage trace + the pipeline result for a recording:
`python -m benchmarks.stage_trace <audio> --speakers 2 --lid --out trace.json`
A/B each flag vs off on the drive-drop + human-reference set, scored on **real transcript accuracy,
speech preservation, speaker attribution, English meaning** — not aggregates:
- R1a: `V2_RINGBACK_SUPPRESS=1 V2_RINGBACK_CONFIRM_TONE=1` → confirm the 39 voice/background spans are
  preserved and the 84 residual ring fragments removed; re-check prod_10 @61.04/101.62s and
  fresh2_4b337ec320f0 @27.38s are no longer cut; watch `ringback_diagnostics`.
- R2: `V2_ML_APPAM_FIX=1 V2_ML_FOOD_CUES=<reviewed>` → native byte-identical; appam/then corrected only
  outside food contexts; `ml_appam_fix_turns` recorded.
- R3: wire pyannote per-turn embeddings → provide the independent voice margin; validate drops only true
  duplicates; `dedupe_diagnostics` reasons.

## Rollback
Set the flags off (reverts R1/R2/R3). For the two unconditional base changes, restore the prior
production image + config. No deployment from this branch.

## Data handling
No customer audio or transcripts are in Git. `stage_trace.py` output and pipeline result dumps contain
transcripts — keep them on the box / a private channel; never commit to the repo.
