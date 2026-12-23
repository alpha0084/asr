# LANGUAGE_ROUTING

**Status:** Phase 2 — approved candidate policy (final routing decided by benchmarks, spec §10/§19). Implemented in `backend/engines/asr/router.py`; every route is config-overridable, not hardcoded at call sites.

## Independent LID feeds the router
We do not trust any single ASR model's internal LID for routing (spec §13). `backend/engines/language/speechbrain_lid.py` (VoxLingua107, ungated) provides recording-, speaker-, and segment-level language at three granularities (`language_profile.py`), with an explicit `unknown` state and context fallback for short/low-confidence chunks. The router receives a **dominant** language code per speaker-aware chunk — never per-word — so code-mixed Indic+English stays on one engine.

## Routing table (candidate)
| Language | Primary | Fallback |
|---|---|---|
| Malayalam `ml` | indic_core | whisper_large_v3 |
| Hindi `hi` | indic_core | whisper_large_v3 |
| Hinglish | indic_core | indic_flex → whisper_large_v3 |
| Tamil `ta` | indic_core | whisper_large_v3 |
| Telugu `te` | indic_core | whisper_large_v3 |
| Kannada `kn` / other Indic | indic_core | whisper_large_v3 |
| English `en` | whisper_turbo | whisper_large_v3 |
| Indian-accented English `accented_en` | whisper_turbo | indic_core |
| Arabic `ar` | whisper_large_v3 | future Arabic model |
| Unknown | (re-evaluate) whisper_large_v3 | configurable |

## Walk semantics
The router returns an ordered candidate list. The caller tries the next engine when one is **unavailable** (registry load failure — e.g. Core's gated/tf5 load fails) or when the **quality validator** (Phase 6) rejects the primary's output. Engines refuse capabilities they lack rather than faking them (e.g. whisper_turbo refuses `translate`).

## Known nuances (handled, not assumed)
- "Indian-accented English" is not a separate LID class; `accented_en` is selected only on an upstream signal (speaker profile / low Whisper confidence), else plain `en` → turbo.
- Arabic and other unsupported-by-Indic languages are **never** forced into an Indic label (spec §13).
- `unknown` triggers a language re-evaluation pass before falling to Whisper large-v3.
