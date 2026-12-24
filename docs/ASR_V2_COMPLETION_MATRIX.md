# ASR_V2_COMPLETION_MATRIX

Commit `4bec7dd`, Dec 2026. No completion percentages — explicit statuses only.

## §13 Consolidated matrix
| Requirement | Expected | Actual | Status | Evidence | Remaining action |
|---|---|---|---|---|---|
| GPU admission fail-closed | reject on unverifiable/insufficient VRAM | raises GpuAdmissionError unless FAIL_OPEN | IMPLEMENTED_NOT_RUNTIME_VERIFIED | gpu_scheduler.py:46-72 | run on box |
| All GPU stages gated | ASR+diar+LID+translate+roles | all wrapped in gpu_slot | IMPLEMENTED_NOT_RUNTIME_VERIFIED | runner_v2.py | run on box |
| Dedicated Ollama guard | reject prod/missing endpoint | require_v2_ollama() + test | COMPLETED_AND_VERIFIED (code) | _env.py; test_env_ollama_guard (6/6) | runtime "0 prod hits" on box |
| Wrong-script validator | Latin-dominant Indic → retry, code-mix ok | implemented + 13 tests | COMPLETED_AND_VERIFIED (logic) | quality_validator.py; tests | real-audio confirm in A–E |
| Routing attempt budget | configurable, unavailable≠attempt | V2_MAX_ASR_ATTEMPTS | COMPLETED_AND_VERIFIED (logic) | runner_v2._transcribe_chunk; test_router (6/6) | real-audio |
| Indic Core primary for ml | ml→core first | router table | IMPLEMENTED_NOT_RUNTIME_VERIFIED | router.py | confirm selection in smoke |
| LID + fallbacks | profile/context/explicit/unknown | implemented | IMPLEMENTED_NOT_RUNTIME_VERIFIED | language_profile.py, speechbrain_lid.py | 8kHz accuracy in A–E |
| Diarization graceful fallback | no invented speakers/roles | single-speaker fallback | COMPLETED_AND_VERIFIED (logic) | runner_v2 + test | real-audio |
| Roles V1-contract | {"agent":id,"customer":id} + rich map | _v1_roles + speaker_roles | COMPLETED_AND_VERIFIED (contract test) | test_runner_v2_integration | real-audio |
| Denoise flag effective | off default; filters applied when on | _effective_filters | COMPLETED_AND_VERIFIED (code) | runner_v2, config.py | A–E keeps off |
| Benchmark reproducibility | shared norm + provenance + cohorts | metrics.py + provenance | COMPLETED_AND_VERIFIED (code) | benchmarks/ | dataset counts on box |
| Gemini removed from V2 | no cloud path | deleted + no refs | COMPLETED_AND_VERIFIED | §6 audit | — |
| V1 untouched / V2 dormant | no prod change | 0 V1 diff, no hook | COMPLETED_AND_VERIFIED | git diff | — |
| 47 CPU tests | pass | 47/47 pass | COMPLETED_AND_VERIFIED | test run @4bec7dd | — |
| Nighttime smoke | real-model 2–3 calls | not run (idle gate failed) | NOT_STARTED | box report | run 18:00 UTC |
| Playground config ID | exact config | box-reported (not inspected here) | PARTIALLY_COMPLETED | box table | box re-confirm |
| Experiments A–E | 5 runs | none | NOT_STARTED | — | run on box |
| Playground repro | V2 matches playground | unknown | NOT_VERIFIED | — | A–E |
| Production safety during test | metrics before/during/after | no test ran | NOT_VERIFIED (code isolation only) | git | watchdog during smoke |
| Full Experiment B | gated | not started | NOT_STARTED (correct) | — | approval gate |
| P2 items | deferred | none implemented | DEFERRED_AS_APPROVED | §12 | post-review |
| Ingest security | read-only assessment | assessment doc only | COMPLETED (assessment) | INGEST_SECURITY_ASSESSMENT.md | approved fix later |

## Reported separately
- **Implementation completeness:** P0+P1 code COMPLETE (incl. the registry blocker fix).
- **Automated-test validation:** 47/47 CPU/mocked PASS. No real-model tests.
- **Real-model validation:** NONE (smoke + A–E not run).
- **Accuracy validation:** NONE (NOT_MEASURED).
- **Production readiness:** NOT READY — unvalidated at runtime; P2 rollout blockers open.

## §14 Final verdict (YES / NO / NOT_VERIFIED)
1. All P0 implemented & verified? **PARTIAL** — implemented + CPU-verified; runtime NOT_VERIFIED (no GPU run).
2. All P1 implemented & verified? **PARTIAL** — same.
3. All 47 tests passing? **YES** — 47/47 @ `4bec7dd` (CPU/mocked).
4. Nighttime smoke completed? **NO** — NOT_STARTED (idle gate failed; queued 18:00 UTC).
5. Playground config identified? **PARTIAL** — reported by the box; source not re-inspected here; English is IndicTrans2, not Core.
6. Experiments A–E completed? **NO** — none run.
7. V2 reproduces playground result? **NOT_VERIFIED.**
8. Indic Core selected for Malayalam? **NOT_VERIFIED at runtime** (router says so in code; registry-empty blocker that would have prevented it is now fixed, `4bec7dd`).
9. Automatic language routing correct? **NOT_VERIFIED at runtime** (logic unit-tested only).
10. Speaker attribution + roles correct? **PARTIAL** — V1 contract verified by test; real diarization/roles NOT_VERIFIED.
11. V2 fully local, no Gemini? **YES.**
12. Production protected throughout testing? **NOT_VERIFIED** — no testing ran; code-level V1 isolation YES.
13. Ready to approve full Experiment B? **NO** — gate on a clean smoke + A–E first.
14. Ready to begin P2? **NO** — frozen until smoke + A–E reviewed.
15. What prevents V2 replacing V1 today? **No real-model end-to-end validation (smoke + A–E not run), playground repro unproven, accuracy NOT_MEASURED, and open P2 rollout blockers (ingest SSRF/timeout shared with V1, overlap/role talk-stats, dependency lock file, pinned diarization revision, shadow integration, rollback drill, full API-consumer validation). The empty-registry blocker is fixed (`4bec7dd`) but unproven at runtime.**
