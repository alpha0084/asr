# ASR_V2_STRATEGY_COMPLIANCE

Approved-strategy compliance, evidence-based, Dec 2026 @ `c2cda15`. Status legend: ✅ met · 🟡 partial · 🔴 not met · ⚪ not measurable in-repo (no benchmark artifacts here).

| # | Requirement | Actual implementation | Evidence | Status | Gap | Priority |
|---|---|---|---|---|---|---|
| 1 | Local-only inference, no paid API | Gemini fully removed from V2; only self-hosted engines | `c2cda15`; `runner_v2.py:205`; no gemini in V2 graph | ✅ | none | — |
| 2 | Malayalam accuracy | Indic Core primary for ml, Whisper fallback | `router.py:24`; engines real | ⚪ | not benchmarked here | P1 |
| 3 | Hindi / Hinglish | hi→core; hinglish route exists but LID never emits `"hinglish"` | `router.py:25-26`; `language_profile` emits 2-letter codes | 🟡 | hinglish never routed; Flex unreached | P3 |
| 4 | Tamil / Telugu | ta,te→core→large_v3 | `router.py:27-28` | ⚪ | unbenchmarked | P1 |
| 5 | English | whisper_turbo→large_v3 | `router.py:29` | ⚪ | unbenchmarked | P1 |
| 6 | Future Arabic | ar→whisper_large_v3; not forced into Indic | `router.py:31`; trace F | ✅ (routing) ⚪ (accuracy) | untested | P3 |
| 7 | Automatic language ID | SpeechBrain VoxLingua107 + recording/speaker/segment profiling | `speechbrain_lid.py`, `language_profile.py` | 🟡 | 8 kHz accuracy UNVERIFIED; untested | P1 |
| 8 | Genuine language switching | per-chunk LID, but out-of-profile switches rejected | `language_profile.py:96-99`; trace D | 🟡 | genuine brief switch suppressed (precision>recall) | P3 |
| 9 | Speaker-aware chunking | diarization-boundary + greedy same-speaker merge, ≤25/30s, overlap-flagged | `speaker_chunker.py:45-101`; 8 unit tests | ✅ | pause-aware/hybrid planned-only | P4 |
| 10 | Mono diarization | pyannote community-1 reused via adapter | `diarization.py:37-45`; `config.py:17` | 🟡 | revision not pinned; CPU default (V2 sets cuda) | P2 |
| 11 | Overlap handling | detected + flagged, not separated | `diarization.py:25-34`; `has_overlap` | 🟡 | talk_stats double-counts overlap | P2 |
| 12 | Native transcription | preserved, never overwritten; Core native script | `runner_v2.py:154`; `indic_core.py:88,94` | ✅ | — | — |
| 13 | English translation | Qwen (Option B) windowed+capped; en passthrough | `ollama_translator.py`; `router.py:35` | ✅ (wired) ⚪ (quality) | unbenchmarked; IndicTrans2/Whisper-direct are stubs | P1 |
| 14 | Agent/customer attribution | call-level role resolver, 1 LLM call | `role_resolver.py`; `runner_v2.py:167` | 🟡 | **roles output shape breaks `public._role_of`** | P2 |
| 15 | Local fallback | per-chunk candidate walk + quality retry, no cloud | `runner_v2.py:62-87` | 🟡 | validator Latin blind spot; no cross-model arbitration; `candidates[:2]` truncates 3rd | P1/P2 |
| 16 | No Gemini | removed from V2 entirely | `c2cda15`; agent-verified | ✅ | none | — |
| 17 | GPU resource management | gpu_slot (ASR-only) + model_manager LRU | `gpu_scheduler.py`, `model_manager.py` | 🟡 | diarization/LID/Ollama bypass; in-process; falls open; no V1 coordination | P2 |
| 18 | Production isolation | V2 dormant; only config+gitignore changed | `git diff`; `config.py:144-161` | ✅ | prod-Ollama guard is config-only | P2 (hardening) |
| 19 | Dependency isolation | separate images/requirements/Ollama/volumes | `Dockerfile.v2`, `requirements-v2.txt` | 🟡 | no lock file; committed Dockerfile ≠ offline box image | P2 |
| 20 | Benchmarking | asr_bench (Experiment B) + pipeline_bench | `benchmarks/*` | 🟡 | pipeline_bench unnormalized WER, no cache/rev/checksum; `translate_eval` not reused (duplicated) | P1 |
| 21 | Backward compatibility | V1-compatible keys + additive V2 fields | `runner_v2.py:183-203` vs `public.py:12-53` | 🔴 | **`roles` shape incompatible** (nulls speaker roles) | P2 |
| 22 | Observability | per-stage perf (ms, peak VRAM, RTF), model_attempts | `perf.py`; `runner_v2.py:199,201` | ✅ (structure) ⚪ (values) | not measured here | P1 |
| 23 | Security | — | ingest `ingest.py:49-51` | 🔴 | **no timeout/size/SSRF/redirect guard (shared with live V1)** | P2 |
| 24 | Rollback | version flag + additive-only; isolated compose | `config.py:149`; `ROLLBACK_GUIDE.md` | ✅ (design) 🟡 (untested) | drill not run | P2 |
