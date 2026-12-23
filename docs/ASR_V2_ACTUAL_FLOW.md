# ASR_V2_ACTUAL_FLOW

Traced from the actual code (`backend/pipeline/runner_v2.py:90-209`), Dec 2026. `transcribe_only_v2` is **not wired into `jobs.py`** — only callers are `benchmarks/pipeline_bench.py` and `pipeline/shadow.py:run_shadow` (which itself has **zero callers**). All stages run **real inference** (no stubs in the live path).

## Stage sequence (file:line)
| # | Stage | Lines | Call | Real/stub | Error/fallback |
|---|---|---|---|---|---|
| 0 | Ingesting | 108-109 | `ingest.resolve_input` | REAL | raises propagate (no fallback) |
| 1 | Preprocessing | 111-116 | `preprocess.probe`→`to_wav(clean=ASR_V2_AUDIO_CLEANUP)`→`load_waveform` | REAL | raises propagate; **`filters=` not passed → denoise inert** |
| 2 | Checking speech | 118-122 | `vad.speech_stats` | REAL (Silero) | fail-open; `<MIN_SPEECH_SECONDS`→early `_no_speech_result`; **`MIN_SPEECH_SEGMENTS` not enforced** (count discarded) |
| 3 | Diarizing | 124-128 | `engines.speaker.diarization.diarize`→V1 pyannote | REAL | **raises if no HF_TOKEN — aborts job** |
| 4 | Profiling language | 130-136 | `_get_lid()`+`build_recording_profile` | REAL (SpeechBrain) | **LID load failure aborts job** |
| 5 | Chunking | 138-139 | `speaker_chunker.chunk_speakers` | REAL (deterministic) | — |
| 6 | Transcribing | 141-158 | per chunk: `segment_language` + `_transcribe_chunk` (route walk, GPU slot, validate, 1 retry) | REAL | per-chunk: empty text + `all_engines_failed`, never raises |
| 7 | Translating | 160-163 | `_translate_turns`→translation router (Qwen) | REAL (Ollama) | try/except → per-turn `translation_failed`; native kept |
| 8 | Assembling | 165-178 | `role_resolver.resolve_roles` + `assemble.talk_stats` + `perf.finalize` | REAL | roles never raise (→UNKNOWN) |
| — | build+return | 180-209 | V1-compatible dict + additive V2 fields | — | — |

## Mermaid (actual)
```mermaid
sequenceDiagram
    participant C as Caller (shadow/bench ONLY)
    participant R as transcribe_only_v2
    participant I as ingest
    participant P as preprocess
    participant V as vad(Silero)
    participant D as diarization→pyannote
    participant L as SpeechBrain LID
    participant K as speaker_chunker
    participant RT as asr.router
    participant E as ASR engine (gpu_slot+model_manager)
    participant QV as quality_validator
    participant TR as translation→Ollama Qwen (ollama-v2)
    participant RR as role_resolver→Ollama (ollama-v2)
    participant A as assemble.talk_stats
    C->>R: transcribe_only_v2(src)
    R->>I: resolve_input
    R->>P: probe+to_wav(16k,denoise OFF)+load_waveform
    R->>V: speech_stats
    alt speech < MIN_SPEECH_SECONDS
        R-->>C: _no_speech_result (early return)
    end
    R->>D: diarize (raises if no HF_TOKEN)
    R->>L: build_recording_profile
    R->>K: chunk_speakers
    loop each chunk
        R->>L: segment_language (unless language override)
        R->>RT: route(seg_lang)
        loop candidates[:2]
            R->>E: gpu_slot + get_asr + transcribe
            R->>QV: validate → ok|retry|(failed:dead)
        end
    end
    R->>TR: _translate_turns (try/except)
    R->>RR: resolve_roles (never raises)
    R->>A: talk_stats(diar segments)
    R-->>C: V1-compatible result + V2 fields
```

## Dead / unreachable code
- `shadow.run_shadow` — **zero callers**.
- `runner_v2` `on_progress` param — never used; module `STAGES` list — never referenced.
- `assemble.assign_speakers/build_turns/dedupe_overlapping_segments/_smooth_runs/...` — V1 helpers, V2 uses only `talk_stats`.
- `model_manager.touch()` — never called.
- Router `hinglish` row + `indic_flex` — LID only emits 2-letter codes, never `"hinglish"`, so Flex is never routed in the live path; `candidates[:2]` also truncates the 3rd candidate.
- `indictrans2.py` / `whisper_translate.py` — present, not in `_TRANSLATORS` (`translation/router.py:21`).
- `quality_validator` `failed` status — defined, never assigned.
- `_env.asr_backend()` default `"cuda"` vs `config.ASR_BACKEND` default `"mlx"` — V2 has no MLX path (non-cuda → CPU silently).

## Per-chunk routing traces (HYPOTHETICAL — code-predicted, NOT measured)
| Case | Routing language | Engine | Note |
|---|---|---|---|
| A ml call, 300ms ack misdetected Telugu | **ml** (context) | indic_core→large_v3 | <0.5s→UNKNOWN + ≥2-vote gate ⇒ Telugu suppressed ✓ |
| B ml call, 15s English | **en** (lid) | whisper_turbo→large_v3 | en always accepted ✓ |
| C Hindi-English code-mixed | **hi** or **en** (dominant) | hi→core / en→turbo | one dominant code; no per-word switch; `hinglish` never emitted |
| D ml→Tamil one sentence | **ml** (context) | indic_core | genuine switch **suppressed** (ta not in profile) — recall cost |
| E English call misdetected ml | **en** (context) | whisper_turbo | spurious ml rejected ✓ (unless ml clears ≥2/25%) |
| F Arabic call | **ar** | whisper_large_v3 | not forced into Indic ✓ |
| G unknown | **unknown** | whisper_large_v3 | but `language_profile` surfaces `["en"]` (misleading field) |

Traces reflect `language_profile.py:24-126` + `router.py:23-53`. D is an intentional precision-over-recall casualty of the out-of-profile rejection rule.
