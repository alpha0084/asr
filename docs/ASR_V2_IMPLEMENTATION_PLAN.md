# ASR_V2_IMPLEMENTATION_PLAN

**Status:** Phase 0 output — proposed plan, pending approval. Branch `feat/asr-v2` (off `development`). Nothing merged/deployed; V1 stays default behind a pipeline-version flag. See [ASR_CURRENT_ARCHITECTURE.md], [ASR_PIPELINE_AUDIT.md], [MODEL_COMPATIBILITY.md].

---

## 1. Proposed V2 pipeline

```mermaid
flowchart TD
    URL[Recording URL] --> API[Public API — unchanged contract]
    API --> Q[(Postgres queue — unchanged)]
    Q --> DL[Download once + SSRF guard + size/timeout]
    DL --> MD[ffprobe metadata]
    MD --> PP[Preprocess 16k mono — denoise OFF by default, configurable]
    PP --> VAD[Silero VAD — speech intervals, not just a gate]
    VAD --> DIA[Acoustic diarization — pyannote community-1 + exclusive output]
    VAD --> LP[Recording-level language profiling — SpeechBrain, multi-window]
    DIA --> CH[SpeakerAwareChunker — 5-25s, speaker-pure, pause-aligned]
    LP --> CH
    CH --> SLID[Segment LID — contextual, reuse recording/speaker profile]
    SLID --> ROUTE{ASR Router — by language + capability + config}
    ROUTE -->|ml/hi/ta/te/kn| CORE[Indic-Transcribe Core — Process A tf5]
    ROUTE -->|code-mixed| FLEX[Indic-Transcribe Flex]
    ROUTE -->|en| TURBO[Whisper Turbo]
    ROUTE -->|ar/unknown| V3[Whisper large-v3]
    CORE --> QV[Quality validator]
    FLEX --> QV
    TURBO --> QV
    V3 --> QV
    QV -->|suspicious| RETRY[Selective retry — alt model, limited]
    RETRY --> QV
    QV -->|ok| NT[Native transcript assembly]
    NT --> TROUTE{Translation Router}
    TROUTE -->|indic| IT2[IndicTrans2 — Process B tf4.38.2]
    TROUTE -->|english| PASS[passthrough]
    TROUTE -->|ar/other| WT[Whisper translate / adapter]
    TROUTE -->|fallback| LLM[Qwen]
    IT2 --> ROLE[Call-level SpeakerRoleResolver — 1 LLM call]
    PASS --> ROLE
    WT --> ROLE
    LLM --> ROLE
    ROLE --> ASM[Conversation assembly + overlap-aware talk-stats]
    ASM --> DB[(Persist — additive schema)]
    DB --> WH[Existing webhook contract]
```

> **UPDATE (final decision): V2 is fully self-hosted — the Gemini quality-fallback was
> removed entirely (not flag-disabled). No V2 path sends audio/transcripts to any paid API.
> Local failures are handled by the per-chunk fallback walk + quality validator only.**

Difference from V1: diarization-first (not after ASR), an **independent LID** feeding a **language-aware router** (not Whisper's own guess), **speaker-aware chunking**, a **quality-validate/retry** loop, and a **translation router** (not mandatory Qwen). Pyannote community-1, the Postgres queue, the webhook/response contracts, and summary/analytics are **kept as-is**.

---

## 2. The transformers split — resolution (the key decision)

Per [MODEL_COMPATIBILITY §0], Indic ASR (tf5/remote-code) and IndicTrans2 (tf4.38.2) can't co-exist in one process. Options:

- **A. Isolate IndicTrans2 in a sidecar process/container (tf 4.38.2)**, called over a thin local RPC. Pros: true IndicTrans2 quality, both engines resident. Cons: a second env/container + IPC; IndicTrans2's known "sir"→"ZAR"/number errors still need guarding.
- **B. Keep translation on the LLM (Qwen) for now**, add IndicTrans2 only as an isolated engine later. Pros: zero new dependency conflict, matches today's working prod. Cons: LLM translation accuracy for Indic is unmeasured.
- **C. Translate with Whisper-large-v3 `task=translate`** for the languages it does well. Pros: no extra process, timestamps align. Cons: not per the spec's Indic route; quality TBD.

**Recommendation:** start the ASR swap with **B** (least risk, isolates one variable — the ASR engine), and benchmark **A vs B vs C** in Phase 5 before committing a translation engine. This avoids coupling the (high-value) ASR improvement to the (high-risk) IndicTrans2 integration.

---

## 3. Module organization (additive; reuse existing where possible)

Keep `backend/pipeline/*`. Add `backend/engines/{asr,language,speaker,translation}/` with a `base.py` + `registry.py` + `router.py` each, and `backend/infrastructure/{model_manager,gpu_scheduler,audio_cache}.py`. `ModelManager`: lazy load, persistent residency, warm-up, VRAM monitoring, OOM handling, **dependency isolation via separate worker process for IndicTrans2**. Reuse the existing `metrics.py` headroom logic for the GPU scheduler.

---

## 4. Phased plan (maps to spec §39; each phase gated by approval)

1. **Phase 1 — instrument & baseline.** Add per-stage timing + peak-VRAM + RTF to the result `performance` block; measure V1 on real calls. No behavior change.
2. **Phase 2 — adapter interface + engines.** `BaseASREngine`, registry, `ModelManager`. Integrate Core (verify tf5 on box first), keep Turbo, add large-v3. **Approval gate: model downloads + license verification.**
3. **Phase 3 — LID + router.** SpeechBrain LID (recording/speaker/segment), configurable language-aware router.
4. **Phase 4 — diarization-first + chunker.** `SpeakerAwareChunker`, overlap handling, timestamp-source tracking. Benchmark speaker-first vs hybrid.
5. **Phase 5 — translation router + role resolver.** Decide A/B/C from §2 on evidence; call-level `SpeakerRoleResolver`.
6. **Phase 6 — quality validator, retries, GPU scheduler, observability.**
7. **Phase 7 — ~~Gemini quality-fallback~~ REMOVED.** Final decision: V2 is fully self-hosted, no paid-API path. The Gemini fallback module was deleted; local failures rely on the per-chunk fallback walk + quality validator. (V1's own Gemini is untouched.)
8. **Phase 8 — benchmark V1 vs V2, shadow, canary, rollout.**

---

## 5. Backward compatibility (hard requirement)

- Preserve: public API paths + X-API-Key; `recordings` queue + statuses; webhook events/payload (snake_case `public_result`, camelCased webhook `data`); `speaker_wise` item keys; `no_speech`/`speech_seconds`; scorecard item fields; summary/analytics.
- Additive DB migrations only; reversible.
- `ASR_PIPELINE_VERSION=v1` default, `ASR_V2_ENABLED=false`, `ASR_SHADOW_MODE=false`. Instant rollback with no destructive migration.
- V2 adds fields (segment `language`, `asrEngine`, `translationEngine`, `timestampSource`, `qualityWarnings`, `modelAttempts`, richer `performance`) behind the version flag — never removing V1 keys.

---

## 6. GPU resource estimates — **ESTIMATES until measured on the box (RTX 5090, 32 GB)**

Dev box is a 5090/32 GB; **production hardware not yet confirmed** (spec §28). Rough residency (unverified, Phase 1 will measure peak VRAM):

| Model | Est. VRAM | Notes |
|---|---|---|
| Whisper large-v3 (CT2, fp16) | ~3 GB | |
| Whisper turbo (CT2, fp16) | ~1.5 GB | |
| Indic-Transcribe Core (bf16) | ~3-4 GB | unverified |
| pyannote community-1 | <1 GB | currently CPU by default |
| SpeechBrain ECAPA | <0.5 GB | |
| IndicTrans2 1B | ~4-5 GB | in isolated tf4 process |
| Qwen 2.5 7B (Ollama) | ~5-8 GB | already resident |

Keeping Core + Whisper(s) + pyannote + LID + Qwen co-resident is **plausible on 32 GB but must be validated**; IndicTrans2's process adds pressure. The existing autoscaler already bounds concurrency by live VRAM headroom (`metrics.headroom()`), which the GPU scheduler should extend to per-model residency. **No bottleneck or capacity claim is made without Phase-1 profiling.**

---

## 7. Decisions needed before Phase 2
1. Translation strategy start point — **A/B/C** (§2); recommendation B.
2. Routing target — replace Whisper, or Core-primary with Whisper fallback? All self-hosted; no Gemini. (routing table is candidates, decided by benchmarks).
3. Confirm production hardware (may differ from the 5090 dev box).
4. Rotate + provision a single HF token with all four gated licenses accepted.
5. Denoise default — flip `AUDIO_CLEANUP` to off and benchmark, or keep (spec §8 says off-by-default + benchmark).
