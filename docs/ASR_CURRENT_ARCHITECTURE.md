# ASR_CURRENT_ARCHITECTURE

**Status:** Phase 0 audit, verified against the live `development` branch (checked out as `feat/asr-v2`), December 2026.
**Method:** full-file reads of the backend by subsystem. Every claim carries a `file:line`. Anything not directly verified in code is in [ASR_PIPELINE_AUDIT.md](ASR_PIPELINE_AUDIT.md) under "Hypotheses".

---

## 1. One-paragraph summary

A FastAPI service accepts a recording URL on an X-API-Key'd public API, enqueues a job in a Postgres-backed queue (the `recordings` table), and a live-resizable in-process thread pool claims it with `FOR UPDATE SKIP LOCKED`. Each job: optionally tries **Gemini first** (capacity-gated, not language-routed), else runs the local pipeline — **download once → ffprobe → 16 kHz mono WAV (+ denoise, on by default) → Silero no-speech gate → faster-whisper `task="transcribe"` (CUDA) → pyannote `community-1` diarization → LLM (Qwen 2.5 7B) speaker-role naming → Qwen translation → talk-stats** — then persists the result and fires a webhook. Summary and analytics are separate, on-demand queued stages, also Qwen.

> Key correction to the project's prior assumptions: production Whisper runs **`task="transcribe"`** then translates with the **local LLM** — it does *not* use Whisper `task="translate"` (the path that scored chrF 54.2 in the finetune eval). Diarization is **already `pyannote/speaker-diarization-community-1`**, not the legacy 3.1 the V2 spec lists as an "upgrade candidate".

---

## 2. Actual execution flow (verified)

```mermaid
flowchart TD
    A[POST /api/v1/tasks<br/>X-API-Key] -->|server.py:166| B[jobs.create_job<br/>jobs.py:68]
    B -->|db.enqueue_recording<br/>db.py:170| Q[(recordings table<br/>status=queued)]
    Q -->|claim_transcribe<br/>FOR UPDATE SKIP LOCKED<br/>db.py:239| W[worker _run_transcribe<br/>jobs.py:405]
    W --> G{GEMINI_LIVE_ROUTING_ENABLED<br/>&& quota.try_reserve?<br/>jobs.py:418}
    G -->|yes, success| GR[transcribe_with_gemini<br/>runner.py:224]
    G -->|no / any error| P[transcribe_only<br/>runner.py:51]
    GR -->|exception| P
    P --> I[Ingesting<br/>ingest.resolve_input<br/>runner.py:75]
    I --> PP[Preprocessing<br/>probe + to_wav 16k + denoise<br/>runner.py:78]
    PP --> V{VAD no-speech gate<br/>speech < 2.0s?<br/>runner.py:89}
    V -->|yes| NS[_no_speech_result<br/>runner.py:29 — returns early]
    V -->|no| T[Transcribing<br/>faster-whisper task=transcribe<br/>transcribe.py:112]
    T --> D[Diarizing<br/>pyannote community-1<br/>diarize.py:30]
    D --> R[Speaker role naming<br/>mode=hybrid: LLM orient<br/>refine_speakers.py:76]
    R --> AS[Assembling<br/>assemble.talk_stats<br/>assemble.py:207]
    AS --> TR[Translating<br/>Qwen 2.5 7B batches of 20<br/>translate.py:50]
    TR --> S[(save result<br/>status=done)]
    S --> WH[webhook 'transcribed'<br/>webhooks.py:59]
    S -.on-demand.-> SUM[summary stage<br/>Qwen — runner.py:287]
    S -.on-demand.-> ANA[analytics stage<br/>Qwen — runner.py:309]
```

### Stage sequence inside `transcribe_only` (runner.py:51-221)
`STAGES = ["Ingesting","Preprocessing","Transcribing","Diarizing","Assembling","Translating"]` (runner.py:26) — note the code also emits an unlisted `"Checking speech"` stage (runner.py:90).

1. **Ingesting** — `ingest.resolve_input(src)` (runner.py:75). Not timed.
2. **Preprocessing** — `probe` + `to_wav(..., clean=AUDIO_CLEANUP, filters=AUDIO_CLEANUP_FILTERS)` + `load_waveform` (runner.py:78-85). Timed.
3. **Checking speech** — Silero gate, only if `VAD_GATE_ENABLED` (runner.py:89-95). Early-returns `_no_speech_result` if `speech_sec < MIN_SPEECH_SECONDS (2.0)` or `speech_segs < MIN_SPEECH_SEGMENTS (1)`.
4. **Transcribing** — `transcribe.transcribe(..., task="transcribe", language=None→auto)` (runner.py:97-103).
5. **Diarizing / role naming** — branch on `speaker_mode` (runner.py:105-171): `hybrid` (default) = pyannote + one LLM "orient" call; `acoustic` = pyannote only; `llm` = per-line LLM labeling.
6. **Translating** — skipped if `same_language(detected, target)`; else Qwen (runner.py:173-185).
7. **Finalize** — build result, `_save(work_dir, result)` (runner.py:187-221).

---

## 3. Components (verified, file:line)

| Concern | Implementation | Key refs |
|---|---|---|
| HTTP API | FastAPI, title "ASR Call Analytics API" v0.5.0 | server.py:62-68 |
| Auth | `X-API-Key` header; `.env` `API_KEY` or SHA-256 of active `api_keys` rows; open-mode when nothing configured | server.py:79-87 |
| Job queue | Postgres `recordings` table (no separate jobs table); per-call `psycopg.connect(..., autocommit=True)`, no pool | db.py:32-33, 50-55 |
| Claiming | `UPDATE ... WHERE id=(SELECT ... status='queued' ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1) RETURNING` | db.py:239-248 |
| Worker pool | single-process, live-resizable thread pool + autoscaler bounded by VRAM/RAM headroom | jobs.py:205-366 |
| Startup recovery | `requeue_running()` flips `running`→`queued` on boot | db.py:285-290, server.py:114-118 |
| Ingestion | `urllib` download-once; http(s) + presigned-S3-as-https; `s3://` rejected | ingest.py:16-55 |
| Preprocess | ffprobe metadata; ffmpeg → 16 kHz mono WAV; denoise chain **on by default** | preprocess.py:16-50, config.py:55-59 |
| VAD gate | Silero (bundled in faster-whisper), fail-open | vad.py:8-22 |
| ASR | faster-whisper (CTranslate2) on CUDA; `task="transcribe"`, `beam_size=5`, `vad_filter=True`, `word_timestamps=True`; fp16 | transcribe.py:107-115 |
| Diarization | `pyannote/speaker-diarization-community-1`, gated (HF_TOKEN), default device `cpu`, cached singleton | diarize.py:30-43, config.py:17,31 |
| Speaker roles | `hybrid` (default): pyannote clusters + 1 LLM "orient" picks Agent | refine_speakers.py:76-101 |
| Translation | **local Qwen 2.5 7B**, 20 turns/batch, native text never overwritten | translate.py:1-53 |
| LLM backend | Ollama, `qwen2.5:7b`, `temperature 0.2, num_ctx 8192`, no timeout | llm.py:7-23, config.py:13 |
| Summary / analytics | separate on-demand queued stages, Qwen | runner.py:287-338, jobs.py:450-471 |
| Webhooks | events `transcribed/summarized/analyzed/error`; `{event,taskId,data}` (data camelCased); HMAC when secret set; durable retry, max 5, exp backoff | webhooks.py:35-124 |
| Gemini | capacity-first: flag + atomic daily quota; any error → Whisper fallback | jobs.py:418-436, gemini_quota.py:32-40 |

---

## 4. Result schema (the V2 backward-compat surface)

`public_result(job)` — **snake_case** (public.py:12-53), returned by GET `/tasks/{id}/result`, legacy GET `/jobs/{id}`, admin.
Keys: `job_id, status, stage, [error], audio_path, filename, language, translated_to, duration_seconds, processing_seconds, roles, speakers, speaker_wise[], full_text, full_text_translated, summary, analytics, no_speech, speech_seconds`.
`speaker_wise[]` item: `{speaker, role, start, end, text, text_translated}` (public.py:34-44).

**camelCase** only on: `POST /tasks` / `/summarize` / `/analyze` responses, and the **webhook `data`** (`webhook_result = _camelize(public_result)`, public.py:71-75). Legacy `POST /jobs` returns snake_case.

> **V2 must preserve both representations exactly** — snake_case on GET/legacy, camelCase on create/stage responses + webhook data; the `speaker_wise` item keys; the `no_speech`/`speech_seconds` flags; scorecard item fields (`category_id, checkpoint_id, met, applicable`).

---

## 5. Configuration & environment (verified defaults)

Loaded from repo-root `.env` (config.py:8). Full table in [ASR_PIPELINE_AUDIT.md §Config]. Highlights:

- `ASR_BACKEND` default `mlx` in code, **compose overrides to `cuda`** (config.py:21, deploy/docker-compose.yml:59).
- `WHISPER_MODEL=large-v3-turbo`, `OLLAMA_MODEL=qwen2.5:7b`, `SPEAKER_MODE=hybrid`, `DIARIZATION_MODEL=pyannote/speaker-diarization-community-1` (config.py:12-17,42).
- `AUDIO_CLEANUP=true` + `AUDIO_CLEANUP_FILTERS=highpass=f=100,afftdn=nf=-25,dynaudnorm=f=200:g=15` (config.py:55-59).
- `VAD_GATE_ENABLED=true`, `MIN_SPEECH_SECONDS=2.0` (config.py:96-97).
- `GEMINI_LIVE_ROUTING_ENABLED=false` default, `GEMINI_DAILY_BUDGET=400` (config.py:134,142).
- `WORKER_CONCURRENCY=3`, `MAX_WORKER_CONCURRENCY=12`, autoscale on (config.py:89,109,115).

## 6. Deployment (deploy/docker-compose.yml, Dockerfile)

Compose project `asr`: **postgres:18** (trust auth, internal network, no published port), **ollama** (`gpus: all`), **app** (built from `deploy/Dockerfile`, `python:3.12-slim`, non-root uid 10001, `gpus: all`, `ASR_BACKEND=cuda`, port `127.0.0.1:5530`, mounts `appdata` + docker.sock), **autoheal**, **cloudflared** (`asr.cnits.co`, profile `tunnel`). CUDA libs via torch `nvidia-*` wheels with baked `LD_LIBRARY_PATH` so CTranslate2 finds `libcublas/libcudnn` (Dockerfile:36-42). HF/whisper caches + recordings under the `appdata` volume (`HF_HOME=/app/data/hf`).

## 7. What does NOT exist today (verified absences)

- **No automated tests** anywhere (only an `eval/` WER/CER harness + `finetune/` sandbox).
- **No dependency pinning** — torch/faster-whisper/pyannote/ctranslate2/transformers are unpinned transitive deps of an unpinned `whisperx`.
- **No language-aware routing** — one ASR engine for all languages; language is auto-detected by Whisper itself (unreliable on Malayalam — see audit).
- **No independent language-ID model, no speaker-aware chunking, no ASR router, no quality validator, no translation router** — all are V2 net-new.
- **No stale-`running` reaper**, no audio-URL idempotency, no LLM/ingest timeouts.
