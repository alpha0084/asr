# ASR V2 — Release Candidate

**Branch:** `feat/asr-v2`   **RC HEAD:** `d0f3532`   **Pipeline:** fully self-hosted (Indic-Transcribe Core + Whisper + Qwen via dedicated Ollama). **No Gemini / no paid fallback.**

V2 is **activation-gated and default-OFF**: the production image can be deployed with V2 code resident while the box keeps serving V1, and is flipped to V2 only via environment flags after the gates pass. Rollback is a one-line env change + redeploy.

---

## 1. What changed since the last green build (defect ledger)

| Area | Commit(s) |
|---|---|
| Real Indic-Core batch inference (11 confirmed defects) | `8271931`, `e4f096c` |
| Batch rule corrections (`_is_looping`, VRAM/sec=2, compose exposure) + transient-admission registry fix | `422f116` |
| Translation completeness gate + bounded retry | `b376f07`, `a092662`, `f63dc1c`, `5879bb1` |
| Summary/scorecard success gate | `9a4b989` |
| **Requeue durability (psycopg dict adapt)** + retranscribe counter reset | `9d25e0d` |
| Chronological speaker-role prompt (P0.17) | `d9907e4` |
| GPU admission: idle-eviction + prompt refusal + delayed retry (P0.14 Priority 2) | `0a0ec7d` |
| Alternate-engine ASR recovery + completeness gate (P0.16) | `0043a98` |
| **RC hardening:** partial-reclaim prompt refusal, transient conn/5xx, bounded lock order | `cdfe00a` |
| **P0.18:** silence vs unresolved-speech classification (VAD evidence); `_engine_from_label` recovery-suffix | `d0f3532` |

**CPU test suite: 169 passing.** Real-PostgreSQL integration: 28 scenarios (run on the box; skip without `TEST_DATABASE_URL`).

---

## 2. Configuration (all env; safe defaults shown)

### Activation (default-OFF — the flip)
| Var | Default | Notes |
|---|---|---|
| `ASR_PIPELINE_VERSION` | `v1` | set `v2` to activate |
| `ASR_V2_ENABLED` | `false` | set `true` to activate. Only `(v1,false)` and `(v2,true)` are valid — any other combo fails closed (`PipelineConfigError`) rather than silently running V1 |

### Recording preservation (Strategy A)
| Var | Default | Notes |
|---|---|---|
| `V2_DURABLE_INGEST` | `true` (image) | startup **refuses** to run V2 without it — recordings are captured before URLs expire |
| `V2_SYNC_ACQUIRE_AT_ACCEPT` | `false` | async acquisition off the request path (production default) |
| `V2_SYNC_ACQUIRE_TIMEOUT_S` | `8` | tight cap if sync acquire is enabled |

### Primary-engine readiness
| Var | Default | Notes |
|---|---|---|
| `V2_REQUIRE_PRIMARY` | `true` | workers won't claim jobs if Indic Core is unusable (no silent Whisper-for-Malayalam) |
| `V2_PRIMARY_FULL_READINESS` | `true` (image) | load+init Core **weights** at startup; missing/corrupt weights block activation |

### Bounded Indic-Core batching (stays OFF in prod until Box validates 16)
| Var | Default | Notes |
|---|---|---|
| `V2_INDIC_BATCH_SIZE` | `1` | **1 = existing sequential path (zero behavior change).** Candidate: `16` |
| `V2_INDIC_BATCH_BASE_VRAM_MB` | `1200` | admission base (residency headroom) |
| `V2_INDIC_BATCH_VRAM_MB_PER_CHUNK` | `50` | per-row estimate |
| `V2_INDIC_BATCH_VRAM_MB_PER_CHUNK_SECOND` | `2` | per-row × padded-seconds (Box-measured) |

### Lifecycle completeness / retries
| Var | Default | Notes |
|---|---|---|
| `V2_TRANSLATE_MAX_ATTEMPTS` | `3` | bounded requeue for transient English-translation failures |
| `V2_ADMISSION_MAX_REQUEUES` | `10` | bounded requeue when the primary can't be GPU-admitted |
| `V2_RETRY_BACKOFF_BASE_S` / `_MAX_S` | `30` / `300` | delayed-retry spacing (`next_attempt_at`) |
| `V2_MAX_ASR_ATTEMPTS` | `2` | per-chunk primary attempt budget |
| `V2_MAX_ASR_RECOVERY_ATTEMPTS` | `2` | extra alternate-engine recovery attempts for failed/rejected speech |

### GPU admission / residency
| Var | Default | Notes |
|---|---|---|
| `V2_GPU_RESERVE_MB` | `2000` | always kept free for production |
| `V2_GPU_MAX_WAIT_S` | `120` | lock-wait ceiling (post-lock shortfalls now refuse promptly via reclaim) |
| `V2_GPU_FAIL_OPEN` | unset | **leave unset → admission stays fail-closed** |
| `V2_MAX_RESIDENT_ENGINES` | `2` | ASR residency cap |
| `V2_PINNED_ENGINES` | `indic_core` | never evicted |
| `V2_RECLAIM_LOCK_WAIT_S` | `5` | bounded lock wait in reclaim (deadlock-safe) |
| `V2_WORKER_CONCURRENCY` | `1` | V2 worker ceiling (serialized GPU) |

### Dedicated LLM (translation/summary/analytics)
| Var | Default | Notes |
|---|---|---|
| `OLLAMA_HOST` | — | **must point at `ollama-v2:11434`** (dedicated), never production Ollama |
| `OLLAMA_MODEL` | `qwen2.5:7b` | |

---

## 3. Migration / deploy (on the box)

Merge the base + V2-prod override so the existing `pgdata`/`appdata` (queue backlog + model caches) carry over unchanged. DB schema is **idempotent** (`db.init_db()` runs `CREATE TABLE/ADD COLUMN IF NOT EXISTS` — 33 statements; no destructive migration, no manual SQL). The retry columns (`next_attempt_at`, `request_params` jsonb) already exist.

**Production invariants (use these exactly):**
- **Compose project name:** always `-p asr` (so the stack maps onto the existing `asr_*` volumes/containers — a different/implicit project name forks a new empty stack and strips the queue + caches).
- **Production env file:** `deploy/.env` in the compose project directory on the box — auto-loaded by `docker compose`. **Persist activation + batch configuration there** (not just inline shell), so a restart/redeploy keeps V2 active with the validated settings. Minimum keys once activated:
  ```ini
  # deploy/.env  (production)
  ASR_PIPELINE_VERSION=v2
  ASR_V2_ENABLED=true
  V2_DURABLE_INGEST=true
  V2_REQUIRE_PRIMARY=true
  V2_PRIMARY_FULL_READINESS=true
  V2_INDIC_BATCH_SIZE=1            # raise to 16 ONLY after Box validates on GPU
  V2_INDIC_BATCH_VRAM_MB_PER_CHUNK_SECOND=2
  OLLAMA_HOST=ollama-v2:11434
  OLLAMA_MODEL=qwen2.5:7b
  ```

**MANDATORY model seeding BEFORE activation** — V2 refuses to start / will stall admission if the weights aren't present. Seed and verify all three, then activate:
```bash
# Qwen into the DEDICATED ollama-v2 volume (translation/summary/analytics):
docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml \
  exec ollama-v2 ollama pull qwen2.5:7b
docker compose -p asr ... exec ollama-v2 ollama list     # verify qwen2.5:7b present

# Indic-Transcribe Core + Whisper weights must be present in the mounted model cache (gated HF snapshot).
# Verify Core is fully ready (weights load) — V2_PRIMARY_FULL_READINESS makes this a startup gate:
docker compose -p asr ... exec app python -c "from backend.engines.asr import indic_core as c; c._IndicTranscribeEngine('indic_core','bodhan-ai/indic-transcribe-core',False).assert_primary_ready(full=True); print('core OK')"
```

```bash
# Step 0 — build the V2 image + dedicated Ollama, V2 still OFF (durable ingest begins preserving audio):
V2_DURABLE_INGEST=true ASR_V2_ENABLED=false \
  docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d --build app ollama-v2

# Step 1 — seed + verify models (see "MANDATORY model seeding" above). Do NOT proceed until all three verify.

# Step 2 — ACTIVATE V2 after the gates pass (set the keys in deploy/.env, then redeploy `app`):
docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```

**Verify after activation:** `/health` (uptime reset), a known recording transcribes end-to-end with native + English, `speaker_roles` present, `result.transcription.complete == true` and `result.translation.complete == true`, and no recording stuck in `running`.

**Enabling optimized batching (only after Box validates size 16 on GPU):** set `V2_INDIC_BATCH_SIZE=16` in `deploy/.env`, then
```bash
docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app   # no rebuild needed
```

---

## 4. Rollback

Two options, both leave the queue + volumes intact:

**A. Flag rollback (same image, fastest).** Restore the V1 environment in `deploy/.env` and redeploy:
```ini
# deploy/.env — restore V1 flags (edit in place; don't just override inline, or a later restart re-activates V2)
ASR_PIPELINE_VERSION=v1
ASR_V2_ENABLED=false
# V2_DURABLE_INGEST may stay true (harmless under V1); all other V2_* keys are ignored by V1.
```
```bash
docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```

**B. Image rollback (last known-good maintenance image).** Pin `app` to the verified image and redeploy with V1 flags:
```bash
# verified-good rollback image:
ASR_APP_IMAGE=asr-app:maint-c13ee74 \
  docker compose -p asr -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
# (or set `image: asr-app:maint-c13ee74` for the app service, then `up -d app`)
```

- **Always restore the V1 flags** (`ASR_PIPELINE_VERSION=v1`, `ASR_V2_ENABLED=false`) in `deploy/.env` as part of rollback — the fail-closed startup guard only permits `(v1,false)` or `(v2,true)`, so a half-reverted env refuses to start rather than silently mis-run.
- No schema down-migration is needed — the additive columns are ignored by V1.
- In-flight V2 requeues (`next_attempt_at`) are inert under V1; `requeue_running()` on restart returns any interrupted `running` row to `queued`.
- Recordings already captured to `data/recordings/<tenant>/` are preserved regardless of pipeline.

---

## 5. Release gates (must hold before the flip)

- **G1** No material accuracy regression vs the frozen baselines (native WER/CER, English chrF, role accuracy ≥ 81.7 / 89.6 / 62.9 floors; role consistency mandatory).
- **G2** Throughput ≥ 8.42× audio-hours/hour sustained (target ≥ 10.94×) without accuracy loss — pending Box's batch-16 end-to-end measurement.
- **G3** Batch-16 accuracy + peak VRAM validated on GPU; no previously-nonempty chunk loses all text.
- **G4** Real-PG integration (28 scenarios) green on the box, incl. requeue durability (#27) + retranscribe reset (#28).
- **G5** GPU-admission stall resolved (idle-eviction, prompt refusal) confirmed on real GPU.
- **G6** No false success: translation-incomplete / summary-scorecard-failure / ASR-chunk-loss all surface as explicit errors, never `transcribed`/`summarized`/`analyzed`.
- **G7** Recording preservation verified end-to-end (no lost audio across accept → activate → rollback).

---

## 6. Freeze

Development is **frozen** at `d0f3532`. No further changes unless Box identifies a **measured release-blocking defect**; each such fix lands as an independent commit with a regression test and this document's ledger updated.
