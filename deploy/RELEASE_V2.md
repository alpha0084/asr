# ASR V2 — Release Candidate

**Branch:** `feat/asr-v2`   **RC HEAD:** `cdfe00a`   **Pipeline:** fully self-hosted (Indic-Transcribe Core + Whisper + Qwen via dedicated Ollama). **No Gemini / no paid fallback.**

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

```bash
# Step 0 — build the V2 image + dedicated Ollama, V2 still OFF (durable ingest begins preserving audio):
V2_DURABLE_INGEST=true ASR_V2_ENABLED=false \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d --build app ollama-v2

# Step 1 — pull the primary + LLM models into the dedicated Ollama volume (one-time):
docker exec -it <ollama-v2> ollama pull qwen2.5:7b
#   (Indic Core / Whisper weights load from their gated snapshot caches at first use / startup readiness)

# Step 2 — ACTIVATE V2 after the gates pass (batching stays at size 1):
ASR_PIPELINE_VERSION=v2 ASR_V2_ENABLED=true V2_DURABLE_INGEST=true \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```

**Verify after activation:** `/health` (uptime reset), a known recording transcribes end-to-end with native + English, `speaker_roles` present, `result.transcription.complete == true` and `result.translation.complete == true`, and no recording stuck in `running`.

**Enabling optimized batching (only after Box validates size 16 on GPU):**
```bash
V2_INDIC_BATCH_SIZE=16 docker compose -f ... -f ... up -d app   # no rebuild needed
```

---

## 4. Rollback (one line + redeploy)

```bash
ASR_V2_ENABLED=false ASR_PIPELINE_VERSION=v1 \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```

- Durable ingest can stay on during rollback (harmless; keeps preserving audio).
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

Development is **frozen** at `cdfe00a`. No further changes unless Box identifies a **measured release-blocking defect**; each such fix lands as an independent commit with a regression test and this document's ledger updated.
