# IndicTrans2 translation service (Arm E) — F1/F2/F3

Arm E was selected by the GPU benchmark (English chrF 53.5 vs rolled-back V2 49.2; improved 51/55; numbers
422/533 vs 291/533). This documents the service that makes it deployable.

## Components
- **F1 service** — `backend/engines/translation/indictrans2_server.py`: FastAPI `POST /translate` + `GET
  /health`, the real implementation behind the existing client (`indictrans2.py`). Runs ONLY in the
  isolated tf-4.46.3 sidecar.
- **F2 deployment** — `deploy/Dockerfile.indictrans2`, `requirements-indictrans2.txt`, the `indictrans2`
  service in `deploy/docker-compose.v2-prod.yml` (profile `arm-e`), the `_assert_translation_service_ready`
  startup gate, and idempotent seeding in `deploy/seed_v2_models.sh`.
- **F3 recovery** — `router.py` recovers IndicTrans2's non-transient rejects via the existing Qwen
  translator (quality-validated, tagged, honest-unresolved on double failure).

## Tested inference behaviour reproduced
fp16 · 5 beams · batch 8 · max generation length 256 · split at sentence boundaries then ≤40 words ·
recursively split any piece >256 tokens · pieces re-joined per item · request ids + ordering preserved ·
GPU inference serialized · offline load · pinned snapshot `ai4bharat/indictrans2-indic-en-1B @ ac3daf0e`.

## Contract
```
POST /translate  {"tgt_lang":"eng_Latn","items":[{"i":0,"text":"…","src_lang":"mal_Mlym"}]}
             ->  {"items":[{"i":0,"text":"English"}]}
GET  /health     ->  {"status":"ok","ready":true}   # ready ONLY after model load + warm-up
```

## Deploy (Arm E)
```bash
# seed the pinned snapshot once (no overwrite), then bring the stack up WITH the arm-e profile:
SEED_INDICTRANS2=true INDICTRANS2_HF_CACHE=/host/hf-cache bash deploy/seed_v2_models.sh
ASR_PIPELINE_VERSION=v2 ASR_V2_ENABLED=true V2_CANDIDATE=E INDICTRANS2_HF_CACHE=/host/hf-cache \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml --profile arm-e up -d
```
The app fails closed until the sidecar `/health` reports ready (that is the Arm-E readiness dependency).

**Rollback** — stop the sidecar FIRST so its GPU memory is freed, then restore V1:
```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml --profile arm-e stop indictrans2
ASR_V2_ENABLED=false ASR_PIPELINE_VERSION=v1 \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```
Rollback needs neither the arm-e profile nor the sidecar; the base V1 app path is unchanged.

## F4 — model-specific GPU admission
The translate stage reserves VRAM by the resolved translator: Arm E uses `V2_INDICTRANS2_VRAM_MB`
(conservative, non-zero; the sidecar's residency is already in live free-VRAM, this covers the inference
spike), and the Qwen recovery is admitted separately under Qwen's own estimate as a nested **reentrant**
slot (shared RLock → no deadlock). The 2000 MB reserve + fail-closed behaviour are unchanged; speaker-role
assignment keeps the existing Qwen admission. **Box must validate the actual VRAM numbers and the sidecar
timeout-recovery behaviour on the GPU host.** The sidecar bounds its own inference (serialized generate,
max_length 256), so no inference continues unboundedly after a client timeout; the app holds the translate
slot for the whole sidecar call and releases it only as that call unwinds.

## ⚠ Reconcile before the production run
The F1 service was written to the **documented spec + the repo client contract** because Box's reference
files are not on the authoring machine. Before deploying, diff it against the sanitized sources and confirm
the IndicProcessor calls / splitting match:
- `D:\project\asr-v2-data\bench_e7dd819\sidecar.py`
- `D:\project\indic-asr-playground\app\models\adapters\indictrans2.py`

Please pass those sanitized files back if any behaviour differs from the benchmark's tested stand-in.

## Constraints honoured
No Rhymecall / public-API / webhook / V1 changes; no Gemini/paid services; durable ingestion, Postgres
queue, maintenance controls and speaker separation retained; quality validation + GPU safety not weakened;
not merged, not deployed.
