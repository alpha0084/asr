#!/usr/bin/env bash
# Seed the V2 models into the shared model-cache volume BEFORE activating V2.
#
# Required offline model inventory (all must be present + readiness-checked before activation):
#   - bodhan-ai/indic-transcribe-core           (gated HF snapshot; primary Indic ASR)
#   - faster-whisper  large-v3  +  large-v3-turbo   (whisper_large_v3 / whisper_turbo)
#   - speechbrain/lang-id-voxlingua107-ecapa    (VoxLingua107 spoken-LID; drives routing)
#   - qwen2.5:7b                                (translation / summary / analytics, via ollama-v2)
#
# This does NOT start or replace the production application: it BUILDS the V2 image (no `up` of `app`),
# seeds the shared `appdata` volume via a THROWAWAY container, and seeds Qwen via the dedicated ollama-v2
# (not the prod app). The current V1 app keeps serving untouched.
#
# Two modes:
#   OFFLINE (preferred — Box's validated procedure): set LOCAL_MODELS=/path/to/validated/copies and
#     (optionally) MODELS_SHA256=/path/to/SHA256SUMS. The copies are rsync'd into the cache and verified
#     against the checksum manifest — no network, no gated-repo token needed.
#   ONLINE (fallback): no LOCAL_MODELS → download into the cache from HF (needs HF_TOKEN for the gated
#     Core repo) + ollama pull.
#
# Usage:  bash deploy/seed_v2_models.sh
set -euo pipefail

PROJECT="${COMPOSE_PROJECT:-asr}"
COMPOSE=(docker compose -p "$PROJECT" -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml)
VOLUME="${MODELS_VOLUME:-${PROJECT}_appdata}"          # appdata → mounted at /app/data in the app image
IMAGE="${V2_IMAGE:-asr-app-v2:latest}"
QWEN="${OLLAMA_MODEL:-qwen2.5:7b}"
LID_DIR="${LID_CACHE_DIR:-/app/data/hf/sb_lid}"

echo "== 0/4  build the V2 image (NO app start/replace) + bring up the dedicated ollama-v2 =="
"${COMPOSE[@]}" build app
"${COMPOSE[@]}" up -d ollama-v2

echo "== 1/4  Qwen → ollama-v2 volume =="
"${COMPOSE[@]}" exec ollama-v2 ollama pull "$QWEN"
"${COMPOSE[@]}" exec ollama-v2 ollama list

if [[ -n "${LOCAL_MODELS:-}" ]]; then
  echo "== 2/4  OFFLINE: copy Box's validated local model copies into $VOLUME (+checksum) =="
  docker run --rm -v "$VOLUME":/app/data -v "$LOCAL_MODELS":/src:ro \
    ${MODELS_SHA256:+-v "$MODELS_SHA256":/src.sha256:ro} alpine sh -euc '
      cp -a /src/. /app/data/
      if [ -f /src.sha256 ]; then
        cd /app/data && sha256sum -c /src.sha256   # verify every seeded file against Box'\''s manifest
      else
        echo "WARN: no MODELS_SHA256 manifest provided — skipping checksum verification"
      fi'
else
  echo "== 2/4  ONLINE: download Indic-Core + Whisper + VoxLingua107-LID into $VOLUME (throwaway container) =="
  docker run --rm -v "$VOLUME":/app/data \
    -e HF_HOME=/app/data/hf -e XDG_CACHE_HOME=/app/data/cache -e LID_CACHE_DIR="$LID_DIR" \
    ${HF_TOKEN:+-e HF_TOKEN="$HF_TOKEN"} "$IMAGE" python - <<'PY'
from backend.engines.asr.indic_core import _IndicTranscribeEngine, _CORE_REPO, _CORE_REV
print("indic_core snapshot:", _IndicTranscribeEngine("indic_core", _CORE_REPO, False, _CORE_REV)._resolve_snapshot())
from faster_whisper import WhisperModel
for mid in ("large-v3", "large-v3-turbo"):
    WhisperModel(mid, device="cpu", compute_type="int8"); print("whisper cached:", mid)
import os
from speechbrain.inference.classifiers import EncoderClassifier
EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa",
                               savedir=os.environ["LID_CACHE_DIR"])
print("voxlingua107 LID cached:", os.environ["LID_CACHE_DIR"])
PY
fi

# Arm E only: ensure the pinned IndicTrans2 snapshot is present in its (read-only-mounted) cache WITHOUT
# overwriting anything. Idempotent: an OFFLINE local copy is rsync'd in with --ignore-existing; otherwise
# snapshot_download fetches ONLY missing files for the pinned revision (already-cached files are untouched).
if [[ "${SEED_INDICTRANS2:-false}" == "true" ]]; then
  IT2_VOLUME="${INDICTRANS2_HF_CACHE:-${PROJECT}_indictrans2_models}"
  IT2_REV="${INDICTRANS2_REVISION:-ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a}"
  echo "== 2b/4  IndicTrans2 pinned snapshot → $IT2_VOLUME (no overwrite, rev $IT2_REV) =="
  if [[ -n "${INDICTRANS2_LOCAL:-}" ]]; then
    docker run --rm -v "$IT2_VOLUME":/app/data/hf -v "$INDICTRANS2_LOCAL":/src:ro alpine sh -euc '
      mkdir -p /app/data/hf && cp -an /src/. /app/data/hf/'   # -n: never clobber an existing cached file
  else
    docker run --rm -v "$IT2_VOLUME":/app/data/hf -e HF_HOME=/app/data/hf -e HF_HUB_DISABLE_XET=1 \
      ${HF_TOKEN:+-e HF_TOKEN="$HF_TOKEN"} asr-indictrans2:latest python - "$IT2_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download("ai4bharat/indictrans2-indic-en-1B", revision=sys.argv[1])  # only fetches missing files
print("indictrans2 snapshot:", p)
PY
  fi
fi

echo "== 3/4  seeding done (no prod app touched). NEXT: run the GPU full-readiness checks (Core + LID + "
echo "        Whisper + Qwen; Arm E also needs the IndicTrans2 /health ready) WHILE V1 IS PAUSED, then "
echo "        activate — see deploy/RELEASE_V2.md Step 1b. =="
