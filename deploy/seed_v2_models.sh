#!/usr/bin/env bash
# Seed the V2 models into the running stack's caches/volumes BEFORE activating V2.
# Must complete (and verify) before the V2 full-readiness check / activation — V2 refuses to start
# without the Indic-Core weights, and translation needs Qwen resident.
#
# Usage (on the box, stack already up with V2 OFF):
#   bash deploy/seed_v2_models.sh
#
# Idempotent: re-running only fills what's missing. Downloads happen on CPU (no GPU load here) so this
# is safe to run while V1 is serving; the GPU full-readiness check is a SEPARATE step (run it only while
# V1 is safely paused — see deploy/RELEASE_V2.md).
set -euo pipefail

PROJECT="${COMPOSE_PROJECT:-asr}"
COMPOSE=(docker compose -p "$PROJECT"
         -f deploy/docker-compose.yml
         -f deploy/docker-compose.v2-prod.yml)
QWEN="${OLLAMA_MODEL:-qwen2.5:7b}"

echo "== 1/3  Qwen → dedicated ollama-v2 volume =="
"${COMPOSE[@]}" exec ollama-v2 ollama pull "$QWEN"
"${COMPOSE[@]}" exec ollama-v2 ollama list

echo "== 2/3  Indic-Transcribe Core + Whisper weights → mounted model cache (CPU download, no GPU load) =="
"${COMPOSE[@]}" exec app python - <<'PY'
from backend.engines.asr.indic_core import _IndicTranscribeEngine, _CORE_REPO, _CORE_REV
eng = _IndicTranscribeEngine("indic_core", _CORE_REPO, supports_modes=False, default_revision=_CORE_REV)
print("indic_core snapshot:", eng._resolve_snapshot())          # provisions the gated snapshot on miss
from faster_whisper import WhisperModel
for mid in ("large-v3", "large-v3-turbo"):                      # whisper_large_v3 / whisper_turbo
    WhisperModel(mid, device="cpu", compute_type="int8")        # downloads to the shared HF cache
    print("whisper cached:", mid)
PY

echo "== 3/3  seeding done. Verify, then run the GPU full-readiness check WHILE V1 IS PAUSED, then activate =="
echo "   (full-readiness: see deploy/RELEASE_V2.md Step 1b)"
