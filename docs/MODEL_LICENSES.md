# MODEL_LICENSES

Commercial-use check for every V2 model (confirm against each model card before production activation).

| Model | License | Commercial | Notes |
|---|---|---|---|
| bodhan-ai/indic-transcribe-core | Indic Open Model License v1.0 ("other") | Yes, under 500M MAU / $250M rev | Hosted-service resale may need written sign-off — **verify at our scale**. Pin `e083ab7…`. |
| bodhan-ai/indic-transcribe-flex | Indic Open Model License v1.0 ("other") | Yes (same thresholds) | Pin `ecba9ba…`. |
| pyannote/speaker-diarization-community-1 | CC-BY-4.0 | Yes (attribution) | Already in V1. Pin `3533c8cf…`. |
| speechbrain/lang-id-voxlingua107-ecapa | Apache-2.0 | Yes | Ungated. |
| ai4bharat/indictrans2-indic-en-1B | MIT | Yes | Pin `ac3daf0…`. Phase-5 sidecar only. |
| openai/whisper-large-v3 | Apache-2.0 | Yes | via faster-whisper (MIT). |
| openai/whisper-large-v3-turbo | MIT | Yes | via faster-whisper (MIT). |
| nvidia/diar_sortformer_4spk-v1 | CC-BY-NC-4.0 | **NO — non-commercial** | **BLOCKED**; not used. |

**Action before production:** confirm the Indic Open Model License hosted-service terms for Core/Flex at our usage; keep NVIDIA Sortformer out; attribute pyannote (CC-BY).
