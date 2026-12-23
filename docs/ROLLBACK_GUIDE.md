# ROLLBACK_GUIDE

V2 is designed for instant, non-destructive rollback.

- **Kill switch:** set `ASR_PIPELINE_VERSION=v1` (and/or `ASR_V2_ENABLED=false`, `ASR_SHADOW_MODE=false`) and recreate the app container. V1 is the default; V2 code is dormant when the flag is off.
- **No destructive migration:** V2 adds only additive result fields and (if used) separate tables/dirs (`data/_shadow_v2/`, any `*_v2` table). Rolling back requires **no** schema down-migration; leftover V2 rows/files are inert.
- **Isolated infra:** the V2 engine container (`asr-app-v2`) and `ollama-v2` are a separate compose project — stop them with `docker compose -f deploy/docker-compose.v2.yml --project-name asr-v2 down`; the live `asr` stack is untouched.
- **Shadow is safe to stop anytime** — it never affects live jobs; just unset `ASR_SHADOW_MODE`.
- **Gemini:** V2's `GEMINI_ROUTING_MODE` is independent of V1's `GEMINI_LIVE_ROUTING_ENABLED`; reverting V2 doesn't change V1's Gemini behavior.
- **Verify after rollback:** `/healthz` ok, a test job returns a V1-shaped result, webhook fires once, queue draining.
