"""V2 reads its knobs from ENV only — never from the V1 Postgres settings (db.get_setting).

The V2 engine container runs isolated with no database; coupling to backend.settings (which
resolves model/backend from Postgres) made Whisper and translation fail with no DB. These
env reads have sane defaults and zero DB/`settings` dependency.

P0 remediation: Ollama access for V2 is CODE-GUARDED, not config-only. `require_v2_ollama()`
rejects a missing endpoint and refuses any known PRODUCTION Ollama host, so V2 can never
accidentally send inference to prod even if OLLAMA_HOST is mis-set — the guarantee no longer
rests solely on docker-compose.v2.yml.
"""
import os


class V2OllamaConfigError(RuntimeError):
    """V2 Ollama endpoint is missing or points at a production service — fail closed."""


def asr_backend() -> str:
    return os.getenv("ASR_BACKEND", "cuda").strip().lower()


def ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()


def ollama_host() -> str:
    return os.getenv("OLLAMA_HOST", "").strip()


def _prod_hosts() -> set[str]:
    # Known production Ollama endpoints V2 must never use. Configurable; defaults cover the
    # V1 compose service and the co-located-default that a prod process would use.
    raw = os.getenv("PROD_OLLAMA_HOSTS", "ollama:11434,127.0.0.1:11434,localhost:11434")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def ollama_num_ctx() -> int:
    return int(os.getenv("V2_OLLAMA_NUM_CTX", "8192"))


# GPU admission estimates for the dedicated V2 Ollama (MiB). FULL = cold load; INCREMENTAL = the model
# is already fully GPU-resident with enough context, so a request needs only marginal headroom.
OLLAMA_FULL_EST_MB = int(os.getenv("V2_OLLAMA_FULL_EST_MB", "5600"))
OLLAMA_INCREMENTAL_EST_MB = int(os.getenv("V2_OLLAMA_INCREMENTAL_EST_MB", "400"))


def _fetch_ollama_ps(host: str) -> dict:
    """GET {host}/api/ps with a hard 2s timeout. Raises on any error (caller degrades conservatively)."""
    import json
    import urllib.request
    with urllib.request.urlopen(f"http://{host}/api/ps", timeout=2.0) as r:
        return json.loads(r.read().decode())


def ollama_incremental_est_mb(*, ps_fetcher=None) -> tuple[int, str]:
    """GPU-admission VRAM estimate for a V2 Ollama request, fixing the double-counting that rejected
    translation/roles when Qwen was ALREADY resident. Returns (est_mb, reason).

    Returns the small INCREMENTAL estimate ONLY when the EXACT configured model is FULLY GPU-resident
    (size_vram covers the whole model → no reallocation) AND its loaded context is verified >= the
    configured num_ctx (so the request won't force a reload). Otherwise the conservative FULL estimate.
    Never raises — any /api/ps timeout / malformed response / missing field degrades to FULL.
    """
    fetch = ps_fetcher or _fetch_ollama_ps
    try:
        host = require_v2_ollama()
        data = fetch(host)
        model = ollama_model()
        for m in (data.get("models") or []):
            if m.get("name") != model and m.get("model") != model:
                continue
            size = int(m.get("size") or 0)
            size_vram = int(m.get("size_vram") or 0)
            if size <= 0 or size_vram < size:          # not fully GPU-resident (partial/offloaded)
                return OLLAMA_FULL_EST_MB, f"not_fully_resident(size_vram={size_vram},size={size})"
            ctx = m.get("context_length")
            if ctx is None:
                ctx = (m.get("details") or {}).get("context_length")
            if ctx is None or int(ctx) < ollama_num_ctx():
                return OLLAMA_FULL_EST_MB, f"ctx_unverified_or_low(ctx={ctx},need={ollama_num_ctx()})"
            return OLLAMA_INCREMENTAL_EST_MB, f"resident_full_ctx_ok(ctx={ctx})"
        return OLLAMA_FULL_EST_MB, "model_not_resident"
    except Exception as e:
        return OLLAMA_FULL_EST_MB, f"ps_unavailable:{type(e).__name__}"


def require_v2_ollama() -> str:
    """Return the validated dedicated V2 Ollama host, or raise. Called at use/startup by the
    V2 translator and role resolver. A dedicated host (e.g. ollama-v2:11434) MUST be set."""
    host = ollama_host()
    if not host:
        raise V2OllamaConfigError(
            "OLLAMA_HOST is not set — V2 requires a DEDICATED Ollama endpoint (e.g. "
            "ollama-v2:11434); it will not default to a production Ollama service.")
    if host.lower() in _prod_hosts():
        raise V2OllamaConfigError(
            f"OLLAMA_HOST={host!r} is a known PRODUCTION Ollama endpoint — refused. Point V2 "
            "at its dedicated ollama-v2 service (override PROD_OLLAMA_HOSTS if misclassified).")
    return host
