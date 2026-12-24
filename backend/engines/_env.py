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
