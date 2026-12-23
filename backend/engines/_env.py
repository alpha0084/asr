"""V2 reads its knobs from ENV only — never from the V1 Postgres settings (db.get_setting).

The V2 engine container runs isolated with no database; coupling to backend.settings
(which resolves model/backend from Postgres) made both Whisper and translation fail to
load with no DB. These env reads have sane defaults and zero DB/`settings` dependency.
"""
import os


def asr_backend() -> str:
    return os.getenv("ASR_BACKEND", "cuda").strip().lower()


def ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()


def ollama_host() -> str:
    return os.getenv("OLLAMA_HOST", "127.0.0.1:11434").strip()
