"""Regression tests for the Qwen GPU-admission accounting fix and Whisper language compatibility.

Offline: the /api/ps fetch is injected (no network), Whisper code validation is pure.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")     # dedicated (non-prod) host for the guard
from backend.engines import _env  # noqa: E402
from backend.engines.asr.whisper_engine import _whisper_language  # noqa: E402

FULL = _env.OLLAMA_FULL_EST_MB          # 5600
INC = _env.OLLAMA_INCREMENTAL_EST_MB    # 400
MODEL = _env.ollama_model()             # qwen2.5:7b
CTX = _env.ollama_num_ctx()             # 8192


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _est(ps):
    return _env.ollama_incremental_est_mb(ps_fetcher=lambda host: ps)


def test_qwen_admission_accounting():
    big = 5_000_000_000
    # fully resident with sufficient context -> incremental 400
    est, why = _est({"models": [{"name": MODEL, "size": big, "size_vram": big, "context_length": CTX}]})
    ck(est == INC, f"fully-resident+ctx → incremental: {est} {why}")

    # non-resident (not listed) -> full
    est, why = _est({"models": []})
    ck(est == FULL and why == "model_not_resident", f"nonresident → full: {est} {why}")

    # partially resident (some offloaded to CPU) -> full
    est, why = _est({"models": [{"name": MODEL, "size": big, "size_vram": big // 2, "context_length": CTX}]})
    ck(est == FULL and "not_fully_resident" in why, f"partial → full: {est} {why}")

    # insufficient / missing context -> full (no unverified reallocation risk)
    est, why = _est({"models": [{"name": MODEL, "size": big, "size_vram": big, "context_length": 2048}]})
    ck(est == FULL and "ctx" in why, f"low ctx → full: {est} {why}")
    est, why = _est({"models": [{"name": MODEL, "size": big, "size_vram": big}]})   # no context field
    ck(est == FULL and "ctx" in why, f"missing ctx → full: {est} {why}")

    # wrong resident model -> full
    est, why = _est({"models": [{"name": "llama3:8b", "size": big, "size_vram": big, "context_length": CTX}]})
    ck(est == FULL and why == "model_not_resident", f"wrong model → full: {est} {why}")

    # /api/ps timeout or malformed response -> full (fail conservative, never raises)
    def _boom(host):
        raise TimeoutError("timed out")
    ck(_env.ollama_incremental_est_mb(ps_fetcher=_boom)[0] == FULL, "ps timeout → full")
    est, why = _est({"unexpected": True})
    ck(est == FULL, f"malformed ps → full: {est} {why}")


def test_whisper_language_compat():
    # the Box's failing codes → None (automatic detection)
    for bad in ("ceb", "war", "sco", "eo", "gv"):
        ck(_whisper_language(bad) is None, f"{bad} unsupported → None")
    # recognized alias normalized
    ck(_whisper_language("iw") == "he", "iw → he (alias)")
    ck(_whisper_language("in") == "id", "in → id (alias)")
    # supported codes pass through (incl. Indic that may also hit Whisper as a fallback)
    for ok in ("en", "ml", "hi", "ta", "te", "ar", "he"):
        ck(_whisper_language(ok) == ok, f"{ok} supported")
    # unknown / empty → None
    ck(_whisper_language("unknown") is None and _whisper_language(None) is None
       and _whisper_language("") is None, "unknown/empty → None")


def test_translation_failure_preserves_native():
    # native transcript must survive a translation failure, with explicit degradation metadata.
    from unittest import mock
    from backend.pipeline import runner_v2
    turns = [{"text": "malayalam words", "text_translated": "", "speaker": "S0",
              "language": "ml", "quality_warnings": []}]
    with mock.patch("backend.engines.translation.router.translate_items",
                    side_effect=RuntimeError("qwen oom")):
        runner_v2._translate_turns(turns)
    ck(turns[0]["text"] == "malayalam words", "native text preserved on translation failure")
    ck(turns[0]["text_translated"] == "", "no partial/garbled translation published")
    ck(any(w.startswith("translation_failed") for w in turns[0]["quality_warnings"]),
       f"explicit degradation metadata present: {turns[0]['quality_warnings']}")


if __name__ == "__main__":
    test_qwen_admission_accounting()
    test_whisper_language_compat()
    test_translation_failure_preserves_native()
    print("gpu-admission + whisper-language regression tests OK")
