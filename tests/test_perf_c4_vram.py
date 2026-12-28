"""Perf Phase-1 C4: the Whisper/ASR GPU-admission estimate is a CALLABLE re-read under the lock, not a
numeric value fixed before the lock — so an eviction between estimate and admission (2+ workers sharing
models) can't under-book a full model load as 400 MB."""
import contextlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.pipeline import runner_v2 as r  # noqa: E402
from backend.engines.asr.base import ASRResult  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _res(text="hi", lang="ml"):
    return ASRResult(native_text=text, language=lang, language_scores=None, segments=[],
                     timestamp_source="audio_chunk", model_name="m", model_revision=None,
                     inference_seconds=0.0, quality={}, warnings=[])


def test_asr_admission_estimate_is_callable_and_live():
    captured = {}
    resident = {"names": []}            # mutable: flip residency to prove the estimate re-reads it

    @contextlib.contextmanager
    def fake_slot(est_vram_mb=0, label="", fail_open=None):
        captured["est"] = est_vram_mb
        captured["label"] = label
        yield

    eng = types.SimpleNamespace(transcribe=lambda audio, opts: _res())
    with mock.patch("backend.engines.asr.router.route", return_value=["whisper_large_v3"]), \
         mock.patch("backend.engines.asr.registry.is_available", return_value=True), \
         mock.patch("backend.infrastructure.model_manager.get_asr", return_value=eng), \
         mock.patch("backend.infrastructure.model_manager.resident", side_effect=lambda: list(resident["names"])), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", fake_slot), \
         mock.patch("backend.engines.asr.quality_validator.validate",
                    side_effect=lambda text, **kw: types.SimpleNamespace(status="ok", retry_reason=None, warnings=[])):
        r._transcribe_chunk([0.0] * 16000, "ml", 1.0)
        est = captured["est"]
        ck(callable(est), "admission estimate must be a CALLABLE (not a pre-lock number)")
        ck(captured["label"] == "asr:whisper_large_v3", "labelled per engine")
        # not resident yet → full-load estimate (asserted while residency is still patched)
        resident["names"] = []
        ck(est() == r._VRAM_EST.get("whisper_large_v3", 4000), "not resident → full-load estimate (~4000)")
        # becomes resident (what a concurrent worker might cause) → small estimate, re-read live
        resident["names"] = ["whisper_large_v3"]
        ck(est() == 400, "resident → 400, re-read live under the lock (no stale under-booking)")


if __name__ == "__main__":
    test_asr_admission_estimate_is_callable_and_live()
    print("perf C4 vram-estimate tests OK")
