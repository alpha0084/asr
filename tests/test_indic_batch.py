"""P1: bounded Indic-Core batch inference — orchestration (grouping/order/recovery) + guards.

Offline: the torch fe/generate/decode path is the exact Box-verified code (GPU-validated there); here we
test the API-agnostic orchestration via a fake engine, plus the pure repetition guard and config.
"""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend import config  # noqa: E402
from backend.engines.asr import indic_core as ic  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_default_batch_size_is_one():
    ck(config.V2_INDIC_BATCH_SIZE == 1, "default batch size 1 → sequential path; production unchanged")


def test_repetition_guard():
    ck(ic._looks_looping("na " * 40) is True, "pathological loop detected (>=20 words, >0.5 repeat)")
    ck(ic._looks_looping("this is a perfectly normal and fully distinct sentence of many words here now") is False,
       "normal text not flagged")
    ck(ic._looks_looping("na na na") is False, "short text never flagged (<20 words)")


# ---- runner pre-pass orchestration (fake engine.transcribe_batch) ----
def _chunk(cid, start, end, spk="S1"):
    return types.SimpleNamespace(chunk_id=cid, start=start, end=end, speaker=spk)


def _res(text, lang="ml"):
    return types.SimpleNamespace(native_text=text, language=lang, warnings=[])


def _prepass(chunks, seg_langs, batch_impl, validate_impl=None):
    wave = [0.0] * (16000 * 60)
    fake_eng = types.SimpleNamespace(transcribe_batch=batch_impl)
    val = validate_impl or (lambda text, **kw: types.SimpleNamespace(status="ok", warnings=[]))
    with mock.patch("backend.engines.asr.router.route",
                    side_effect=lambda l: (["indic_core", "whisper_large_v3"] if l == "ml" else ["whisper_large_v3"])), \
         mock.patch("backend.engines.asr.registry.is_available", return_value=True), \
         mock.patch("backend.infrastructure.model_manager.get_asr", return_value=fake_eng), \
         mock.patch("backend.engines.asr.quality_validator.validate", side_effect=val):
        return runner_v2._batch_prepass(chunks, seg_langs, wave, config.V2_INDIC_BATCH_SIZE)


def test_prepass_groups_same_language_only_and_preserves_indices():
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4), _chunk("c2", 4, 6)]
    langs = ["ml", "en", "ml"]                       # only ml routes to indic_core; en stays sequential
    captured = {}
    def batch_impl(audios, opts):
        captured["n"] = len(audios)                  # same-language group only
        return [_res(f"t{i}") for i in range(len(audios))]
    cache = _prepass(chunks, langs, batch_impl)
    ck(captured["n"] == 2, "only the 2 ml chunks are batched (mixed-language never batched together)")
    ck(set(cache) == {0, 2}, f"results keyed by original chunk index (order preserved): {set(cache)}")
    ck(all(cache[i][1] == "indic_core" for i in (0, 2)), "engine tagged indic_core")


def test_prepass_batch_exception_falls_back_to_sequential():
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4)]
    def boom(audios, opts):
        raise RuntimeError("generate OOM")
    ck(_prepass(chunks, ["ml", "ml"], boom) == {}, "failed batch caches nothing → sequential (no drop)")


def test_prepass_partial_validation_failure_not_cached():
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4)]
    def batch_impl(audios, opts):
        return [_res("good"), _res("")]              # 2nd empty → fails quality
    def val(text, **kw):
        return types.SimpleNamespace(status=("ok" if text else "retry_recommended"), warnings=[])
    cache = _prepass(chunks, ["ml", "ml"], batch_impl, validate_impl=val)
    ck(0 in cache and 1 not in cache, "valid chunk cached; quality-failed chunk → sequential recovery")


def test_prepass_count_mismatch_is_safe():
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4)]
    def short(audios, opts):
        return [_res("only one")]                    # fewer results than inputs
    ck(_prepass(chunks, ["ml", "ml"], short) == {}, "result/input count mismatch → nothing cached (no drop)")


if __name__ == "__main__":
    for fn in (test_default_batch_size_is_one, test_repetition_guard,
               test_prepass_groups_same_language_only_and_preserves_indices,
               test_prepass_batch_exception_falls_back_to_sequential,
               test_prepass_partial_validation_failure_not_cached,
               test_prepass_count_mismatch_is_safe):
        fn()
    print("indic batch tests OK")
