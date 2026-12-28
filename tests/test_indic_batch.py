"""P1/P0.13: bounded Indic-Core batch inference.

Two layers:
  (A) REAL adapter — exercises the actual transcribe_batch (real torch + imports + audio slicing +
      padding + memory estimation + decoding + repetition recovery + GPU admission) with lightweight
      model/feature-extractor/tokenizer doubles. These would have CAUGHT the 35c1f5a defects
      (wrong import depth, undefined _VRAM_EST, positions-as-audio, 9.6GB estimate, slot-less recovery).
  (B) runner orchestration — grouping / ordering / partial-failure / count-mismatch with a fake engine.
"""
import contextlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend import config  # noqa: E402
from backend.engines.asr import indic_core as ic  # noqa: E402
from backend.engines.asr.base import TranscribeOptions  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ======================= (A) REAL ADAPTER with lightweight doubles =======================
# Each audio piece is a constant-valued run; the value IS the piece id. split_on_silence returns
# (start,end) sample POSITIONS (defect 3); the adapter must SLICE wav[st:en] to recover the id.
# fe() reports per-row id = max sample; generate() returns [id] per row; decode() maps id -> text.
_TEXT = {11: "alpha", 12: "beta", 21: "gamma", 99: "na " * 30}   # id 99 = pathological loop


class _FakeTok:
    def encode_prompt(self, lang, itn=False, romanized=False):
        return [0] * 10                                   # exactly 10 tokens, never padded
    def strip_prompt_and_trim(self, ids, prompt):
        return ids
    def decode(self, ids, strip=True):
        return _TEXT[int(ids[0])]


class _FakeModel:
    def generate(self, input_features, attention_mask, decoder_input_ids, max_new_tokens):
        b = input_features.shape[0]
        return [torch.tensor([int(round(float(input_features[r, 0, 0].item())))]) for r in range(b)]


class _FakeASR:
    device = "cpu"
    def __init__(self):
        self.tokenizer = _FakeTok()
        self.model = _FakeModel()
    def fe(self, X, lens):
        ids = X.amax(dim=1)                               # per-row piece id survives centre-padding (zeros<id)
        feats = ids.view(-1, 1, 1).expand(-1, 1, 3).clone()
        return feats, lens.clone()
    def _decode_guarded(self, wav, lang=None, mode=None):
        return "recovered"                                # sequential recovery result for looping rows


def _fake_split(wav, sr=16000, target=25.0, hard_max=30.0):
    """Return (start,end) POSITIONS for each contiguous non-zero run — exactly the shape that broke
    35c1f5a when treated as audio."""
    arr = wav.tolist()
    segs, i, n = [], 0, len(arr)
    while i < n:
        j = i
        while j < n and arr[j] == arr[i]:
            j += 1
        if arr[i] != 0:
            segs.append((i, j))
        i = j
    return segs


def _run(wav_text=None, audios=None, bs=2):
    e = ic._IndicTranscribeEngine("indic_core", "repo", supports_modes=False)
    e._loaded = True
    e._asr = _FakeASR()
    e._split_on_silence = _fake_split
    e._revision = "rev"
    slots = []
    @contextlib.contextmanager
    def fake_slot(est_vram_mb=0, label="", fail_open=None):
        slots.append((est_vram_mb, label))
        yield
    opts = TranscribeOptions(language="ml", task="transcribe")
    with mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", fake_slot), \
         mock.patch.object(config, "V2_INDIC_BATCH_SIZE", bs):
        out = e.transcribe_batch(audios, opts)
    return out, slots


def _run_ml(ids):
    """Build two turns: turn0 = two pieces (different lengths so sort-by-length reorders them),
    turn1 = one piece. ids = {11,12,21}-ish values keyed into _TEXT."""
    turn0 = np.concatenate([np.full(20000, ids[0], np.float32), np.full(18000, ids[1], np.float32)])
    turn1 = np.full(25000, ids[2], np.float32)
    return _run(audios=[turn0, turn1], bs=2)


def test_adapter_ordering_and_reassembly():
    out, _ = _run_ml([11, 12, 21])
    ck(len(out) == 2, "one result per input turn")
    ck(out[0].native_text == "alpha beta", f"turn0 pieces reassembled IN ORDER despite length-sort: {out[0].native_text!r}")
    ck(out[1].native_text == "gamma", f"turn1 text: {out[1].native_text!r}")


def test_adapter_slices_positions_not_treats_them_as_audio():
    # If positions were treated as audio (the 35c1f5a bug), the planted ids would be lost and decode
    # would KeyError / mismatch. Correct slicing yields the exact per-piece text.
    out, _ = _run_ml([21, 11, 12])
    ck(out[0].native_text == "gamma alpha", f"sliced audio ids preserved: {out[0].native_text!r}")
    ck(out[1].native_text == "beta", f"turn1: {out[1].native_text!r}")


def test_adapter_memory_estimate_is_resident_aware():
    _, slots = _run_ml([11, 12, 21])
    batch_slots = [mb for mb, lb in slots if lb.startswith("indic_core:gen")]
    ck(batch_slots, "a GPU slot was acquired per generate batch")
    for mb in batch_slots:
        ck(mb < 4000, f"estimate {mb}MB is resident-aware, not the old ~9600MB")
    ck(min(batch_slots) == config.V2_INDIC_BATCH_BASE_VRAM_MB + config.V2_INDIC_BATCH_VRAM_MB_PER_CHUNK * 1,
       "single-row batch estimate = base + per_chunk×1")


def test_adapter_looping_row_recovered_under_own_slot():
    out, slots = _run_ml([11, 99, 21])                    # piece 99 decodes to a loop → recovery
    ck(out[0].native_text == "alpha recovered", f"looping row recovered + reassembled in order: {out[0].native_text!r}")
    labels = [lb for _, lb in slots]
    ck("indic_core:recover" in labels, "recovery acquired its OWN gpu_slot (admission never bypassed)")
    rec_mb = [mb for mb, lb in slots if lb == "indic_core:recover"][0]
    ck(rec_mb == config.V2_INDIC_BATCH_BASE_VRAM_MB + config.V2_INDIC_BATCH_VRAM_MB_PER_CHUNK,
       "recovery slot sized for a single piece")
    # the batch slot must be released BEFORE the recovery slot is taken (no nested Core slots)
    gen_idx = max(i for i, (_, lb) in enumerate(slots) if lb.startswith("indic_core:gen"))
    rec_idx = min(i for i, (_, lb) in enumerate(slots) if lb == "indic_core:recover")
    ck(rec_idx > gen_idx, "recovery slot acquired after the batch slots (sequential, not nested)")


def test_adapter_imports_resolve():
    # Directly exercises the fixed import depth: a wrong `..` would raise ImportError here.
    from backend.infrastructure.gpu_scheduler import gpu_slot  # noqa: F401
    from backend import config as _c  # noqa: F401
    out, _ = _run_ml([11, 12, 21])
    ck(out[0].native_text == "alpha beta", "real imports + full path executed end-to-end")


# ======================= (B) runner orchestration (fake engine) =======================
def test_default_batch_size_is_one():
    ck(config.V2_INDIC_BATCH_SIZE == 1, "default batch size 1 → sequential path; production unchanged")


def test_repetition_guard():
    ck(ic._looks_looping("na " * 40) is True, "pathological loop detected (>=20 words, >0.5 repeat)")
    ck(ic._looks_looping("this is a perfectly normal and fully distinct sentence of many words here now") is False,
       "normal text not flagged")
    ck(ic._looks_looping("na na na") is False, "short text never flagged (<20 words)")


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
        captured["n"] = len(audios)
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
        return [_res("good"), _res("")]
    def val(text, **kw):
        return types.SimpleNamespace(status=("ok" if text else "retry_recommended"), warnings=[])
    cache = _prepass(chunks, ["ml", "ml"], batch_impl, validate_impl=val)
    ck(0 in cache and 1 not in cache, "valid chunk cached; quality-failed chunk → sequential recovery")


def test_prepass_count_mismatch_is_safe():
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4)]
    def short(audios, opts):
        return [_res("only one")]
    ck(_prepass(chunks, ["ml", "ml"], short) == {}, "result/input count mismatch → nothing cached (no drop)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("indic batch tests OK")
