"""P1/P0.13: bounded Indic-Core batch inference.

Two layers:
  (A) REAL adapter — exercises the actual transcribe_batch (real torch + imports + audio slicing +
      padding + <100ms skip + memory estimation + decoding + long_form repetition recovery + per-batch
      failure isolation + GPU admission + batch stats) with lightweight model/FE/tokenizer/long_form
      doubles. These would have CAUGHT the 35c1f5a defects.
  (B) runner orchestration — grouping / unknown-language exclusion / ordering / partial-failure.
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
    def __init__(self, fail_ids=()):
        self.fail_ids = set(fail_ids)
    def generate(self, input_features, attention_mask, decoder_input_ids, max_new_tokens):
        b = input_features.shape[0]
        ids = [int(round(float(input_features[r, 0, 0].item()))) for r in range(b)]
        if self.fail_ids & set(ids):
            raise RuntimeError("simulated generate failure")
        return [torch.tensor([i]) for i in ids]


class _FakeASR:
    device = "cpu"
    def __init__(self, fail_ids=()):
        self.tokenizer = _FakeTok()
        self.model = _FakeModel(fail_ids)
    def fe(self, X, lens):
        ids = X.amax(dim=1)                               # per-row piece id survives centre-padding (zeros<id)
        feats = ids.view(-1, 1, 1).expand(-1, 1, 3).clone()
        return feats, lens.clone()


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


def _rep(words):                                          # stand-in for long_form._repetition(words); takes the TOKEN LIST
    return (1.0 - len(set(words)) / len(words)) if words else 0.0


def _engine(fail_ids=()):
    e = ic._IndicTranscribeEngine("indic_core", "repo", supports_modes=False)
    e._loaded = True
    e._asr = _FakeASR(fail_ids)
    e._split_on_silence = _fake_split
    e._revision = "rev"
    e._repetition = _rep                                  # defect 7: real looping primitives (doubled here)
    e._loop_repetition = 0.5
    e._loop_min_words = 20
    e._decode_guarded = lambda asr, wav, lang, mode, kw: "recovered"   # long_form FUNCTION signature
    return e


def _run(audios, bs=2, fail_ids=(), lang="ml"):
    e = _engine(fail_ids)
    slots = []
    @contextlib.contextmanager
    def fake_slot(est_vram_mb=0, label="", fail_open=None):
        slots.append((est_vram_mb, label))
        yield
    opts = TranscribeOptions(language=lang, task="transcribe")
    with mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", fake_slot), \
         mock.patch.object(config, "V2_INDIC_BATCH_SIZE", bs):
        return e.transcribe_batch(audios, opts), slots


def _two_turns(ids, lens=(20000, 18000, 25000)):
    """turn0 = two pieces (different lengths so sort-by-length reorders), turn1 = one piece."""
    turn0 = np.concatenate([np.full(lens[0], ids[0], np.float32), np.full(lens[1], ids[1], np.float32)])
    turn1 = np.full(lens[2], ids[2], np.float32)
    return [turn0, turn1]


def test_adapter_ordering_and_reassembly():
    out, _ = _run(_two_turns([11, 12, 21]), bs=2)
    ck(len(out) == 2, "one result per input turn")
    ck(out[0].native_text == "alpha beta", f"turn0 pieces reassembled IN ORDER despite length-sort: {out[0].native_text!r}")
    ck(out[1].native_text == "gamma", f"turn1 text: {out[1].native_text!r}")


def test_adapter_slices_positions_not_treats_them_as_audio():
    out, _ = _run(_two_turns([21, 11, 12]), bs=2)
    ck(out[0].native_text == "gamma alpha", f"sliced audio ids preserved: {out[0].native_text!r}")
    ck(out[1].native_text == "beta", f"turn1: {out[1].native_text!r}")


def test_adapter_skips_sub_100ms_pieces():
    # turn0: a tiny 800-sample piece (<1600) then a real one; the tiny piece must be SKIPPED, not padded
    # and transcribed (defect 5 — else it invents text).
    turn0 = np.concatenate([np.full(800, 12, np.float32), np.full(20000, 11, np.float32)])
    out, _ = _run([turn0], bs=4)
    ck(out[0].native_text == "alpha", f"tiny piece skipped, only the real one kept: {out[0].native_text!r}")
    ck(out[0].quality["batch_stats"]["pieces"] == 1, "tiny piece excluded from batched pieces")


def test_adapter_memory_estimate_is_resident_aware():
    _, slots = _run(_two_turns([11, 12, 21]), bs=2)
    batch_slots = [mb for mb, lb in slots if lb.startswith("indic_core:gen")]
    ck(batch_slots, "a GPU slot was acquired per generate batch")
    for mb in batch_slots:
        ck(config.V2_INDIC_BATCH_BASE_VRAM_MB <= mb < 4000, f"estimate {mb}MB is resident-aware, not ~9600MB")


def test_adapter_looping_row_recovered_under_own_slot():
    out, slots = _run(_two_turns([11, 99, 21]), bs=2)   # piece 99 decodes to a loop → recovery
    ck(out[0].native_text == "alpha recovered", f"looping row recovered + reassembled in order: {out[0].native_text!r}")
    ck(out[0].quality["batch_stats"]["rows_looped"] == 1, "stats record the looped row")
    labels = [lb for _, lb in slots]
    ck("indic_core:recover" in labels, "recovery acquired its OWN gpu_slot (admission never bypassed)")
    gen_idx = max(i for i, (_, lb) in enumerate(slots) if lb.startswith("indic_core:gen"))
    rec_idx = min(i for i, (_, lb) in enumerate(slots) if lb == "indic_core:recover")
    ck(rec_idx > gen_idx, "recovery slot acquired AFTER the batch slots (sequential, not nested)")


def test_adapter_per_batch_failure_isolation():
    # bs=1 so each piece is its own batch; generate fails only for id 12 → that row recovers, the others
    # (11, 21) still succeed (defect 6 — one failing batch must not discard the successful ones).
    out, _ = _run(_two_turns([11, 12, 21]), bs=1, fail_ids={12})
    ck(out[0].native_text == "alpha recovered", f"failed row recovered, sibling kept: {out[0].native_text!r}")
    ck(out[1].native_text == "gamma", "unrelated turn unaffected")
    st = out[0].quality["batch_stats"]
    ck(st["batch_failures"] >= 1 and st["rows_retried"] >= 1, f"failure isolated + counted: {st}")


def test_adapter_batch_stats_recorded():
    out, _ = _run(_two_turns([11, 12, 21]), bs=2)
    st = out[0].quality["batch_stats"]
    for key in ("batches_executed", "batch_sizes", "padding_ratio", "rows_retried", "rows_looped", "batch_failures"):
        ck(key in st, f"batch_stats missing {key}")
    ck(st["batches_executed"] == 2 and sum(st["batch_sizes"]) == 3, f"3 pieces over 2 batches: {st}")
    ck(0.0 <= st["padding_ratio"] <= 1.0, "padding ratio is a fraction")


def test_adapter_unknown_language_refused():
    try:
        _run(_two_turns([11, 12, 21]), bs=2, lang="xx")
    except ValueError:
        return
    raise AssertionError("unknown language must raise (defect 8), not call encode_prompt(None)")


def test_adapter_imports_resolve():
    from backend.infrastructure.gpu_scheduler import gpu_slot  # noqa: F401
    from backend import config as _c  # noqa: F401
    out, _ = _run(_two_turns([11, 12, 21]), bs=2)
    ck(out[0].native_text == "alpha beta", "real imports + full path executed end-to-end")


# ======================= (B) runner orchestration (fake engine) =======================
def test_default_batch_size_is_one():
    ck(config.V2_INDIC_BATCH_SIZE == 1, "default batch size 1 → sequential path; production unchanged")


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
    langs = ["ml", "en", "ml"]
    captured = {}
    def batch_impl(audios, opts):
        captured["n"] = len(audios)
        return [_res(f"t{i}") for i in range(len(audios))]
    cache = _prepass(chunks, langs, batch_impl)
    ck(captured["n"] == 2, "only the 2 ml chunks are batched (mixed-language never batched together)")
    ck(set(cache) == {0, 2}, f"results keyed by original chunk index (order preserved): {set(cache)}")
    ck(all(cache[i][1] == "indic_core" for i in (0, 2)), "engine tagged indic_core")


def test_prepass_excludes_unknown_language():
    # unknown-language ml-routed chunks must NOT be batched (defect 8) — kept on the sequential path.
    chunks = [_chunk("c0", 0, 2), _chunk("c1", 2, 4)]
    called = {"n": 0}
    def batch_impl(audios, opts):
        called["n"] = len(audios)
        return [_res("x") for _ in audios]
    def route(l):
        return ["indic_core", "whisper_large_v3"]        # route sends even 'unknown' to indic_core here
    with mock.patch("backend.engines.asr.router.route", side_effect=route), \
         mock.patch("backend.engines.asr.registry.is_available", return_value=True), \
         mock.patch("backend.infrastructure.model_manager.get_asr",
                    return_value=types.SimpleNamespace(transcribe_batch=batch_impl)), \
         mock.patch("backend.engines.asr.quality_validator.validate",
                    side_effect=lambda text, **kw: types.SimpleNamespace(status="ok", warnings=[])):
        cache = runner_v2._batch_prepass(chunks, ["unknown", None], [0.0] * 16000, 4)
    ck(cache == {} and called["n"] == 0, "unknown/None language never batched → sequential identification")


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
