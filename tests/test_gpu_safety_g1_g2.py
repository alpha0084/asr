"""G1 + G2 GPU safety. G1: IndicTrans2 admission estimate raised to 7000 MB (reserve preserved) + CUDA
allocator cache released after every completed/failed request, within serialization, while still 'busy'.
G2: a lightweight busy/idle status (not behind the execution lock); the gpu_scheduler external-busy gate
blocks/fail-closes other GPU stages until the sidecar is confirmed idle; app-side busy probe fail-closed."""
import os
import sys
import threading
import time
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("docker"); _stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object); _stub("psycopg.types"); _stub("psycopg.types.json", Json=lambda x: x)

from backend import config  # noqa: E402
from backend.engines.translation import indictrans2_server as S  # noqa: E402
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _tr(gen=None):
    t = S.Translator()
    t.ready = True
    t._ip = type("IP", (), {"preprocess_batch": staticmethod(lambda texts, src_lang, tgt_lang: list(texts)),
                            "postprocess_batch": staticmethod(lambda texts, lang: list(texts))})()
    t._tok = lambda enc, **k: {"input_ids": [[0] * max(1, len(x.split())) for x in enc]}
    t._generate_batch = gen or (lambda texts, src, tgt: [x.upper() for x in texts])
    return t


_ML = "mal_Mlym"


# ================= G1 =================
def test_g1_admission_estimate_is_7000_reserve_preserved():
    ck(config.V2_INDICTRANS2_VRAM_MB == 7000, f"incremental estimate raised to Box's 7000: {config.V2_INDICTRANS2_VRAM_MB}")
    ck(gs.GPU_RESERVE_MB == 2000, f"2000 MB safety reserve preserved: {gs.GPU_RESERVE_MB}")


def test_g1_cuda_cleanup_runs_on_success_within_busy():
    t = _tr()
    seen = {"calls": 0, "busy_during": None}
    def _cleanup():
        seen["calls"] += 1
        seen["busy_during"] = t.status()["busy"]       # still 'executing' → busy during cleanup
    t._cuda_cleanup = _cleanup
    out = t.translate_items([{"i": 0, "text": "hi", "src_lang": _ML}], "eng_Latn")
    ck(out[0]["text"], "translated")
    ck(seen["calls"] == 1, "CUDA cleanup ran once on success")
    ck(seen["busy_during"] is True, "cleanup counted in busy state (executing during cleanup)")
    ck(t.status()["busy"] is False, "idle after the request completes")


def test_g1_cuda_cleanup_runs_on_failure():
    t = _tr(lambda texts, src, tgt: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    seen = {"calls": 0}
    t._cuda_cleanup = lambda: seen.__setitem__("calls", seen["calls"] + 1)
    try:
        t.translate_items([{"i": 0, "text": "hi", "src_lang": _ML}], "eng_Latn")
    except Exception:
        pass
    ck(seen["calls"] == 1, "CUDA cleanup ran on the failure path too")
    ck(t.status()["busy"] is False, "idle after a failed request (counters released)")


# ================= G2: status =================
def test_g2_status_idle_and_busy_without_blocking():
    t = _tr()
    ck(t.status() == {"ready": True, "accepted": 0, "queued": 0, "executing": 0, "busy": False}, "idle snapshot")
    # make a request hang mid-flight in another thread; status must answer immediately (not take exec lock)
    release = threading.Event()
    def _slow(texts, src, tgt):
        release.wait(5)
        return [x.upper() for x in texts]
    t._generate_batch = _slow
    th = threading.Thread(target=lambda: t.translate_items([{"i": 0, "text": "x", "src_lang": _ML}], "eng_Latn"))
    th.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    st = t.status()                                     # must return instantly despite the held exec lock
    ck(time.monotonic() - t0 < 0.5, "status() responsive during inference (did not wait for the exec lock)")
    ck(st["busy"] is True and st["executing"] == 1, f"busy during inference: {st}")
    release.set(); th.join(timeout=5)
    ck(t.status()["busy"] is False, "idle after completion")


def test_g2_multiple_queued_requests_tracked_and_serialized():
    t = _tr()
    gate = threading.Event()
    def _slow(texts, src, tgt):
        gate.wait(5)
        return [x.upper() for x in texts]
    t._generate_batch = _slow
    threads = [threading.Thread(target=lambda: t.translate_items([{"i": 0, "text": "x", "src_lang": _ML}], "eng_Latn"))
               for _ in range(3)]
    for th in threads:
        th.start()
    time.sleep(0.15)
    st = t.status()
    ck(st["busy"] is True and (st["executing"] + st["queued"]) == 3, f"3 in-flight tracked: {st}")
    ck(st["executing"] == 1, "only ONE executes at a time (S8 serialization)")
    gate.set()
    for th in threads:
        th.join(timeout=5)
    ck(t.status()["busy"] is False, "idle once all drain")


# ================= G2: gpu_scheduler external-busy gate =================
def test_g2_ext_gate_blocks_until_idle_then_admits():
    busy = {"v": True}
    gs.register_external_busy(lambda: busy["v"])
    old = gs.MAX_WAIT_S
    try:
        with mock.patch.object(gs, "free_vram_mb", lambda: 40000):
            def flip():
                time.sleep(0.2); busy["v"] = False
            threading.Thread(target=flip).start()
            t0 = time.monotonic()
            with gs.gpu_slot(est_vram_mb=100, label="transcribe"):   # non-translate stage
                pass
            ck(time.monotonic() - t0 >= 0.15, "admission WAITED for the sidecar to go idle")
    finally:
        gs.MAX_WAIT_S = old
        gs.register_external_busy(None)


def test_g2_ext_gate_fail_closed_when_busy_expires():
    gs.register_external_busy(lambda: True)              # never idle
    old = gs.MAX_WAIT_S
    gs.MAX_WAIT_S = 0.1
    try:
        with mock.patch.object(gs, "free_vram_mb", lambda: 40000), mock.patch("time.sleep", lambda *a: None):
            try:
                with gs.gpu_slot(est_vram_mb=100, label="transcribe"):
                    raise AssertionError("must not admit while the sidecar is busy")
            except GpuAdmissionError as e:
                ck("busy" in str(e).lower(), f"fail-closed (not silently admitted): {e}")
    finally:
        gs.MAX_WAIT_S = old
        gs.register_external_busy(None)
    ck(gs._lock.acquire(blocking=False), "lock released after the fail-closed rejection")
    gs._lock.release()


def test_g2_ext_gate_uncertain_is_fail_closed():
    gs.register_external_busy(lambda: (_ for _ in ()).throw(OSError("unreachable")))
    try:
        ck(gs._ext_busy() is True, "an unreachable/raising probe is treated as BUSY (fail-closed)")
    finally:
        gs.register_external_busy(None)


def test_g2_only_exact_translate_label_is_exempt():
    # EXACT 'translate' (the IndicTrans2 op that drives the sidecar) is exempt; EVERYTHING ELSE waits.
    gs.register_external_busy(lambda: True)             # sidecar 'busy'
    old = gs.MAX_WAIT_S
    gs.MAX_WAIT_S = 0.1
    try:
        with mock.patch.object(gs, "free_vram_mb", lambda: 40000), mock.patch("time.sleep", lambda *a: None):
            with gs.gpu_slot(est_vram_mb=100, label="translate"):   # exempt → admits despite busy
                pass
            # the Qwen FALLBACK must NOT inherit the exemption — it waits + fail-closes while busy (D3/refinement)
            for lbl in ("translate_fallback", "summary", "analytics", "transcribe"):
                try:
                    with gs.gpu_slot(est_vram_mb=100, label=lbl):
                        raise AssertionError(f"{lbl} must NOT admit while the sidecar is busy")
                except GpuAdmissionError:
                    pass
    finally:
        gs.MAX_WAIT_S = old
        gs.register_external_busy(None)


# ================= G2: app-side busy probe =================
def test_g2_translation_service_busy_probe():
    from backend import jobs
    import io

    class _R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def _idle(u, timeout=5): return _R(b'{"ready":true,"busy":false}')
    def _busy(u, timeout=5): return _R(b'{"ready":true,"busy":true}')
    def _down(u, timeout=5): raise OSError("refused")
    with mock.patch("urllib.request.urlopen", _idle):
        ck(jobs._translation_service_busy("http://x") is False, "idle → not busy")
    with mock.patch("urllib.request.urlopen", _busy):
        ck(jobs._translation_service_busy("http://x") is True, "busy → busy")
    with mock.patch("urllib.request.urlopen", _down):
        ck(jobs._translation_service_busy("http://x") is True, "unreachable → busy (fail-closed)")
    ck(jobs._translation_service_busy("") is True, "no URL → busy (fail-closed)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("GPU safety G1/G2 tests OK")
