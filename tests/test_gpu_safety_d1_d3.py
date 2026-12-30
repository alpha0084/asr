"""D1-D3 GPU synchronization. D1: API/ingestion start independent of sidecar readiness; GPU transcription
is gated (non-terminating, bounded, fail-closed) until the sidecar is ready+idle; summary/analytics +
ingestion are not blocked by that gate. D2: V2 summary/scorecard go through the GPU scheduler (ext-busy
gate) with the Qwen estimate; V1 does not. D3: a status is IDLE only when ready===True AND busy===False;
everything else (missing fields, wrong types, malformed, unreachable) fails closed."""
import os
import sys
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

from backend import jobs, config  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ================= D3: strict idle interpretation =================
def test_d3_idle_only_when_ready_true_and_busy_false():
    import io

    class _R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def opener(payload):
        return lambda u, timeout=5: _R(payload)

    cases = {
        b'{"ready":true,"busy":false}': False,     # the ONLY idle case
        b'{}': True,                               # Box's reproduced case — empty → busy
        b'{"ready":true}': True,                   # missing busy → busy
        b'{"busy":false}': True,                   # missing ready → busy
        b'{"ready":true,"busy":"false"}': True,    # wrong type → busy
        b'{"ready":1,"busy":0}': True,             # wrong type → busy
        b'{"ready":false,"busy":false}': True,     # not ready → busy
        b'not json <<<': True,                     # malformed → busy
    }
    for payload, expect_busy in cases.items():
        with mock.patch("urllib.request.urlopen", opener(payload)):
            got = jobs._translation_service_busy("http://x")
        ck(got is expect_busy, f"{payload!r}: busy={got} expected {expect_busy}")
    with mock.patch("urllib.request.urlopen", side_effect=OSError("down")):
        ck(jobs._translation_service_busy("http://x") is True, "unreachable → busy")
    ck(jobs._translation_service_busy("") is True, "no URL → busy")


# ================= D1: transcription readiness gate =================
def _arm_e():
    return mock.patch.multiple(config,
                               resolved_pipeline=lambda: ("v2", True),
                               candidate_config=lambda: {"translator": "indictrans2"})


def test_d1_gate_not_armE_always_ready():
    with mock.patch.object(config, "resolved_pipeline", lambda: ("v2", True)), \
         mock.patch.object(config, "candidate_config", lambda: {"translator": "qwen"}):
        ck(jobs._transcription_gpu_ready() is True, "non-Arm-E needs no sidecar → ready")


def test_d1_gate_blocks_until_ready_and_idle():
    jobs._sidecar_ready_confirmed = False
    with _arm_e(), mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": "http://s:8081"}):
        # unavailable / not ready → not ready
        with mock.patch.object(jobs, "_sidecar_ready", lambda u: False):
            ck(jobs._transcription_gpu_ready() is False, "sidecar not ready → gate blocks")
        # ready but busy → still blocked
        with mock.patch.object(jobs, "_sidecar_ready", lambda u: True), \
             mock.patch.object(jobs, "_translation_service_busy", lambda u: True):
            ck(jobs._transcription_gpu_ready() is False, "ready but busy → gate blocks")
        # ready + idle → allowed (becomes ready later)
        with mock.patch.object(jobs, "_sidecar_ready", lambda u: True), \
             mock.patch.object(jobs, "_translation_service_busy", lambda u: False):
            ck(jobs._transcription_gpu_ready() is True, "ready + idle → GPU transcription allowed")


def test_d1_gate_url_unset_fail_closed():
    with _arm_e(), mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": ""}):
        ck(jobs._transcription_gpu_ready() is False, "Arm E with no URL → fail closed")


def test_d1_process_one_gates_transcribe_but_not_other_work():
    calls = {"transcribe": 0, "summary": 0}
    with mock.patch.object(jobs, "_transcription_gpu_ready", lambda: False), \
         mock.patch.object(jobs.db, "claim_transcribe",
                           side_effect=lambda: calls.__setitem__("transcribe", calls["transcribe"] + 1)), \
         mock.patch.object(jobs.db, "claim_stage", side_effect=lambda s: (calls.__setitem__("summary", 1), None)[1]):
        did = jobs._process_one()
    ck(calls["transcribe"] == 0, "transcription NOT claimed while the gate blocks (no GPU work started)")
    ck(calls["summary"] == 1, "summary/analytics claims still attempted (other work not blocked)")
    ck(did is False, "no work done this cycle; worker will retry (non-terminating)")


def test_d1_process_one_claims_transcribe_when_ready():
    ran = {"n": 0}
    with mock.patch.object(jobs, "_transcription_gpu_ready", lambda: True), \
         mock.patch.object(jobs.db, "claim_transcribe", lambda: {"id": "j"}), \
         mock.patch.object(jobs, "_run_transcribe", lambda claim: ran.__setitem__("n", 1)):
        did = jobs._process_one()
    ck(did is True and ran["n"] == 1, "ready → transcription claimed + run")


# ================= D2: summary/scorecard GPU admission =================
def test_d2_v2_summary_routes_through_gpu_slot():
    import contextlib
    labels = []

    @contextlib.contextmanager
    def _spy_slot(est_vram_mb=0, label="", **k):
        labels.append(label)
        yield
    with mock.patch.object(jobs, "_use_v2", lambda: True), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", _spy_slot), \
         mock.patch.object(jobs.runner, "add_summary", lambda result, **k: result.__setitem__("summary", {"summary": "ok"})), \
         mock.patch.object(jobs.db, "set_recording"), mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit"):
        jobs._run_stage({"id": "j", "result_json": {"summary": {}}, "request_params": {}}, "summary")
    ck("summary" in labels, f"V2 summary acquired a gpu_slot labelled 'summary': {labels}")


def test_d2_v2_summary_blocked_while_sidecar_busy():
    from backend.infrastructure.gpu_scheduler import GpuAdmissionError
    import contextlib

    @contextlib.contextmanager
    def _busy_slot(est_vram_mb=0, label="", **k):
        raise GpuAdmissionError(f"gpu_slot[{label}]: external translation service still busy")
        yield
    ran = {"add": 0}
    requeues = []
    with mock.patch.object(jobs, "_use_v2", lambda: True), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", _busy_slot), \
         mock.patch.object(jobs.runner, "add_summary", lambda *a, **k: ran.__setitem__("add", 1)), \
         mock.patch.object(jobs.db, "set_recording"), \
         mock.patch.object(jobs.db, "requeue_stage_gpu", side_effect=lambda jid, st, **kw: requeues.append(st)), \
         mock.patch.object(jobs, "_clear_live"), mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_stage({"id": "j", "result_json": {}, "request_params": {}}, "summary")
    ck(ran["add"] == 0, "Qwen summary did NOT run while the sidecar was busy (admission rejected first)")
    # D2 recovery: a temporary admission refusal REQUEUES the stage (auto-recovers), it does NOT error.
    ck(requeues == ["summary"], f"blocked stage → merge-requeued for auto-recovery: {requeues}")


def test_d2_v1_summary_no_gpu_slot():
    import contextlib
    labels = []

    @contextlib.contextmanager
    def _spy_slot(est_vram_mb=0, label="", **k):
        labels.append(label)
        yield
    with mock.patch.object(jobs, "_use_v2", lambda: False), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", _spy_slot), \
         mock.patch.object(jobs.runner, "add_summary", lambda result, **k: result.__setitem__("summary", {"summary": "ok"})), \
         mock.patch.object(jobs.db, "set_recording"), mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit"):
        jobs._run_stage({"id": "j", "result_json": {"summary": {}}, "request_params": {}}, "summary")
    ck(labels == [], "V1 summary does NOT acquire a gpu_slot (behaviour unchanged)")


# ================= D2 recovery: temporary admission refusal auto-recovers =================
import contextlib  # noqa: E402
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402


@contextlib.contextmanager
def _refuse_slot(est_vram_mb=0, label="", **k):
    raise GpuAdmissionError(f"gpu_slot[{label}]: external translation service still busy")
    yield


def _run_stage_capture(stage, p=None, admit_refuses=True, add_ok=True):
    """Drive _run_stage with the GPU slot refusing (or admitting) and capture set_recording writes, the
    JSONB-merge requeues (requeue_stage_gpu), and webhooks."""
    writes, emits, requeues = [], [], []
    slot = _refuse_slot if admit_refuses else (lambda **k: contextlib.nullcontext())

    def _add(result, **k):
        result["summary"] = {"summary": "ok"}
        result["analytics"] = {"scorecard": [{"x": 1}], "overall_score": 80}
    with mock.patch.object(jobs, "_use_v2", lambda: True), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", slot), \
         mock.patch.object(jobs.runner, "add_summary", _add), \
         mock.patch.object(jobs.runner, "add_analytics", lambda result, **k: _add(result)), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: writes.append(kw)), \
         mock.patch.object(jobs.db, "requeue_stage_gpu", side_effect=lambda jid, st, **kw: requeues.append((st, kw))), \
         mock.patch.object(jobs, "_record_run"), mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: emits.append(ev)):
        jobs._run_stage({"id": "j", "result_json": {}, "request_params": (p or {})}, stage)
    return writes, emits, requeues


def test_d2rec_refused_summary_requeues_via_merge_no_webhook():
    writes, emits, requeues = _run_stage_capture("summary", admit_refuses=True)
    ck(len(requeues) == 1 and requeues[0][0] == "summary", f"temporary refusal → requeue (not a full write): {requeues}")
    kw = requeues[0][1]
    ck(kw.get("next_attempt_at") is not None, "persisted retry delay set (survives restart, backoff)")
    ck(kw.get("retry_key") == "_summary_gpu_retries" and kw.get("retry_val") == 1, f"separate bounded counter: {kw}")
    # request-parameter PRESERVATION: NO set_recording(request_params=…) that could clobber a concurrent
    # scorecard template — the counter is MERGED via requeue_stage_gpu instead.
    ck(all("request_params" not in w for w in writes), "no full request_params overwrite on requeue")
    ck(emits == [], "NO premature error/success webhook on temporary refusal")


def test_d2rec_refused_scorecard_requeues_via_merge():
    _, _, requeues = _run_stage_capture("analytics", admit_refuses=True)
    ck(len(requeues) == 1 and requeues[0][0] == "analytics", f"scorecard refusal → merge-requeue: {requeues}")
    ck(requeues[0][1].get("retry_key") == "_analytics_gpu_retries" and requeues[0][1].get("retry_val") == 1,
       f"analytics GPU-retry counter merged: {requeues[0][1]}")


def test_d2rec_recovers_when_service_becomes_idle():
    # after N refusals the counter grows; once the slot admits, the stage completes + emits the normal event
    writes, emits, _ = _run_stage_capture("summary", p={"_summary_gpu_retries": 5}, admit_refuses=False)
    last = writes[-1]
    ck(last.get("summary_status") == "done", f"admits when idle → completes: {last}")
    ck(last.get("next_attempt_at") is None, "retry delay cleared on success")
    ck(emits == ["summarized"], f"the EXISTING completion webhook fires on success: {emits}")


def test_d2rec_bounded_retries_then_error():
    # at the retry ceiling, a further refusal becomes an explicit error (never an infinite loop)
    writes, emits, requeues = _run_stage_capture(
        "summary", p={"_summary_gpu_retries": config.V2_STAGE_GPU_MAX_RETRIES}, admit_refuses=True)
    ck(requeues == [], "ceiling reached → NOT requeued again")
    last = writes[-1]
    ck("error" in str(last.get("summary_status", "")) and "gpu_unavailable" in str(last.get("summary_status")),
       f"exhausted GPU retries → explicit error (bounded): {last}")
    ck(emits == [], "still no webhook on the bounded GPU error")


def test_d2rec_genuine_execution_error_unchanged():
    # a REAL execution failure (not admission) still errors at once — does NOT consume the GPU-retry path
    writes = []
    def _boom(result, **k):
        raise RuntimeError("missing turns")
    with mock.patch.object(jobs, "_use_v2", lambda: True), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", lambda **k: contextlib.nullcontext()), \
         mock.patch.object(jobs.runner, "add_summary", _boom), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: writes.append(kw)), \
         mock.patch.object(jobs, "_clear_live"):
        jobs._run_stage({"id": "j", "result_json": {}, "request_params": {}}, "summary")
    last = writes[-1]
    ck("error: RuntimeError" in str(last.get("summary_status", "")), f"genuine failure → immediate error: {last}")
    ck("_summary_gpu_retries" not in (last.get("request_params") or {}), "genuine failure does NOT use the GPU-retry budget")


def test_d2rec_stage_claim_gated_until_sidecar_idle():
    # _process_one must not CLAIM a stage while the sidecar is busy (avoids claim→refuse→requeue churn)
    claimed = []
    with mock.patch.object(jobs, "_transcription_gpu_ready", lambda: True), \
         mock.patch.object(jobs.db, "claim_transcribe", lambda: None), \
         mock.patch.object(jobs, "_stage_gpu_ready", lambda: False), \
         mock.patch.object(jobs.db, "claim_stage", side_effect=lambda s: claimed.append(s)):
        did = jobs._process_one()
    ck(claimed == [] and did is False, "no stage claimed while the sidecar is busy (re-tried later)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("GPU safety D1-D3 tests OK")
