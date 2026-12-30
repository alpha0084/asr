"""F2: Arm E must not start claiming jobs unless its translation service is ready. Tests the fail-closed
startup gate (_assert_translation_service_ready): no-op when the translator isn't IndicTrans2; raises when
the sidecar URL is unset / unreachable / not ready; passes once /health reports ready. No net — urlopen
and the wait loop are stubbed."""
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


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import jobs, config  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _Resp:
    def __init__(self, body):
        self._body = body
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def read(self):
        import json
        return json.dumps(self._body).encode()


def test_noop_when_translator_not_indictrans2():
    with mock.patch.object(config, "candidate_config", lambda: {"translator": "qwen"}):
        jobs._assert_translation_service_ready()   # must NOT raise, must NOT need a URL


def test_raises_when_url_unset():
    with mock.patch.object(config, "candidate_config", lambda: {"translator": "indictrans2"}), \
         mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": ""}):
        try:
            jobs._assert_translation_service_ready()
            raise AssertionError("expected PipelineConfigError when the sidecar URL is unset")
        except config.PipelineConfigError as e:
            ck("INDICTRANS2_SIDECAR_URL" in str(e), f"clear error: {e}")


def test_passes_when_health_ready():
    with mock.patch.object(config, "candidate_config", lambda: {"translator": "indictrans2"}), \
         mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": "http://indictrans2:8081"}), \
         mock.patch("urllib.request.urlopen", return_value=_Resp({"status": "ok", "ready": True})):
        jobs._assert_translation_service_ready()   # ready → returns without raising


def test_raises_when_never_ready():
    with mock.patch.object(config, "candidate_config", lambda: {"translator": "indictrans2"}), \
         mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": "http://indictrans2:8081"}), \
         mock.patch.object(config, "V2_TRANSLATION_SERVICE_WAIT_S", 0.01), \
         mock.patch("urllib.request.urlopen", return_value=_Resp({"status": "loading", "ready": False})), \
         mock.patch("time.sleep", lambda *a: None):
        try:
            jobs._assert_translation_service_ready()
            raise AssertionError("expected PipelineConfigError when the service never reports ready")
        except config.PipelineConfigError as e:
            ck("not ready" in str(e), f"fail-closed on not-ready: {e}")


def test_raises_when_unreachable():
    with mock.patch.object(config, "candidate_config", lambda: {"translator": "indictrans2"}), \
         mock.patch.dict(os.environ, {"INDICTRANS2_SIDECAR_URL": "http://indictrans2:8081"}), \
         mock.patch.object(config, "V2_TRANSLATION_SERVICE_WAIT_S", 0.01), \
         mock.patch("urllib.request.urlopen", side_effect=OSError("connection refused")), \
         mock.patch("time.sleep", lambda *a: None):
        try:
            jobs._assert_translation_service_ready()
            raise AssertionError("expected PipelineConfigError when the service is unreachable")
        except config.PipelineConfigError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("F2 readiness-gate tests OK")
