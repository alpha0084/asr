"""P0.10: Indic Core loads from the local snapshot OFFLINE; missing/invalid local model = explicit error."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.asr import indic_core as ic  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _engine():
    return ic._IndicTranscribeEngine("indic_core", "bodhan-ai/indic-transcribe-core",
                                     supports_modes=True, default_revision="rev123")


def _fake_hf(cached=None, info=None):
    """Fake huggingface_hub: snapshot_download returns `cached` when local_files_only, else `info`
    (a download). model_info records that the network access-check ran."""
    mod = types.ModuleType("huggingface_hub")
    calls = {"model_info": 0, "download": 0}

    def snapshot_download(repo, revision=None, ignore_patterns=None, local_files_only=False, token=None):
        if local_files_only:
            if cached is None:
                raise FileNotFoundError("not in cache")
            return cached
        calls["download"] += 1
        return info

    class HfApi:
        def __init__(self, token=None):
            pass
        def model_info(self, repo, revision=None):
            calls["model_info"] += 1
    mod.snapshot_download = snapshot_download
    mod.HfApi = HfApi
    return mod, calls


def test_cached_loads_offline_without_network_or_token():
    mod, calls = _fake_hf(cached="/snap/core")
    with mock.patch.dict(sys.modules, {"huggingface_hub": mod}), \
         mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HF_TOKEN", None)
        d = _engine()._resolve_snapshot()
    ck(d == "/snap/core", "cached snapshot returned")
    ck(calls["model_info"] == 0 and calls["download"] == 0, "no network access-check / download when cached")


def test_not_cached_offline_is_explicit_error():
    mod, _ = _fake_hf(cached=None)
    with mock.patch.dict(sys.modules, {"huggingface_hub": mod}), \
         mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=False):
        raised = False
        try:
            _engine()._resolve_snapshot()
        except RuntimeError as e:
            raised = "offline" in str(e).lower()
    ck(raised, "no cache + offline → explicit RuntimeError (no silent degrade)")


def test_not_cached_online_without_token_errors():
    mod, _ = _fake_hf(cached=None, info="/snap/dl")
    with mock.patch.dict(sys.modules, {"huggingface_hub": mod}), \
         mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HF_HUB_OFFLINE", None)
        raised = False
        try:
            _engine()._resolve_snapshot()
        except RuntimeError as e:
            raised = "token" in str(e).lower()
    ck(raised, "no cache + online + no token → explicit error")


def test_not_cached_online_with_token_provisions():
    mod, calls = _fake_hf(cached=None, info="/snap/dl")
    with mock.patch.dict(sys.modules, {"huggingface_hub": mod}), \
         mock.patch.dict(os.environ, {"HF_TOKEN": "tok"}, clear=False):
        os.environ.pop("HF_HUB_OFFLINE", None)
        d = _engine()._resolve_snapshot()
    ck(d == "/snap/dl", "provisioned via download")
    ck(calls["model_info"] == 1 and calls["download"] == 1, "access-check + download ran once")


def test_invalid_snapshot_is_explicit_error():
    # snapshot dir exists but lacks the custom package → explicit error, NOT silent degrade.
    import tempfile
    d = tempfile.mkdtemp()
    eng = _engine()
    with mock.patch.object(eng, "_resolve_snapshot", return_value=d):
        raised = False
        try:
            eng.load()
        except RuntimeError as e:
            raised = "missing/invalid" in str(e)
    ck(raised, "invalid local snapshot → explicit error")


if __name__ == "__main__":
    test_cached_loads_offline_without_network_or_token()
    test_not_cached_offline_is_explicit_error()
    test_not_cached_online_without_token_errors()
    test_not_cached_online_with_token_provisions()
    test_invalid_snapshot_is_explicit_error()
    print("indic core offline startup tests OK")
