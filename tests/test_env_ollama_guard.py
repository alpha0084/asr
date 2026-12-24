"""Unit tests for the V2 Ollama endpoint guard (P0-2): V2 must never use production Ollama."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engines import _env


def _with_host(host, prod=None):
    old_h, old_p = os.environ.get("OLLAMA_HOST"), os.environ.get("PROD_OLLAMA_HOSTS")
    if host is None:
        os.environ.pop("OLLAMA_HOST", None)
    else:
        os.environ["OLLAMA_HOST"] = host
    if prod is not None:
        os.environ["PROD_OLLAMA_HOSTS"] = prod
    try:
        return _env.require_v2_ollama()
    finally:
        for k, v in (("OLLAMA_HOST", old_h), ("PROD_OLLAMA_HOSTS", old_p)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _raises(host, prod=None):
    try:
        _with_host(host, prod)
        return False
    except _env.V2OllamaConfigError:
        return True


def test_missing_host_rejected():
    assert _raises(None)


def test_prod_service_name_rejected():
    assert _raises("ollama:11434")


def test_colocated_default_rejected():
    assert _raises("127.0.0.1:11434")
    assert _raises("localhost:11434")


def test_dedicated_v2_host_accepted():
    assert _with_host("ollama-v2:11434") == "ollama-v2:11434"


def test_case_insensitive_rejection():
    assert _raises("OLLAMA:11434")


def test_configurable_prod_list():
    # a host classified as prod via env is rejected; others pass
    assert _raises("myprod:11434", prod="myprod:11434")
    assert _with_host("ollama-v2:11434", prod="myprod:11434") == "ollama-v2:11434"


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("env ollama-guard tests OK")
