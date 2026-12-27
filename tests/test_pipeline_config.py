"""P0.6: ASR pipeline config is validated fail-closed — invalid/conflicting never silently runs V1."""
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "dotenv" not in sys.modules:
    m = types.ModuleType("dotenv"); m.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = m
from backend import config  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _resolve(ver=None, en=None):
    env = {}
    if ver is not None:
        env["ASR_PIPELINE_VERSION"] = ver
    if en is not None:
        env["ASR_V2_ENABLED"] = en
    with mock.patch.dict("os.environ", env, clear=False):
        # ensure the two keys reflect exactly this case
        for k in ("ASR_PIPELINE_VERSION", "ASR_V2_ENABLED"):
            if k not in env:
                __import__("os").environ.pop(k, None)
        return config.resolved_pipeline()


def _err(ver, en):
    try:
        _resolve(ver, en)
        return False
    except config.PipelineConfigError:
        return True


def test_valid_combinations():
    ck(_resolve("v1", "false") == ("v1", False), "v1+false → V1")
    ck(_resolve("v2", "true") == ("v2", True), "v2+true → V2")
    ck(_resolve(None, None) == ("v1", False), "unset default → V1 (valid default-off)")
    ck(_resolve("V2", "TRUE") == ("v2", True), "case-insensitive")


def test_conflicting_combinations_rejected():
    ck(_err("v2", "false"), "v2+false conflict rejected")
    ck(_err("v1", "true"), "v1+true conflict rejected")


def test_unknown_version_and_malformed_bool_rejected():
    ck(_err("v3", "true"), "unknown version rejected")
    ck(_err("v2", "maybe"), "malformed boolean rejected")
    ck(_err("", "false"), "empty version rejected")


def test_v2_requires_durable_preservation():
    # V2 active + preservation OFF → refused (preservation cannot be disabled while V2 runs).
    with mock.patch.dict("os.environ", {"ASR_PIPELINE_VERSION": "v2", "ASR_V2_ENABLED": "true"}), \
         mock.patch.object(config, "V2_DURABLE_INGEST", False):
        raised = False
        try:
            config.require_v2_preservation()
        except config.PipelineConfigError as e:
            raised = "preservation" in str(e).lower()
        ck(raised, "V2 active + durable off → refused")
    # V2 active + preservation ON → OK
    with mock.patch.dict("os.environ", {"ASR_PIPELINE_VERSION": "v2", "ASR_V2_ENABLED": "true"}), \
         mock.patch.object(config, "V2_DURABLE_INGEST", True):
        config.require_v2_preservation()          # no raise
    # V1 (preservation off) → OK (V1 unaffected)
    with mock.patch.dict("os.environ", {"ASR_PIPELINE_VERSION": "v1", "ASR_V2_ENABLED": "false"}), \
         mock.patch.object(config, "V2_DURABLE_INGEST", False):
        config.require_v2_preservation()          # no raise


if __name__ == "__main__":
    test_valid_combinations()
    test_conflicting_combinations_rejected()
    test_unknown_version_and_malformed_bool_rejected()
    test_v2_requires_durable_preservation()
    print("pipeline config validation tests OK")
