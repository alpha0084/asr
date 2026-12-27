"""P0.7: V2 enforces a hard worker ceiling that no path (DB settings, manual, autoscaler) can exceed."""
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("numpy")
_stub("soundfile")
_stub("faster_whisper")
_stub("faster_whisper.vad", VadOptions=object, get_speech_timestamps=lambda *a, **k: [])
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import jobs  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_hard_ceiling_v2_vs_v1():
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch.object(jobs.config, "V2_WORKER_CEILING", 1):
        ck(jobs._hard_ceiling() == 1, "V2 active → ceiling is the conservative V2 ceiling")
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", False), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v1"), \
         mock.patch.object(jobs.config, "MAX_WORKER_CONCURRENCY", 12):
        ck(jobs._hard_ceiling() == 12, "V1 keeps its normal cap (autoscaling preserved)")


def test_resize_clamps_to_v2_ceiling():
    # a backlog / DB-persisted request for 12 workers must be clamped to the V2 ceiling.
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch.object(jobs.config, "V2_WORKER_CEILING", 1), \
         mock.patch.object(jobs, "_spawn"):           # don't spawn real worker threads
        ck(jobs._resize(12) == 1, "resize(12) under V2 → clamped to 1")
        ck(jobs._desired == 1, "live target clamped")


def test_db_persisted_setting_cannot_override_ceiling():
    # set_concurrency(12) persists + resizes; under V2 the live target must still be clamped to 1.
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch.object(jobs.config, "V2_WORKER_CEILING", 1), \
         mock.patch.object(jobs, "_spawn"), \
         mock.patch.object(jobs.db, "set_setting"):
        jobs.set_concurrency(12)
        ck(jobs._desired == 1, "DB-requested 12 workers clamped to the V2 ceiling")


def test_autoscaler_ceiling_capped_by_v2():
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch.object(jobs.config, "V2_WORKER_CEILING", 1), \
         mock.patch("backend.metrics.headroom", return_value={"max_safe": 12}), \
         mock.patch.object(jobs, "_baseline", 12):
        ck(jobs._autoscale_ceiling() <= 1, "autoscaler cannot burst above the V2 ceiling")


if __name__ == "__main__":
    test_hard_ceiling_v2_vs_v1()
    test_resize_clamps_to_v2_ceiling()
    test_db_persisted_setting_cannot_override_ceiling()
    test_autoscaler_ceiling_capped_by_v2()
    print("v2 concurrency ceiling tests OK")
