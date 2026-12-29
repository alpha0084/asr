"""M8: isolated vs MATERIAL English incompleteness. An isolated untranslated turn must NOT fail an
otherwise useful recording (delivered with a warning, native preserved, translation.complete stays false);
a material shortfall keeps the existing error/retry. Tests the pure decision helper — no DB/IO."""
import os
import sys
import types
from pathlib import Path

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

from backend import jobs  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _tr(required, translated):
    return {"required": True, "turns_requiring": required, "turns_translated": translated,
            "missing": max(0, required - translated), "complete": translated >= required}


def test_isolated_single_turn_is_not_material():
    # 9 of 10 translated → 1 isolated miss → NOT material → recording delivered, not errored
    ck(jobs._translation_material_incomplete(_tr(10, 9)) is False, "1/10 missing is isolated")
    ck(jobs._translation_material_incomplete(_tr(24, 23)) is False, "1/24 missing is isolated (the 2/24 case)")


def test_nothing_translated_is_material():
    ck(jobs._translation_material_incomplete(_tr(5, 0)) is True, "zero English while required → material")


def test_half_or_more_missing_is_material():
    ck(jobs._translation_material_incomplete(_tr(4, 2)) is True, "2/4 missing (50%) → material")
    ck(jobs._translation_material_incomplete(_tr(10, 4)) is True, "6/10 missing → material")
    ck(jobs._translation_material_incomplete(_tr(10, 6)) is False, "4/10 missing (<50%) → isolated")


def test_complete_and_none_required_are_not_material():
    ck(jobs._translation_material_incomplete(_tr(10, 10)) is False, "fully translated → not material")
    ck(jobs._translation_material_incomplete(_tr(0, 0)) is False, "nothing required → not material")


def test_threshold_boundary_matches_transcription_ratio():
    from backend import config
    # the translation material ratio shares the transcription safeguard knob (default 0.5)
    ck(abs(config.V2_UNRESOLVED_MATERIAL_RATIO - 0.5) < 1e-9, "default 50% safeguard")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("incompleteness (M8) tests OK")
