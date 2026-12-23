"""Unit tests for the language-aware ASR router (pure logic, no models)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engines.asr.router import route


def test_indic_primary_routes_to_core_then_whisper():
    assert route("ml") == ["indic_core", "whisper_large_v3"]
    assert route("hi") == ["indic_core", "whisper_large_v3"]
    assert route("ta") == ["indic_core", "whisper_large_v3"]
    assert route("te") == ["indic_core", "whisper_large_v3"]


def test_hinglish_includes_flex():
    assert route("hinglish") == ["indic_core", "indic_flex", "whisper_large_v3"]


def test_english_prefers_turbo():
    assert route("en") == ["whisper_turbo", "whisper_large_v3"]
    assert route("accented_en") == ["whisper_turbo", "indic_core"]


def test_arabic_and_unknown_fall_to_large_v3():
    assert route("ar")[0] == "whisper_large_v3"
    assert route("unknown") == ["whisper_large_v3"]
    assert route(None) == ["whisper_large_v3"]


def test_unlisted_indic_uses_indic_default():
    assert route("kn") == ["indic_core", "whisper_large_v3"]      # explicit row
    assert route("bn") == ["indic_core", "whisper_large_v3"]      # INDIC_PRIMARY default


def test_overrides_merge_without_mutating_defaults():
    custom = route("ml", overrides={"ml": ["whisper_large_v3"]})
    assert custom == ["whisper_large_v3"]
    assert route("ml") == ["indic_core", "whisper_large_v3"]       # default intact


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("router tests OK")
