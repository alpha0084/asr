"""Unit tests for the ASR quality validator (pure logic, no models)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engines.asr.quality_validator import validate


def test_clean_malayalam_passes():
    v = validate("നിങ്ങൾക്ക് എന്ത് സഹായമാണ് വേണ്ടത്", expected_lang="ml",
                 detected_lang="ml", duration_s=5.0)
    assert v.status == "ok"
    assert v.dominant_script == "malayalam"


def test_punjabi_for_malayalam_flagged():
    # the real failure: Whisper emits Gurmukhi for a Malayalam call
    v = validate("ਫੱਣ੍ਡੁ ਇਨ ਆ ਦੇ ਲ੍ਹ ਹੀ ਸਾਰੁ ਪਾ ਆ ਦੇ ਸਾਰੁ", expected_lang="ml",
                 detected_lang="pa", duration_s=10.0)
    assert v.status == "retry_recommended"
    assert v.retry_reason == "unexpected_script"


def test_empty_despite_speech_retries():
    v = validate("", expected_lang="ml", detected_lang=None, duration_s=8.0, had_speech=True)
    assert v.status == "retry_recommended" and v.retry_reason == "empty_despite_speech"


def test_empty_short_silence_ok():
    v = validate("", expected_lang="ml", detected_lang=None, duration_s=0.5, had_speech=True)
    assert v.status == "ok"


def test_repetition_loop_flagged():
    v = validate(("i have been here " * 10).strip(), expected_lang="en",
                 detected_lang="en", duration_s=30.0)
    assert "repetitive_output" in v.warnings


def test_latin_english_ok():
    v = validate("hello sir how can i help you today", expected_lang="en",
                 detected_lang="en", duration_s=4.0)
    assert v.status == "ok"


def test_code_mixed_latin_in_malayalam_ok():
    # English words inside Malayalam are legitimate (Latin always allowed for ml)
    v = validate("സർ account number ഒന്ന് പറയാമോ", expected_lang="ml",
                 detected_lang="ml", duration_s=5.0)
    assert v.status == "ok"


def test_language_disagreement_warned_not_failed():
    v = validate("hello sir", expected_lang="ml", detected_lang="en", duration_s=3.0)
    assert any(w.startswith("language_disagreement") for w in v.warnings)


if __name__ == "__main__":
    for fn in [val for k, val in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("quality_validator tests OK")
