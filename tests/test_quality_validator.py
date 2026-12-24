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


def test_latin_dominant_malayalam_flagged():
    # the real Whisper failure: a Malayalam call transcribed entirely in Latin (romanized),
    # no native script -> must be flagged + retried (not passed as ok)
    v = validate("sir i am calling from nexora capital market how are you today sir",
                 expected_lang="ml", detected_lang="ml", duration_s=10.0)
    assert v.status == "retry_recommended" and v.retry_reason == "script_mismatch"
    assert any(w.startswith("latin_dominant_for_ml") for w in v.warnings)


def test_mostly_malayalam_with_english_terms_ok():
    # legitimate code-mix: dominant Malayalam + a few English terms -> ok (not flagged)
    v = validate("സർ നിങ്ങളുടെ account number ഒന്ന് പറയാമോ ഞാൻ help ചെയ്യാം സർ",
                 expected_lang="ml", detected_lang="ml", duration_s=8.0)
    assert v.status == "ok"
    assert not any("latin_dominant" in w for w in v.warnings)


def test_hindi_devanagari_ok():
    v = validate("नमस्ते सर आप कैसे हैं मैं आपकी मदद करना चाहता हूँ",
                 expected_lang="hi", detected_lang="hi", duration_s=6.0)
    assert v.status == "ok"


def test_latin_dominant_hindi_flagged():
    v = validate("namaste sir aap kaise hain main aapki madad karna chahta hoon",
                 expected_lang="hi", detected_lang="hi", duration_s=6.0)
    assert any(w.startswith("latin_dominant_for_hi") for w in v.warnings)


def test_tamil_and_telugu_native_ok():
    assert validate("வணக்கம் சார் நான் உங்களுக்கு உதவ விரும்புகிறேன்",
                    expected_lang="ta", detected_lang="ta", duration_s=5.0).status == "ok"
    assert validate("నమస్కారం సార్ నేను మీకు సహాయం చేయాలనుకుంటున్నాను",
                    expected_lang="te", detected_lang="te", duration_s=5.0).status == "ok"


if __name__ == "__main__":
    for fn in [val for k, val in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("quality_validator tests OK")
