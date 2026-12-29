"""M2: the benchmark must score native accuracy against the NATIVE field and English against the ENGLISH
field, across all three stored formats. Regression: native and English texts are made deliberately
different so a field mix-up (the bug where native WER read full_text, now English) is caught."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from benchmarks.pipeline_bench import _english_hyp, _native_hyp, _unresolved_speech_seconds  # noqa: E402

NATIVE = "നമസ്കാരം എല്ലാവർക്കും"      # distinct Malayalam
ENGLISH = "hello everyone"            # distinct English


def ck(c, m):
    if not c:
        raise AssertionError(m)


def test_corrected_v2_fields():
    # corrected V2: full_text = English, full_text_native = native
    res = {"pipeline_version": "v2", "full_text": ENGLISH, "full_text_translated": ENGLISH,
           "full_text_native": NATIVE}
    ck(_english_hyp(res) == ENGLISH, f"English from full_text: {_english_hyp(res)!r}")
    ck(_native_hyp(res) == NATIVE, f"native from full_text_native (NOT full_text/English): {_native_hyp(res)!r}")
    ck(_native_hyp(res) != ENGLISH, "native scoring must not read the English field")


def test_legacy_v2_fields():
    # legacy V2: full_text = native, full_text_translated = English, no full_text_native
    res = {"pipeline_version": "v2", "full_text": NATIVE, "full_text_translated": ENGLISH}
    ck(_english_hyp(res) == ENGLISH, "English from full_text_translated")
    ck(_native_hyp(res) == NATIVE, "native from full_text")


def test_v1_fields():
    # V1: full_text = English, no native transcript at all
    res = {"full_text": ENGLISH}
    ck(_english_hyp(res) == ENGLISH, "English from full_text")
    ck(_native_hyp(res) is None, "V1 has no native transcript to score (None, not English)")


def test_unresolved_speech_diagnostic():
    res = {"turns": [{"start": 0, "end": 3, "quality_warnings": []},
                     {"start": 3, "end": 8, "quality_warnings": ["translation_unresolved:window_0:hard"]},
                     {"start": 8, "end": 10, "quality_warnings": ["translation_unresolved:quality:numeric_mismatch"]}]}
    ck(_unresolved_speech_seconds(res) == 7.0, f"5s + 2s unresolved: {_unresolved_speech_seconds(res)}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("benchmark scoring-field (M2) tests OK")
