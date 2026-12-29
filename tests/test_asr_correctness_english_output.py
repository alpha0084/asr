"""V2 correctness A (E1) + E6 — internal transcript assembly delivers validated English while preserving
native internally, and summary/scorecard input is the English transcript. Invented text, no GPU/net/model."""
import importlib
import os
import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
sys.path.insert(0, str(_TESTS.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _H():
    # imported lazily (inside tests): the harness module stubs numpy at import, and this file sorts before
    # test_indic_batch in collection — a top-level import would stub numpy before that module loads it.
    return importlib.import_module("test_runner_v2_integration")


def ck(c, m):
    if not c:
        raise AssertionError(m)


def test_a_delivers_english_and_preserves_native():
    H = _H()
    from backend.pipeline import runner_v2
    with H._patched(chunk_fn=lambda: (H._res(" നമസ്കാരം", "ml"), "indic_core",
                                      [{"engine": "indic_core", "status": "ok"}]),
                    translate_fn=lambda turns: [t.update(text_translated="Hello there") for t in turns]):
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", target_language="English")
    t0 = r["turns"][0]
    ck(t0["text"] == "Hello there", f"delivered text is English: {t0['text']!r}")
    ck(t0["text_native"] == " നമസ്കാരം", "native preserved internally in text_native")
    ck(t0["text_translated"] == "Hello there", "text_translated stays filled (English)")
    ck("Hello there" in r["full_text"] and not any(ord(c) > 0x24F for c in r["full_text"]),
       f"full_text is English, no native script: {r['full_text']!r}")
    ck("നമസ" in r["full_text_native"], "full_text_native preserves the native join")


def test_a_blank_english_never_native_fallback():
    H = _H()
    from backend.pipeline import runner_v2
    with H._patched(translate_fn=lambda turns: None):   # leaves text_translated empty
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", target_language="English")
    ck(all(t["text"] == "" for t in r["turns"]), "no English → delivered text blank, NOT native")
    ck(all(t["text_native"] for t in r["turns"]), "native still preserved internally")
    ck(r["full_text"] == "", "full_text blank, not native")


def test_a_no_translation_requested_keeps_native_v1_style():
    H = _H()
    from backend.pipeline import runner_v2
    with H._patched(chunk_fn=lambda: (H._res("hello world", "en"), "whisper_turbo",
                                      [{"engine": "whisper_turbo", "status": "ok"}])):
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", target_language="")
    ck(r["turns"][0]["text"] == "hello world", "no translation requested → native in text (V1-style)")
    ck(r["turns"][0]["text_native"] == "hello world", "text_native mirrors it")


def test_e6_summary_scorecard_input_is_english_with_numbers_and_speakers():
    H = _H()
    from backend.pipeline import runner_v2
    from backend.utils import transcript_text
    with H._patched(chunk_fn=lambda: (H._res("२५ രൂപ", "ml"), "indic_core",
                                      [{"engine": "indic_core", "status": "ok"}]),
                    translate_fn=lambda turns: [t.update(text_translated="25 rupees received") for t in turns]):
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", target_language="English")
    txt = transcript_text(r["turns"])                    # summarize.py / analyze.py feed this to the LLM
    ck("25 rupees received" in txt, f"summary/scorecard input is English: {txt!r}")
    ck("25" in txt, "numeric value intact in stage input")
    ck(r["turns"][0]["speaker"] in txt, "speaker attribution present in stage input")
    ck(not any(ord(c) > 0x24F for c in txt), "stage input carries no native-script text")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("V2 correctness English-output (A) + E6 tests OK")
