"""Admin dashboard B3 backend: the ADMIN-ONLY recording-detail builder handles all three stored formats
(V1, legacy V2, corrected V2) and never mislabels historical translations as validated; and the internal
native fields (text_native/full_text_native) NEVER leak into public_result / webhook_result."""
import json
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

from backend import admin_api, public  # noqa: E402

NATIVE, EN = "നമസ്തേ", "Hello"


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _v1(result_extra=None, turn_extra=None, target="English"):
    r = {"filename": "a.wav", "language": "ml", "target_language": target,
         "roles": {"agent": "Agent"}, "stats": {"per_speaker": {}},
         "turns": [{"speaker": "Agent", "start": 0, "end": 2, "text": EN, **(turn_extra or {})}],
         "full_text": EN}
    r.update(result_extra or {})
    return {"id": "v1", "status": "done", "result": r}


def _v2_legacy():
    return {"id": "v2l", "status": "done", "result": {
        "pipeline_version": "v2", "filename": "b.wav", "language": "ml",
        "roles": {"agent": "SPEAKER_00"}, "stats": {"per_speaker": {}},
        "turns": [{"speaker": "SPEAKER_00", "start": 0, "end": 2, "text": NATIVE, "text_translated": EN,
                   "language": "ml", "asr_engine": "indic_core", "asr_status": "ok", "quality_warnings": []}],
        "full_text": NATIVE, "full_text_translated": EN,
        "translation": {"complete": True}, "transcription": {"complete": True}, "warnings": []}}


def _v2_corrected():
    return {"id": "v2c", "status": "done", "result": {
        "pipeline_version": "v2", "filename": "c.wav", "language": "ml",
        "roles": {"agent": "SPEAKER_00"}, "stats": {"per_speaker": {}},
        "turns": [{"speaker": "SPEAKER_00", "start": 0, "end": 2, "text": EN, "text_native": NATIVE,
                   "text_translated": EN, "language": "ml", "asr_engine": "indic_core",
                   "asr_status": "ok", "quality_warnings": ["translation_unresolved:window_0:hard"]}],
        "full_text": EN, "full_text_native": NATIVE, "full_text_translated": EN,
        "translation": {"complete": False}, "transcription": {"complete": True}, "warnings": []}}


# ---- format handling ----
def test_v1_detail():
    # whisper provenance in params → attributed to whisper (NOT assumed — read from metadata)
    d = admin_api._recording_detail(_v1(result_extra={"params": {"whisper_model": "large-v3"}}))
    ck(d["format"] == "v1", d["format"])
    ck(d["turns"][0]["english"] == EN and d["turns"][0]["native"] == "", "V1: English in text, no native")
    ck(d["translation_validated"] is False and d["translation_source"] == "v1_whisper", "V1 whisper not 'validated'")


def test_v1_engine_attribution_not_assumed():
    # Gemini call → must be v1_gemini, never v1_whisper
    dg = admin_api._recording_detail(_v1(result_extra={"engine": "gemini", "gemini_model": "gemini-2.0"}))
    ck(dg["translation_source"] == "v1_gemini", f"gemini V1 attributed: {dg['translation_source']}")
    # no provenance anywhere → honest unknown, not a whisper guess
    du = admin_api._recording_detail(_v1())
    ck(du["translation_source"] == "v1_unknown", f"absent provenance → unknown: {du['translation_source']}")
    # per-turn engine evidence as a last resort
    dt = admin_api._recording_detail(_v1(turn_extra={"asr_engine": "gemini"}))
    ck(dt["translation_source"] == "v1_gemini", f"turn-level gemini evidence: {dt['translation_source']}")


def test_validation_vocabulary():
    # corrected V2 with a translation request → automated checks passed
    v = admin_api._recording_detail(_v2_corrected())["translation_validation"]
    ck(v["code"] == "automated_checks_passed" and v["label"] == "Automated checks passed", v)
    ck(v["automated_only"] is True, "validation is automated-only, never human")
    # V1/legacy with a translation → unvalidated historical
    ck(admin_api._recording_detail(_v1(result_extra={"params": {"whisper_model": "x"}}))
       ["translation_validation"]["code"] == "unvalidated_historical", "V1 historical")
    ck(admin_api._recording_detail(_v2_legacy())["translation_validation"]["code"] == "unvalidated_historical",
       "legacy V2 historical")
    # no translation requested → nothing to validate
    ck(admin_api._recording_detail(_v1(target=""))["translation_validation"]["code"] == "validation_unavailable",
       "no target language → validation unavailable")


def test_v2_legacy_detail():
    d = admin_api._recording_detail(_v2_legacy())
    ck(d["format"] == "v2_legacy", d["format"])
    ck(d["turns"][0]["native"] == NATIVE and d["turns"][0]["english"] == EN, "legacy: text=native, tr=English")
    ck(d["full_text_native"] == NATIVE and d["full_text_english"] == EN, "legacy full_text split")
    ck(d["translation_validated"] is False and d["translation_source"] == "v2_legacy_unvalidated",
       "legacy V2 English NOT labelled validated")
    ck(d["turns"][0]["asr_engine"] == "indic_core", "engine surfaced")


def test_v2_corrected_detail():
    d = admin_api._recording_detail(_v2_corrected())
    ck(d["format"] == "v2_corrected", d["format"])
    ck(d["turns"][0]["english"] == EN and d["turns"][0]["native"] == NATIVE, "corrected: text=English, text_native")
    ck(d["full_text_english"] == EN and d["full_text_native"] == NATIVE, "corrected full_text split")
    ck(d["translation_validated"] is True and d["translation_source"] == "v2_validated_assembly", "validated")
    ck(d["turns"][0]["unresolved_translation"] is True, "unresolved indicator from the turn warning")
    ck(d["completeness"]["translation"]["complete"] is False, "translation completeness surfaced")


# ---- the critical leak check ----
def test_native_fields_never_leak_into_public_or_webhook():
    job = _v2_corrected()
    for builder in (public.public_result, public.transcript_result, public.webhook_result):
        blob = json.dumps(builder(job), ensure_ascii=False)
        ck("text_native" not in blob, f"{builder.__name__} leaked text_native")
        ck("full_text_native" not in blob, f"{builder.__name__} leaked full_text_native")
        ck("textNative" not in blob and "fullTextNative" not in blob, f"{builder.__name__} leaked camel native")
    # the native SCRIPT still appears in public ONLY where the contract intends (corrected V2 public text
    # is English → native script must be absent there); admin detail is the only place native is exposed.
    pub = json.dumps(public.public_result(job), ensure_ascii=False)
    ck(NATIVE not in pub, "corrected-V2 public payload carries English only, no native script")
    ck(NATIVE in json.dumps(admin_api._recording_detail(job), ensure_ascii=False), "admin detail DOES expose native")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("admin recording-detail + leak tests OK")
