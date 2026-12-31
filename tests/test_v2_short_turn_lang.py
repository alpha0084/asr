"""P0-C: short-turn language routing guard. A short/uncertain turn must NOT be routed to the English
engine purely because the speaker's inherited language is English on a non-English-primary call — it
falls back to automatic detection instead. Genuine English-primary calls keep English. No forcing."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

from backend import config  # noqa: E402
from backend.engines.language.base import UNKNOWN, LanguageProfile, LanguageResult  # noqa: E402
from backend.engines.language.language_profile import segment_language, _SR  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _Detector:
    """Only called for turns >= _MIN_SEG_S; short turns never reach it."""
    def __init__(self, code="unknown"):
        self._code = code

    def detect(self, audio):
        return LanguageResult(code=self._code, source="lid")


def _short():
    return [0.0] * int(0.8 * _SR)        # 0.8s < _MIN_SEG_S (1.5s) → chunk LID skipped


def _guard(on):
    config.V2_SHORT_TURN_LANG_GUARD = on


def test_short_indic_call_not_forced_english():
    _guard(True)
    prof = LanguageProfile(primary="ml", detected=["ml", "en"], speaker_languages={"S1": ["en"]})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S1")
    ck(r.code == UNKNOWN and r.source == "short_turn_autodetect",
       f"short turn inheriting 'en' on an ml call → auto-detect, not English: {r}")


def test_short_english_call_keeps_english():
    _guard(True)
    prof = LanguageProfile(primary="en", detected=["en"], speaker_languages={"S1": ["en"]})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S1")
    ck(r.code == "en", f"genuine English-primary call keeps English (no forcing away): {r}")


def test_short_indic_inheritance_unaffected():
    _guard(True)
    prof = LanguageProfile(primary="ml", detected=["ml"], speaker_languages={"S1": ["ml"]})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S1")
    ck(r.code == "ml", f"an Indic inheritance is not touched by the guard: {r}")


def test_guard_off_is_baseline():
    _guard(False)
    prof = LanguageProfile(primary="ml", detected=["ml", "en"], speaker_languages={"S1": ["en"]})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S1")
    ck(r.code == "en" and r.source == "context",
       f"default (guard off) reproduces the inherited-English behaviour: {r}")


def test_no_speaker_profile_primary_english_call_kept():
    _guard(True)
    prof = LanguageProfile(primary="en", detected=["en"], speaker_languages={})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S9")
    ck(r.code == "en", f"English-primary call with no per-speaker lang keeps en: {r}")


def test_no_speaker_profile_indic_call_autodetect_only_if_english_ctx():
    # ctx would be profile.primary='ml' (not en) → guard does nothing; returns ml as before
    _guard(True)
    prof = LanguageProfile(primary="ml", detected=["ml"], speaker_languages={})
    r = segment_language(_Detector(), _short(), profile=prof, speaker="S9")
    ck(r.code == "ml", f"non-English context is untouched: {r}")


if __name__ == "__main__":
    try:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print("ok", name)
        print("P0-C short-turn language-guard tests OK")
    finally:
        config.V2_SHORT_TURN_LANG_GUARD = False      # restore default for any later import
