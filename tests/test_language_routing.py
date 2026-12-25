"""Regression tests for the GPU-validation language-routing defects (offline, no models).

Covers: (1) _spread_windows distributing across a long single segment (diarization-failure case),
(2) confident chunk predictions preserved (not forced to English) when the recording language is
unknown, (3) 'unknown' never passed to an engine as a language, and the call_1/54/40/9 routing
scenarios the Box reproduced.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engines.language.base import (UNKNOWN, BaseLanguageDetector,  # noqa: E402
                                           LanguageProfile, LanguageResult)
from backend.engines.language import language_profile as lp  # noqa: E402
from backend.engines.asr.router import route  # noqa: E402
from backend.pipeline.runner_v2 import _engine_language  # noqa: E402

_SR = 16000


class FakeDetector(BaseLanguageDetector):
    """Returns a fixed code (or one drawn from a per-call list) regardless of audio."""
    def __init__(self, code="ml"):
        self.code = code

    def load(self):
        pass

    def detect(self, audio):
        c = self.code(audio) if callable(self.code) else self.code
        return LanguageResult(code=c, source="lid")


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _audio(seconds):
    return [0] * int(seconds * _SR)


def test_spread_windows_long_single_segment():
    # Defect 1: diarization fails → one long (0,300) segment must be sampled ACROSS the timeline.
    wins = lp._spread_windows([(0.0, 300.0)], 8)
    ck(1 < len(wins) <= 8, f"expected several spread windows, got {wins}")
    ck(wins[0][0] < 10, f"first window near the start: {wins[0]}")
    ck(wins[-1][0] > 200, f"last window late in the recording (not all at the start): {wins[-1]}")
    ck(all((e - s) >= 0.5 for s, e in wins), f"no sliver windows: {wins}")
    # no usable interval → single longest, bounded
    ck(lp._spread_windows([(0.0, 0.2)], 8) == [], "too-short intervals yield nothing")
    one = lp._spread_windows([(0.0, 0.8)], 8)
    ck(len(one) == 1 and one[0][0] == 0.0, f"single short-but-usable longest: {one}")


def test_unknown_recording_preserves_confident_chunk():
    # Defect 2: recording LID gives nothing → profile unknown, detected EMPTY (not English-only)...
    det = FakeDetector("unknown")
    prof = lp.build_recording_profile(det, _audio(60), [(0.0, 60.0)])
    ck(prof.primary == UNKNOWN, f"primary unknown: {prof}")
    ck(prof.detected == [], f"must NOT inject English-only detected: {prof.detected}")
    # ...and a confident Malayalam chunk is then TRUSTED, not forced to English (call_54 case).
    ml_det = FakeDetector("ml")
    r = lp.segment_language(ml_det, _audio(3), profile=prof, speaker=None)
    ck(r.code == "ml" and r.source == "lid", f"confident ml preserved on unknown call: {r}")


def test_known_call_routing_scenarios():
    # call_1 (known Malayalam call): confident ml → ml; code-mixed en → en; spurious ta → context ml.
    prof = LanguageProfile(primary="ml", detected=["ml", "en"], is_multilingual=False)
    ck(lp.segment_language(FakeDetector("ml"), _audio(3), profile=prof).code == "ml", "call_1 ml→ml")
    ck(lp.segment_language(FakeDetector("en"), _audio(3), profile=prof).code == "en", "call_1 en→en (code-mix)")
    spur = lp.segment_language(FakeDetector("ta"), _audio(3), profile=prof)
    ck(spur.code == "ml" and spur.source == "context", f"spurious ta rejected→context ml: {spur}")
    # call_40 / call_9 (known calls stay correct): confident in-profile language is preserved.
    hi = LanguageProfile(primary="hi", detected=["hi", "en"])
    ck(lp.segment_language(FakeDetector("hi"), _audio(3), profile=hi).code == "hi", "call_40 hi preserved")
    ml = LanguageProfile(primary="ml", detected=["ml", "en"])
    ck(lp.segment_language(FakeDetector("ml"), _audio(3), profile=ml).code == "ml", "call_9 ml preserved")


def test_routing_table_and_engine_language():
    # Defect 3: 'unknown'/None never handed to an engine as a language; confident codes pass through.
    ck(_engine_language("unknown") is None, "unknown→None")
    ck(_engine_language("  UNKNOWN ") is None, "UNKNOWN (ws/case)→None")
    ck(_engine_language(None) is None, "None→None")
    ck(_engine_language("ml") == "ml", "ml passes through")
    ck(_engine_language("en") == "en", "en passes through")
    # confident Indic still routes to Indic Core first; unknown → whisper fallback.
    ck(route("ml")[0] == "indic_core" and route("hi")[0] == "indic_core", "Indic→Indic Core")
    ck(route("ta")[0] == "indic_core", "ta→Indic Core")
    ck(route("unknown") == ["whisper_large_v3"], "unknown→whisper_large_v3")
    ck(route(None) == ["whisper_large_v3"], "None→whisper_large_v3")
    ck(route("en")[0] == "whisper_turbo", "en→turbo")


def test_unsupported_lid_not_authoritative():
    # VoxLingua107 can confidently emit mk/fo on our Indic/en/ar calls — those must NOT become the
    # authoritative language. profile primary stays UNKNOWN; a confident mk chunk is not returned.
    mk = lp.build_recording_profile(FakeDetector("mk"), _audio(60), [(0.0, 60.0)])
    ck(mk.primary == UNKNOWN and "mk" not in mk.detected, f"unsupported mk not authoritative: {mk}")
    r = lp.segment_language(FakeDetector("mk"), _audio(3), profile=mk, speaker=None)
    ck(r.code != "mk", f"confident unsupported mk rejected (→ {r.code}, auto-detect/context)")
    r2 = lp.segment_language(FakeDetector("fo"), _audio(3), profile=None, speaker=None)
    ck(r2.code == UNKNOWN, f"confident unsupported fo on no-profile → unknown (auto-detect): {r2}")
    # a SUPPORTED language is still trusted
    sup = lp.build_recording_profile(FakeDetector("ml"), _audio(60), [(0.0, 60.0)])
    ck(sup.primary == "ml", f"supported ml still authoritative: {sup}")


def test_validator_flags_implausible_script():
    from backend.engines.asr.quality_validator import validate
    cyr = "Здравейте това е целосно кирилица текст без латиница овде повеќе зборови"
    # independent of the routed language — flagged even when expected_lang is unsupported/None
    for exp in (None, "mk", "ml"):
        v = validate(cyr, expected_lang=exp, detected_lang="mk", duration_s=10, had_speech=True)
        ck(v.status == "retry_recommended" and any("implausible_script" in w for w in v.warnings),
           f"Cyrillic transcript flagged (expected={exp}): {v.warnings}")
    # a legitimate Malayalam transcript is NOT flagged as implausible
    v2 = validate("നമസ്കാരം ഇത് മലയാളം ആണ്", expected_lang="ml", detected_lang="ml",
                  duration_s=5, had_speech=True)
    ck(not any("implausible_script" in w for w in v2.warnings), f"Malayalam not implausible: {v2.warnings}")


if __name__ == "__main__":
    test_spread_windows_long_single_segment()
    test_unknown_recording_preserves_confident_chunk()
    test_known_call_routing_scenarios()
    test_routing_table_and_engine_language()
    test_unsupported_lid_not_authoritative()
    test_validator_flags_implausible_script()
    print("language routing regression tests OK")
