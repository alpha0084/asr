"""V2_RING_SAFE_VAD: ringing at the start must not make the no-speech gate reject a real conversation. CPU, synthetic."""
import contextlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("V2_TONE_BAND_LOW_HZ", "380")
os.environ.setdefault("V2_TONE_BAND_HIGH_HZ", "480")


def _stub(name, **attrs):
    try:
        __import__(name)
    except Exception:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("soundfile")
_stub("faster_whisper")
_stub("faster_whisper.vad", VadOptions=object, get_speech_timestamps=lambda *a, **k: [])

import numpy as np  # noqa: E402

from backend import config  # noqa: E402
from backend.pipeline import runner_v2, toneguard, vad  # noqa: E402

SR = 16000
RNG = np.random.RandomState(0)


def ring(s):
    t = np.arange(int(s * SR)) / SR
    return (0.4 * np.sin(2 * np.pi * 425 * t)).astype("float32")


def quiet(s):
    return np.zeros(int(s * SR), "float32")


def talk(s):
    return (0.2 * RNG.randn(int(s * SR))).astype("float32")


def deaf_after_ring(w, sr):
    """A detector with the real fault: it hears broadband sound, but nothing once a ring has been heard."""
    w = np.asarray(w)
    n = sr // 10
    out = []
    for i in range(len(w) // n):
        x = w[i * n:(i + 1) * n]
        if (x ** 2).mean() < 1e-4:
            continue
        p = np.abs(np.fft.rfft(x)) ** 2
        if p.max() / p.sum() > 0.4:
            break                                             # a tone: deaf from here on
        out.append((i * 0.1, (i + 1) * 0.1))
    return vad._merge([(round(a, 3), round(b, 3)) for a, b in out])


def heard(*parts, det=deaf_after_ring):
    with mock.patch.object(vad, "speech_intervals", det):
        return vad.ring_safe_speech(np.concatenate(parts), SR)


def test_speech_after_ringing_is_found_at_its_original_time():
    iv, info = heard(ring(1), quiet(2), ring(1), quiet(1), talk(4))
    assert info["plain_seconds"] == 0 and 3.7 <= info["speech_seconds"] <= 4.1, info
    assert abs(iv[0][0] - 5.0) < 0.15 and abs(iv[-1][1] - 9.0) < 0.15, iv


def test_ringing_only_and_silence_stay_empty():
    for parts in ((ring(1), quiet(2), ring(1), quiet(2), ring(1)), (quiet(20),)):
        iv, info = heard(*parts)
        assert info["speech_seconds"] == 0 and iv == [], (iv, info)


def test_plain_result_is_never_reduced():
    plain = [(0.5, 2.0), (6.0, 7.5)]
    iv, _ = heard(ring(1), quiet(2), talk(5), det=lambda w, sr: plain if len(w) > 7.9 * sr else [])
    assert all(any(a <= s and e <= b for a, b in iv) for s, e in plain), iv


def test_a_ring_mistaken_for_speech_does_not_open_the_gate():
    _, info = heard(ring(3), quiet(2), det=lambda w, sr: [(0.0, 3.0)] if len(w) > 4.9 * sr else [])
    assert info["plain_seconds"] == 3.0 and info["speech_seconds"] < 0.3, info


def test_speech_mixed_with_ringing_is_not_a_ring():
    mixed = ring(2) * 0.5 + talk(2)
    assert toneguard.confirmed_rings(np.concatenate([mixed, quiet(1)]), SR) == []


def test_detector_failure_is_not_silence():
    iv, info = heard(ring(1), talk(2), det=lambda w, sr: None)
    assert iv is None and info["speech_seconds"] is None


def test_verdict():
    assert vad.no_speech_verdict(0.0) == "confirmed" and vad.no_speech_verdict(1.4) == "uncertain"


@contextlib.contextmanager
def _gate(plain, second, on):
    class Passed(Exception):
        pass

    wav = quiet(5)
    with mock.patch("backend.pipeline.ingest.resolve_input", return_value=Path("/tmp/x.wav")), \
            mock.patch("backend.pipeline.preprocess.probe", return_value={"duration": 5.0}), \
            mock.patch("backend.pipeline.preprocess.to_wav", return_value=Path("/tmp/x16.wav")), \
            mock.patch("backend.pipeline.preprocess.load_waveform", return_value=(wav, SR)), \
            mock.patch.object(vad, "speech_stats", return_value=(plain, 1)), \
            mock.patch.object(vad, "ring_safe_speech", return_value=([], {"speech_seconds": second})) as look, \
            mock.patch("backend.engines.speaker.diarization.diarize", side_effect=AssertionError("unused")), \
            mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", side_effect=Passed), \
            mock.patch.object(config, "V2_RING_SAFE_VAD", on):
        try:
            yield (lambda: runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t")), Passed, look
        except Passed:
            raise AssertionError("gate passed unexpectedly")


def _run(plain, second, on):
    with _gate(plain, second, on) as (go, passed, look):
        try:
            return go(), look.called
        except Exception:                                     # reached the speaker stage = the gate let it through
            return None, look.called


def test_gate():
    r, looked = _run(0.0, 9.0, False)
    assert r["no_speech"] and not looked and "speech_check" not in r                # off: exactly as before
    assert _run(0.0, 9.0, True)[0] is None                                          # second look finds speech
    assert _run(0.0, None, True)[0] is None                                         # detector failed: never drop
    r, _ = _run(0.0, 0.0, True)
    assert r["no_speech"] and r["speech_check"]["verdict"] == "confirmed"
    r, _ = _run(1.2, 1.3, True)
    assert r["no_speech"] and r["speech_check"]["verdict"] == "uncertain" and r["speech_seconds"] == 1.3
    from backend import public
    same = set(public.public_result(dict(r))) if hasattr(public, "public_result") else set()
    assert "speech_check" not in same


if __name__ == "__main__":
    assert config.V2_RING_SAFE_VAD is False
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok", n)
    print("ring-safe speech detection tests OK")
