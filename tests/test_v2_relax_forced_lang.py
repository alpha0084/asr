"""Q3 (mixed-language): when the chunk LID is low-confidence/context, relaxing the forced language lets
IndicTranscribe Core SELF-DECODE (language=None) instead of forcing a possibly-wrong single code — while
STILL routing to Core. Captures the language handed to the engine; confident codes are unchanged. No GPU."""
import contextlib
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


_stub("dotenv", load_dotenv=lambda *a, **k: None)

from backend.pipeline import runner_v2  # noqa: E402
from backend.engines.asr import router, quality_validator, registry  # noqa: E402
from backend.infrastructure import model_manager, gpu_scheduler  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _Res:
    def __init__(self):
        self.native_text = "hello"
        self.language = "ml"
        self.warnings = []


class _Verdict:
    status = "ok"
    retry_reason = None
    warnings = []


class _Eng:
    def __init__(self, sink):
        self.sink = sink

    def transcribe(self, audio, options):
        self.sink["language"] = options.language          # what we actually forced into the engine
        self.sink["task"] = options.task
        return _Res()


def _capture(seg_lang, force_language):
    sink = {}
    router.route = lambda sl, **k: ["indic_core"]          # route to Core for an Indic/context code
    quality_validator.validate = lambda *a, **k: _Verdict()
    registry.is_available = lambda n: True
    model_manager.resident = lambda: set()
    model_manager.get_asr = lambda n: _Eng(sink)
    gpu_scheduler.gpu_slot = lambda *a, **k: contextlib.nullcontext()
    runner_v2._transcribe_chunk([0.0] * 16000, seg_lang, 1.0, force_language=force_language)
    return sink


def test_forced_language_default_passes_code():
    s = _capture("ml", force_language=True)
    ck(s["language"] == "ml", f"default: the LID code IS forced into the engine: {s}")


def test_relaxed_lets_core_self_decode():
    s = _capture("ml", force_language=False)
    ck(s["language"] is None, f"relaxed: engine gets language=None (self-decode), still routed to Core: {s}")
    ck(s["task"] == "transcribe", "still transcribe mode, not translate")


def test_relaxed_still_routes_by_seg_lang():
    # routing is by seg_lang (Core for 'ml'); only the forced language is dropped — engine stays Core
    seen = {}
    router.route = lambda sl, **k: seen.update({"routed_for": sl}) or ["indic_core"]
    quality_validator.validate = lambda *a, **k: _Verdict()
    registry.is_available = lambda n: True
    model_manager.resident = lambda: set()
    model_manager.get_asr = lambda n: _Eng({})
    gpu_scheduler.gpu_slot = lambda *a, **k: contextlib.nullcontext()
    runner_v2._transcribe_chunk([0.0] * 16000, "ml", 1.0, force_language=False)
    ck(seen["routed_for"] == "ml", "routing still uses the context language (→ Core), not dropped")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("Q3 relax-forced-language tests OK")
