"""faster-whisper (CTranslate2) ASR adapter — Whisper Turbo and Large V3.

Reuses the exact inference settings the V1 pipeline uses (backend/pipeline/
transcribe.py): CUDA fp16 / CPU int8, beam_size 5, word timestamps, Silero vad_filter.
transformers is NOT a runtime dependency of faster-whisper, so this adapter coexists
with any transformers version (MODEL_COMPATIBILITY §0).

Two engines are registered:
  whisper_turbo    -> large-v3-turbo, transcribe ONLY (turbo cannot translate — it was
                      fine-tuned without translation data; it returns the source
                      language for task=translate, confirmed upstream).
  whisper_large_v3 -> large-v3, transcribe AND translate (direct X->English).
"""
from __future__ import annotations

import os

from ...config import WHISPER_NUM_WORKERS
from .. import _env
from .base import ASRResult, ASRSegment, BaseASREngine, EngineCapabilities, TranscribeOptions
from .registry import register

# Whisper is broadly multilingual (99 langs); empty `languages` set = "any", the router
# decides when to pick it. We only special-case translate capability per model.
_WHISPER_CAN_TRANSLATE_NOTE = (
    "turbo was trained transcription-only; task=translate returns source language, so "
    "this engine refuses translate and warns instead of silently mis-emitting")

# The 99 language codes Whisper/faster-whisper accept. A code OUTSIDE this set (e.g. ceb, war, sco,
# eo, gv) makes faster-whisper raise — we pass None instead (automatic detection). This is
# ENGINE-SPECIFIC: it never removes a language globally (Indic Core keeps its own routing).
_WHISPER_LANGS = {
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
    "ba", "jw", "su", "yue",
}
# Recognized deprecated/ISO aliases → the code Whisper actually uses (iw was in the Box's failing set).
_WHISPER_ALIASES = {"iw": "he", "in": "id", "ji": "yi", "mo": "ro", "jv": "jw", "zh-cn": "zh",
                    "zh-tw": "zh", "nb": "no"}


def _whisper_language(code):
    """Engine-specific language validation: normalize recognized aliases; pass a supported code
    through; return None (automatic detection) for unknown/unsupported codes so Whisper never
    raises on an out-of-vocabulary language."""
    if not code:
        return None
    c = str(code).strip().lower()
    if c == "unknown":
        return None
    c = _WHISPER_ALIASES.get(c, c)
    return c if c in _WHISPER_LANGS else None


class FasterWhisperEngine(BaseASREngine):
    def __init__(self, name: str, model_id: str, can_translate: bool):
        super().__init__()
        self.name = name
        self._model_id = model_id
        self._can_translate = can_translate
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        from faster_whisper import WhisperModel
        # Honor the configured backend: cuda on the box, cpu otherwise. We do NOT
        # silently fall back cuda->cpu here (V1 does); the registry treats a cuda
        # load failure as engine-unavailable so routing/GPU scheduling stays explicit.
        backend = _env.asr_backend()
        self._device = "cuda" if backend == "cuda" else "cpu"
        compute_type = (os.getenv("WHISPER_COMPUTE_TYPE", "").strip()
                        or ("float16" if self._device == "cuda" else "int8"))
        kwargs = {"device": self._device, "compute_type": compute_type,
                  "num_workers": WHISPER_NUM_WORKERS}
        if self._device == "cpu":
            kwargs["cpu_threads"] = int(os.getenv("WHISPER_THREADS", "8"))
        self._model = WhisperModel(self._model_id, **kwargs)
        self._loaded = True

    def transcribe(self, audio, options: TranscribeOptions) -> ASRResult:
        warnings: list[str] = []
        task = options.task
        if task == "translate" and not self._can_translate:
            warnings.append(f"{self.name}: translate requested but unsupported; "
                            "ran transcribe instead")
            task = "transcribe"

        lang = _whisper_language(options.language)
        if options.language and lang is None:
            warnings.append(f"{self.name}: language {options.language!r} unsupported by Whisper — "
                            "using automatic detection")

        def _run():
            return self._model.transcribe(
                audio, language=lang, task=task,
                word_timestamps=options.word_timestamps, vad_filter=True,
                beam_size=options.beam_size)

        (segments, info), secs = self._timed(_run)
        segs: list[ASRSegment] = []
        parts: list[str] = []
        for s in segments:   # generator -> materialize
            words = [{"start": w.start, "end": w.end, "word": w.word}
                     for w in (s.words or [])] if options.word_timestamps else None
            segs.append(ASRSegment(start=s.start, end=s.end, text=s.text.strip(), words=words))
            parts.append(s.text.strip())
        return ASRResult(
            native_text=" ".join(parts).strip(),
            language=info.language,
            language_scores={info.language: round(info.language_probability, 3)}
            if info.language else None,
            segments=segs,
            timestamp_source="word" if options.word_timestamps else "segment",
            model_name=self._model_id,
            inference_seconds=secs,
            quality={"language_probability": round(getattr(info, "language_probability", 0.0), 3),
                     "task": task, "device": self._device},
            warnings=warnings,
        )

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            name=self.name,
            languages=set(),                 # multilingual; router gates usage
            supports_translation=self._can_translate,
            supports_timestamps=True,
            timestamp_granularity="word",
            does_lid=True,
            max_audio_seconds=None,          # chunks internally
            single_speaker_only=False,
            gated=False,
            transformers_constraint="none",
        )

    def unload(self) -> None:
        self._model = None
        self._loaded = False


register("whisper_turbo", lambda: FasterWhisperEngine("whisper_turbo", "large-v3-turbo", can_translate=False))
register("whisper_large_v3", lambda: FasterWhisperEngine("whisper_large_v3", "large-v3", can_translate=True))
