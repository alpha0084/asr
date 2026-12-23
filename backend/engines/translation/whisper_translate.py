"""Whisper-large-v3 direct speech->English translation — a SPEECH translator.

Unlike the text translators, this consumes audio (not native text): Whisper large-v3
with task=translate. Turbo cannot do this (transcription-only). Because it translates
from audio, its output does NOT align word-for-word with the native transcript, so the
native ASR result is always kept separately and both are tied to the same chunk interval
(spec §21). Reuses the whisper_large_v3 ASR engine with task=translate; wired for the
Phase-5 translation benchmark.
"""
from __future__ import annotations

from .base import BaseTranslator, TranslationItem, TranslationOut


class WhisperSpeechTranslator(BaseTranslator):
    name = "whisper_translate"
    kind = "speech"

    def load(self) -> None:
        return  # defers to the whisper_large_v3 ASR engine via the registry

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        # Speech translators are driven from the chunk audio, not text items; the Phase-5
        # benchmark harness calls the whisper_large_v3 engine with TranscribeOptions(
        # task="translate") per chunk and maps results by chunk index. This text-items
        # entrypoint is intentionally unsupported.
        raise NotImplementedError(
            "whisper_translate operates on chunk AUDIO (task=translate), not text items; "
            "the benchmark harness invokes it via the ASR engine")
