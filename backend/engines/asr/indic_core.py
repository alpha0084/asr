"""Indic-Transcribe Core / Flex adapter (bodhan-ai, built on nvidia/canary-1b-v2).

Gated HF repos — load() validates access with HF_TOKEN BEFORE the ~GB snapshot
download (spec §5: validate access before large downloads). Ships a custom package
(not transformers AutoModel): transcribe_long/identify_long live in the snapshot's
long_form.py (verified during the finetune integration). The model has NO timestamps
and expects single-speaker audio, so the V2 pipeline feeds it speaker-aware chunks and
records timestamp_source="audio_chunk" (chunk boundaries), never invented word times.

transformers-5.x runtime compatibility is UNVERIFIED (gated requirements). load() runs
on the box with a licensed token; a failure marks the engine unavailable and the router
falls back to Whisper. Flex adds the mode param (native/mixed/romanized); Core ignores
mode (its flag is a no-op, confirmed earlier).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from .base import ASRResult, ASRSegment, BaseASREngine, EngineCapabilities, TranscribeOptions
from .registry import register

# 25 (Core) / 27 (Flex) languages; the subset the router actually sends here.
_INDIC_LANGS = {"ml", "hi", "ta", "te", "kn", "bn", "mr", "gu", "pa", "or", "as", "ur", "ne", "sa", "en"}


class _IndicTranscribeEngine(BaseASREngine):
    def __init__(self, name: str, repo: str, supports_modes: bool):
        super().__init__()
        self.name = name
        self._repo = repo
        self._supports_modes = supports_modes
        self._asr = None
        self._transcribe_long = None
        self._identify_long = None
        self._revision = None

    def load(self) -> None:
        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError(f"{self.name}: HF_TOKEN not set (gated repo {self._repo})")
        from huggingface_hub import HfApi, snapshot_download
        # Validate gated access first — a clean, cheap 401/403 here beats a half-finished
        # multi-GB download. Pin a revision if configured (spec §5: pin verified revisions).
        self._revision = os.getenv(f"{self.name.upper()}_REVISION", "").strip() or None
        HfApi(token=token).model_info(self._repo, revision=self._revision)
        model_dir = snapshot_download(self._repo, token=token, revision=self._revision)
        sys.path.insert(0, model_dir)
        from indic_transcribe import IndicTranscribe       # custom package in the snapshot
        from long_form import transcribe_long, identify_long
        self._asr = IndicTranscribe.from_pretrained(model_dir)
        self._transcribe_long = transcribe_long
        self._identify_long = identify_long
        self._loaded = True

    def transcribe(self, audio, options: TranscribeOptions) -> ASRResult:
        import soundfile as sf
        warnings: list[str] = []
        lang = options.language if options.language in _INDIC_LANGS else None
        mode = (options.mode or "native") if self._supports_modes else "native"
        if options.mode and not self._supports_modes:
            warnings.append(f"{self.name}: mode ignored (Core supports only native script)")

        # Core wants a file / array; write the chunk to a temp 16k wav for a stable path.
        tmp = Path(tempfile.gettempdir()) / f"itc_{os.getpid()}_{id(audio)}.wav"
        sf.write(str(tmp), audio, 16000)
        try:
            if lang is None:
                # let the model's own LID decide (we still prefer the external LID upstream).
                # identify_long expects AUDIO DATA (a tensor), not a path — passing a path
                # silently yields no language. transcribe_long below DOES take the path.
                detected = None
                try:
                    import torch
                    detected = self._identify_long(self._asr, torch.from_numpy(audio).float())
                except Exception as e:
                    warnings.append(f"{self.name}: identify_long failed ({type(e).__name__})")
                lang = detected
            (text, secs) = self._timed(
                lambda: (self._transcribe_long(self._asr, str(tmp), lang=lang, mode=mode) or "").strip())
        finally:
            tmp.unlink(missing_ok=True)

        dur = len(audio) / 16000.0
        return ASRResult(
            native_text=text,
            language=lang,
            language_scores=None,                    # Core returns no scores
            segments=[ASRSegment(start=0.0, end=round(dur, 2), text=text, words=None)] if text else [],
            timestamp_source="audio_chunk",          # no internal timestamps — chunk bounds only
            model_name=self._repo,
            model_revision=self._revision,
            inference_seconds=secs,
            quality={"mode": mode, "lid": "external_or_model"},
            warnings=warnings,
        )

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            name=self.name,
            languages=_INDIC_LANGS,
            supports_translation=False,              # ASR only; translation is a separate stage
            supports_timestamps=False,
            timestamp_granularity=None,
            does_lid=True,
            max_audio_seconds=None,                  # long_form chunks internally (~30s)
            single_speaker_only=True,                # must get speaker-aware chunks
            gated=True,
            transformers_constraint=">=5?unverified",
        )

    def unload(self) -> None:
        self._asr = self._transcribe_long = self._identify_long = None
        self._loaded = False


register("indic_core", lambda: _IndicTranscribeEngine("indic_core", "bodhan-ai/indic-transcribe-core", supports_modes=False))
register("indic_flex", lambda: _IndicTranscribeEngine("indic_flex", "bodhan-ai/indic-transcribe-flex", supports_modes=True))
