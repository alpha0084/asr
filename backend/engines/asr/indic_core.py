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
    def __init__(self, name: str, repo: str, supports_modes: bool, default_revision: str | None = None):
        super().__init__()
        self.name = name
        self._repo = repo
        self._supports_modes = supports_modes
        self._default_revision = default_revision
        self._asr = None
        self._transcribe_long = None
        self._identify_long = None
        self._revision = None

    def _resolve_snapshot(self) -> str:
        """Return the local model-snapshot dir. RUNTIME loads from the cache WITHOUT network (so a
        cached model starts fine offline — the reported bug was a network call failing despite a valid
        cache). Only PROVISIONING (cache miss, network allowed) downloads. A missing local snapshot
        while offline, or no token to download, is an EXPLICIT error — never a silent degrade of the
        primary Malayalam path."""
        from huggingface_hub import snapshot_download
        self._revision = os.getenv(f"{self.name.upper()}_REVISION", "").strip() or self._default_revision
        ignore = None if os.getenv(f"{self.name.upper()}_DOWNLOAD_NEMO", "").strip() in {"1", "true"} else ["*.nemo"]
        # 1) runtime: try the local cache only (no network, no token needed)
        try:
            return snapshot_download(self._repo, revision=self._revision,
                                     ignore_patterns=ignore, local_files_only=True)
        except Exception:
            pass
        # 2) provisioning: not cached → download, unless offline is forced
        offline = (os.getenv("HF_HUB_OFFLINE", "").strip() in {"1", "true"}
                   or os.getenv(f"{self.name.upper()}_OFFLINE", "").strip() in {"1", "true"})
        if offline:
            raise RuntimeError(
                f"{self.name}: no local snapshot for {self._repo}@{self._revision} and offline mode is "
                "set — provision the model (HF_TOKEN + network) before running offline.")
        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError(f"{self.name}: model not cached and HF_TOKEN not set — cannot provision "
                               f"gated repo {self._repo}.")
        from huggingface_hub import HfApi
        HfApi(token=token).model_info(self._repo, revision=self._revision)   # access check before a multi-GB pull
        return snapshot_download(self._repo, token=token, revision=self._revision, ignore_patterns=ignore)

    def load(self) -> None:
        model_dir = self._resolve_snapshot()
        sys.path.insert(0, model_dir)
        try:
            from indic_transcribe import IndicTranscribe   # custom package shipped inside the snapshot
            from long_form import transcribe_long, identify_long
        except Exception as e:
            raise RuntimeError(f"{self.name}: local snapshot at {model_dir} is missing/invalid "
                               f"({type(e).__name__}: {e}) — reprovision it; not degrading silently.")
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


_CORE_REPO = "bodhan-ai/indic-transcribe-core"
_CORE_REV = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"


def assert_primary_ready(full: bool = False) -> bool:
    """Validate that the PRIMARY Indic engine (Core) is usable, BEFORE V2 claims production jobs.
    Resolves the local snapshot + imports the custom package (cheap, offline → catches missing/invalid/
    corrupted models); with full=True also loads the weights (catches initialization failures). Raises
    on any problem so the caller can REFUSE V2 activation rather than silently degrade Malayalam to
    Whisper. Does not download (runtime path uses the cache)."""
    import sys as _sys
    eng = _IndicTranscribeEngine("indic_core", _CORE_REPO, supports_modes=False,
                                 default_revision=_CORE_REV)
    model_dir = eng._resolve_snapshot()                       # missing/invalid/offline → RuntimeError
    _sys.path.insert(0, model_dir)
    try:
        from indic_transcribe import IndicTranscribe          # noqa: F401
        from long_form import transcribe_long, identify_long  # noqa: F401
    except Exception as e:
        raise RuntimeError(f"indic_core: snapshot at {model_dir} is missing/invalid the custom package "
                           f"({type(e).__name__}: {e}) — reprovision.")
    if full:
        eng.load()                                            # full weights → catches init failures
    return True


# Pinned to the revisions validated on the box (2026-12-23); override via {NAME}_REVISION.
register("indic_core", lambda: _IndicTranscribeEngine(
    "indic_core", _CORE_REPO, supports_modes=False, default_revision=_CORE_REV))
register("indic_flex", lambda: _IndicTranscribeEngine(
    "indic_flex", "bodhan-ai/indic-transcribe-flex", supports_modes=True,
    default_revision="ecba9bac9013c0340fe814b336897ee51ed80be9"))
