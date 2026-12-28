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

import logging
import os
import sys
import tempfile
from pathlib import Path

from .base import ASRResult, ASRSegment, BaseASREngine, EngineCapabilities, TranscribeOptions
from .registry import register

_log = logging.getLogger("asr.indic_core")

# 25 (Core) / 27 (Flex) languages; the subset the router actually sends here.
_INDIC_LANGS = {"ml", "hi", "ta", "te", "kn", "bn", "mr", "gu", "pa", "or", "as", "ur", "ne", "sa", "en"}


def _looks_looping(text: str) -> bool:
    """Existing per-piece repetition guard: a decoder loop. Trips only for >= 20 words AND a repetition
    score above 0.5 (here: more than half the tokens are repeats → distinct/total < 0.5). A looping row
    is sent through sequential recovery, never kept."""
    w = text.split()
    if len(w) < 20:
        return False
    return (1.0 - len(set(w)) / len(w)) > 0.5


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
        self._split_on_silence = None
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
            from long_form import transcribe_long, identify_long, split_on_silence
        except Exception as e:
            raise RuntimeError(f"{self.name}: local snapshot at {model_dir} is missing/invalid "
                               f"({type(e).__name__}: {e}) — reprovision it; not degrading silently.")
        self._asr = IndicTranscribe.from_pretrained(model_dir)
        self._transcribe_long = transcribe_long
        self._identify_long = identify_long
        self._split_on_silence = split_on_silence   # captured at load → no late re-import in the hot path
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

    def _recover_piece(self, wav, lang, mode) -> str:
        """Sequential recovery for a single piece whose batched output looped (or a failed row). Uses
        the model's own guarded decode if present, else the sequential transcribe_long — never drops
        the row (req 9/10). PURE INFERENCE: the CALLER must already hold a gpu_slot (P0.13 defect 5 —
        recovery never bypasses GPU admission, and runs under its OWN slot after the batch slot is
        released, so two Core slots are never held at once)."""
        import soundfile as sf
        guarded = getattr(self._asr, "_decode_guarded", None)
        if callable(guarded):
            try:
                return (guarded(wav, lang=lang, mode=mode) or "").strip()
            except Exception:
                pass
        p = Path(tempfile.gettempdir()) / f"itc_rec_{os.getpid()}_{id(wav)}.wav"
        try:
            import numpy as _np
            sf.write(str(p), _np.asarray(wav), 16000)
            return (self._transcribe_long(self._asr, str(p), lang=lang, mode=mode) or "").strip()
        finally:
            p.unlink(missing_ok=True)

    def transcribe_batch(self, audios: list, options: TranscribeOptions) -> list:
        """TRUE batched Indic-Core inference (Box-verified API, snapshot e083ab7...): split each turn
        with split_on_silence, centre-pad short pieces to 16000, pool SAME-LANGUAGE pieces, sort by
        length, batch (V2_INDIC_BATCH_SIZE) through asr.fe → asr.model.generate → tokenizer.decode, run
        the repetition guard with sequential recovery, and reassemble each turn's pieces IN ORDER.
        Returns one ASRResult per input turn, index-aligned. One GPU admission slot per generate batch,
        sized for the padded length × batch. Same-language only (caller enforces); mixed-lang not batched."""
        import numpy as np
        import torch
        from ...infrastructure.gpu_scheduler import gpu_slot   # P0.13 defect 1: backend.infrastructure (3 dots)
        from ... import config                                 # P0.13 defect 1: backend.config (3 dots)
        if not self._loaded:
            self.load()
        split_on_silence = self._split_on_silence             # captured at load (no late import in hot path)
        lang = options.language if options.language in _INDIC_LANGS else None
        mode = (options.mode or "native") if self._supports_modes else "native"
        dev = self._asr.device
        prompt = self._asr.tokenizer.encode_prompt(lang, itn=False, romanized=False)  # exactly 10 tokens

        def _vram_est(n_rows: int) -> int:
            # P0.13 defect 4: the Core weights are already RESIDENT (pinned) so the slot only covers the
            # batch's incremental activation/workspace — a small BASE + measured PER_CHUNK × rows — not
            # the whole 4GB model. (The gpu_slot still enforces the 2000MB reserve + fail-closed.)
            return config.V2_INDIC_BATCH_BASE_VRAM_MB + int(config.V2_INDIC_BATCH_VRAM_MB_PER_CHUNK * n_rows)

        # 1) split each turn into pieces; keep (turn_idx, piece_idx) so we can reassemble in order.
        #    P0.13 defect 3: split_on_silence returns (start,end) SAMPLE POSITIONS, not audio — slice
        #    the waveform to get the actual samples before padding/feature extraction.
        pieces = []                                   # (turn_idx, piece_idx, wav_tensor)
        n_pieces = [0] * len(audios)
        for ti, a in enumerate(audios):
            wav = torch.as_tensor(np.asarray(a), dtype=torch.float32)
            segs = split_on_silence(wav, sr=16000, target=25.0, hard_max=30.0)
            n_pieces[ti] = len(segs)
            for pi, seg in enumerate(segs):
                if isinstance(seg, (tuple, list)) and len(seg) == 2 and np.isscalar(seg[0]):
                    st, en = int(seg[0]), int(seg[1])
                    w = wav[st:en]                    # ← actual audio samples for this piece
                else:
                    w = torch.as_tensor(np.asarray(seg), dtype=torch.float32)   # already an audio array
                if w.numel() < 16000:                 # centre-pad short clips EXACTLY as the model does
                    padded = torch.zeros(16000)
                    off = round((16000 - w.numel()) / 2)
                    padded[off:off + w.numel()] = w
                    w = padded
                pieces.append((ti, pi, w))

        # 2) sort by length + batch through the model (one admission slot per batch).
        text_of: dict = {}
        recover: list = []                            # pieces whose batched row looped → recover AFTER slot release
        order = sorted(range(len(pieces)), key=lambda k: pieces[k][2].numel())
        bs = max(1, config.V2_INDIC_BATCH_SIZE)
        n_batches = (len(order) + bs - 1) // bs
        _log.info("indic_core batch: %d turns → %d pieces, bs=%d, %d batch(es)",
                  len(audios), len(pieces), bs, n_batches)
        for s in range(0, len(order), bs):
            idxs = order[s:s + bs]
            ws = [pieces[k][2] for k in idxs]
            lens = torch.tensor([int(w.numel()) for w in ws])
            X = torch.zeros(len(ws), int(lens.max()))
            for r, w in enumerate(ws):
                X[r, :w.numel()] = w
            est = _vram_est(len(ws))                  # resident-aware, padded length × batch
            with gpu_slot(est_vram_mb=est, label=f"indic_core:gen{len(ws)}"):   # fail-closed, 2000MB reserve
                with torch.inference_mode():
                    feats, fl = self._asr.fe(X.to(dev), lens.to(dev))
                    mask = (torch.arange(feats.size(2), device=dev)[None] < fl[:, None]).long()
                    out = self._asr.model.generate(
                        input_features=feats, attention_mask=mask,
                        decoder_input_ids=torch.tensor([prompt] * len(ws), device=dev),
                        max_new_tokens=512)
                decoded = [
                    (self._asr.tokenizer.decode(
                        self._asr.tokenizer.strip_prompt_and_trim(out[r].tolist(), prompt)) or "").strip()
                    for r in range(len(idxs))]
            # decode is done inside the slot (cheap); re-inference for looping rows happens OUTSIDE it.
            for r, k in enumerate(idxs):
                txt = decoded[r]
                if _looks_looping(txt):               # repetition guard → defer to post-batch recovery
                    recover.append(k)
                    continue
                text_of[(pieces[k][0], pieces[k][1])] = txt

        # 2b) P0.13 defect 5: recover looping rows now that every batch slot is released. Each recovery
        #     acquires its OWN single-piece gpu_slot (never bypasses admission, never nests Core slots).
        if recover:
            _log.info("indic_core batch: %d looping row(s) → sequential recovery (own gpu_slot each)", len(recover))
        for k in recover:
            with gpu_slot(est_vram_mb=_vram_est(1), label="indic_core:recover"):
                txt = self._recover_piece(pieces[k][2], lang, mode)
            text_of[(pieces[k][0], pieces[k][1])] = txt

        # 3) reassemble each turn's pieces in original order → one ASRResult per input turn.
        outs = []
        for ti, a in enumerate(audios):
            parts = [text_of.get((ti, pi), "") for pi in range(n_pieces[ti])]
            text = " ".join(p for p in parts if p).strip()
            dur = len(a) / 16000.0
            outs.append(ASRResult(
                native_text=text, language=lang, language_scores=None,
                segments=[ASRSegment(start=0.0, end=round(dur, 2), text=text, words=None)] if text else [],
                timestamp_source="audio_chunk", model_name=self._repo, model_revision=self._revision,
                inference_seconds=0.0,
                quality={"mode": mode, "lid": "external_or_model", "batched": True}, warnings=[]))
        return outs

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
