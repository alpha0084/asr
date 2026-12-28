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

# P0.13 defect 5: the sequential path skips pieces shorter than this (0.1s @ 16 kHz). The batch path
# must do the same — padding+transcribing a sub-100ms clip invents text.
_MIN_PIECE_SAMPLES = int(os.getenv("V2_INDIC_MIN_PIECE_SAMPLES", "1600"))
# GPU-admission size for loading the Indic-Core weights onto the device (defect 11).
_MODEL_LOAD_VRAM_MB = int(os.getenv("V2_INDIC_MODEL_LOAD_VRAM_MB", "4000"))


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
        self._repetition = None
        self._loop_repetition = None
        self._loop_min_words = None
        self._decode_guarded = None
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
        from ...infrastructure.gpu_scheduler import gpu_slot
        model_dir = self._resolve_snapshot()
        sys.path.insert(0, model_dir)
        try:
            import long_form as _lf
            from indic_transcribe import IndicTranscribe   # custom package shipped inside the snapshot
            from long_form import transcribe_long, identify_long, split_on_silence
        except Exception as e:
            raise RuntimeError(f"{self.name}: local snapshot at {model_dir} is missing/invalid "
                               f"({type(e).__name__}: {e}) — reprovision it; not degrading silently.")
        # P0.13 defect 11: the actual GPU model initialisation (weights → device) must go through normal
        # admission too, not just inference. gpu_slot is reentrant, but load() is called at warmup / first
        # use OUTSIDE any transcription slot, so this never nests.
        with gpu_slot(est_vram_mb=_MODEL_LOAD_VRAM_MB, label="indic_core:load"):
            self._asr = IndicTranscribe.from_pretrained(model_dir)
        self._transcribe_long = transcribe_long
        self._identify_long = identify_long
        self._split_on_silence = split_on_silence   # captured at load → no late re-import in the hot path
        # P0.13 defect 7: the EXISTING repetition rule + guarded-decode recovery live in long_form; use
        # them verbatim (not a bespoke heuristic). _decode_guarded is a FUNCTION, not a method on _asr.
        self._repetition = getattr(_lf, "_repetition", None)
        self._loop_repetition = getattr(_lf, "LOOP_REPETITION", None)
        self._loop_min_words = getattr(_lf, "LOOP_MIN_WORDS", None)
        self._decode_guarded = getattr(_lf, "_decode_guarded", None)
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

    def _is_looping(self, txt: str) -> bool:
        """P0.13 defect 7: the EXISTING long_form repetition rule, verbatim — _repetition(words) is given
        the TOKEN LIST (txt.split()), requires at least LOOP_MIN_WORDS, and trips on strictly GREATER than
        LOOP_REPETITION. Falls back to a conservative distinct-token heuristic only if the snapshot didn't
        expose the primitives."""
        if not txt:
            return False
        w = txt.split()
        minw = self._loop_min_words if self._loop_min_words is not None else 20
        if len(w) < minw:
            return False
        rep, thr = self._repetition, self._loop_repetition
        if callable(rep) and thr is not None:
            try:
                return rep(w) > thr
            except Exception:
                pass
        return (1.0 - len(set(w)) / len(w)) > 0.5

    def _recover_piece(self, wav, lang, mode) -> str:
        """Sequential recovery for a looping/failed row. P0.13 defect 7: _decode_guarded is a FUNCTION in
        long_form (not a method on _asr) and takes the UNPADDED audio: long_form._decode_guarded(asr, wav,
        lang, mode, {"max_new_tokens": 512}). Falls back to the sequential transcribe_long. Never drops the
        row. PURE INFERENCE: the CALLER already holds a gpu_slot (defect 11)."""
        if callable(self._decode_guarded):
            try:
                return (self._decode_guarded(self._asr, wav, lang, mode, {"max_new_tokens": 512}) or "").strip()
            except Exception:
                pass
        import numpy as _np
        import soundfile as sf
        p = Path(tempfile.gettempdir()) / f"itc_rec_{os.getpid()}_{id(wav)}.wav"
        try:
            sf.write(str(p), _np.asarray(wav), 16000)
            return (self._transcribe_long(self._asr, str(p), lang=lang, mode=mode) or "").strip()
        finally:
            p.unlink(missing_ok=True)

    def transcribe_batch(self, audios: list, options: TranscribeOptions) -> list:
        """TRUE batched Indic-Core inference (Box-verified API, snapshot e083ab7...): split each turn with
        split_on_silence, skip sub-100ms pieces, centre-pad short pieces to 16000, pool SAME-LANGUAGE
        pieces, sort by length, batch (V2_INDIC_BATCH_SIZE) through asr.fe → asr.model.generate →
        tokenizer.decode, run the long_form repetition guard with sequential recovery, and reassemble each
        turn's pieces IN ORDER. Returns one ASRResult per input turn, index-aligned, with batch stats in
        quality["batch_stats"]. One GPU admission slot per generate batch, sized for the padded dimensions.
        Same-language only (caller enforces); mixed-lang not batched; unknown-language chunks never reach
        here (caller keeps them on the sequential identification path, P0.13 defect 8)."""
        import math

        import numpy as np
        import torch
        from ...infrastructure.gpu_scheduler import gpu_slot   # P0.13 defect 1: backend.infrastructure (3 dots)
        from ... import config                                 # P0.13 defect 1: backend.config (3 dots)
        if not self._loaded:
            self.load()
        split_on_silence = self._split_on_silence             # captured at load (no late import in hot path)
        # P0.13 defect 8: a missing/unknown language would make encode_prompt(None) raise — refuse so the
        # caller keeps the chunk on its existing sequential identification path (never a forced guess).
        lang = options.language
        if lang not in _INDIC_LANGS:
            raise ValueError(f"{self.name}: transcribe_batch requires a known Indic language, got {lang!r}")
        mode = (options.mode or "native") if self._supports_modes else "native"
        dev = self._asr.device
        prompt = self._asr.tokenizer.encode_prompt(lang, itn=False, romanized=False)  # exactly 10 tokens

        def _vram_est(n_rows: int, maxlen_samples: int) -> int:
            # P0.13 defect 4/VRAM: weights are RESIDENT (pinned) so the slot covers only the batch's
            # incremental activation — a small BASE (residency headroom) + per-row cost that scales with
            # the PADDED duration (longest piece in the batch). Box measured +102/199/362/1004 MB for
            # batch 4/8/16/32 on mostly-short pieces; this stays conservative above that. 2000MB reserve +
            # fail-closed are enforced by gpu_slot. Values are initial candidates until Box validates.
            secs = max(1.0, maxlen_samples / 16000.0)
            per_row = config.V2_INDIC_BATCH_VRAM_MB_PER_CHUNK + config.V2_INDIC_BATCH_VRAM_MB_PER_CHUNK_SECOND * secs
            return config.V2_INDIC_BATCH_BASE_VRAM_MB + int(math.ceil(per_row * n_rows))

        # 1) split each turn into pieces. P0.13 defect 3: split_on_silence returns (start,end) SAMPLE
        #    POSITIONS, not audio — slice the waveform. Defect 5: skip pieces shorter than the sequential
        #    minimum (padding+transcribing a sub-100ms clip invents text). Keep BOTH the padded tensor
        #    (for batching) and the UNPADDED audio (for guarded recovery, defect 7).
        pieces = []                                   # (turn_idx, piece_idx, padded_wav, unpadded_wav)
        n_pieces = [0] * len(audios)
        for ti, a in enumerate(audios):
            wav = torch.as_tensor(np.asarray(a), dtype=torch.float32)
            segs = split_on_silence(wav, sr=16000, target=25.0, hard_max=30.0)
            n_pieces[ti] = len(segs)
            for pi, seg in enumerate(segs):
                if isinstance(seg, (tuple, list)) and len(seg) == 2 and np.isscalar(seg[0]):
                    raw = wav[int(seg[0]):int(seg[1])]        # ← actual audio samples for this piece
                else:
                    raw = torch.as_tensor(np.asarray(seg), dtype=torch.float32)   # already an audio array
                if raw.numel() < _MIN_PIECE_SAMPLES:          # defect 5: skip like the sequential path
                    continue
                w = raw
                if w.numel() < 16000:                         # centre-pad short clips EXACTLY as the model does
                    padded = torch.zeros(16000)
                    off = round((16000 - w.numel()) / 2)
                    padded[off:off + w.numel()] = w
                    w = padded
                pieces.append((ti, pi, w, raw))

        # 2) sort by length + batch through the model (one admission slot per batch).
        text_of: dict = {}
        recover: list = []                            # (k, reason) → recover AFTER the batch slot is released
        stats = {"pieces": len(pieces), "batches_executed": 0, "batch_sizes": [], "rows_looped": 0,
                 "rows_retried": 0, "batch_failures": 0, "real_samples": 0, "padded_samples": 0}
        order = sorted(range(len(pieces)), key=lambda k: pieces[k][2].numel())
        bs = max(1, config.V2_INDIC_BATCH_SIZE)
        n_batches = (len(order) + bs - 1) // bs
        _log.info("indic_core batch: %d turns → %d pieces, bs=%d, %d batch(es)",
                  len(audios), len(pieces), bs, n_batches)
        for s in range(0, len(order), bs):
            idxs = order[s:s + bs]
            ws = [pieces[k][2] for k in idxs]
            lens = torch.tensor([int(w.numel()) for w in ws])
            maxlen = int(lens.max())
            X = torch.zeros(len(ws), maxlen)
            for r, w in enumerate(ws):
                X[r, :w.numel()] = w
            stats["batch_sizes"].append(len(ws))
            stats["real_samples"] += sum(pieces[k][3].numel() for k in idxs)
            stats["padded_samples"] += len(ws) * maxlen
            est = _vram_est(len(ws), maxlen)
            try:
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
                stats["batches_executed"] += 1
            except Exception as e:
                # P0.13 defect 6: isolate the failure to THIS batch — recover only its rows sequentially,
                # never discard the batches that already succeeded.
                _log.warning("indic_core batch of %d failed (%s) — recovering those %d rows sequentially",
                             len(ws), e, len(ws))
                stats["batch_failures"] += 1
                stats["rows_retried"] += len(idxs)
                recover.extend((k, "batch_failure") for k in idxs)
                continue
            # decode is done inside the slot (cheap); re-inference for looping rows happens OUTSIDE it.
            for r, k in enumerate(idxs):
                txt = decoded[r]
                if self._is_looping(txt):             # long_form repetition rule → defer to recovery
                    stats["rows_looped"] += 1
                    recover.append((k, "loop"))
                    continue
                text_of[(pieces[k][0], pieces[k][1])] = txt

        # 2b) recover looping / failed-batch rows now that every batch slot is released. Each recovery
        #     acquires its OWN single-piece gpu_slot on the UNPADDED audio (defect 7/11 — never bypasses
        #     admission, never nests Core slots).
        if recover:
            _log.info("indic_core batch: %d row(s) → sequential recovery (own gpu_slot, unpadded audio)",
                      len(recover))
        for k, _reason in recover:
            raw = pieces[k][3]
            with gpu_slot(est_vram_mb=_vram_est(1, int(raw.numel())), label="indic_core:recover"):
                txt = self._recover_piece(raw, lang, mode)
            text_of[(pieces[k][0], pieces[k][1])] = txt

        # 3) reassemble each turn's pieces in original order → one ASRResult per input turn.
        denom = stats["padded_samples"] or 1
        stats["padding_ratio"] = round(1.0 - stats["real_samples"] / denom, 4)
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
                quality={"mode": mode, "lid": "external_or_model", "batched": True, "batch_stats": stats},
                warnings=[]))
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
