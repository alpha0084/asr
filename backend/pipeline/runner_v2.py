"""V2 pipeline orchestrator (spec §6) — dormant behind the version flag.

Flow: ingest -> preprocess (denoise per ASR_V2_AUDIO_CLEANUP, default OFF) -> VAD no-speech
gate -> acoustic diarization -> recording/speaker language profile -> speaker-aware chunking
-> per-chunk segment-LID -> language-aware ASR router (walk candidates with the quality
validator + one retry) -> native assembly -> translation router (held-constant Qwen for now)
-> call-level role resolution -> talk-stats. Produces a V1-COMPATIBLE result dict (so the
existing public API / webhook / admin need no change) plus additive V2 fields.

Not wired into jobs.py — invoked only when a caller explicitly selects V2 (shadow/bench).
Reuses V1 ingest/preprocess/vad/assemble (don't rewrite working components). Heavy deps are
imported lazily so importing this module never requires GPU libraries.
"""
from __future__ import annotations

import logging
import os
import time

from ..config import (ASR_V2_AUDIO_CLEANUP, ASR_V2_AUDIO_CLEANUP_FILTERS, DATA_DIR,
                      MIN_SPEECH_SECONDS, VAD_GATE_ENABLED)
from . import assemble, ingest, preprocess, vad
from .speaker_chunker import chunk_speakers
# Import the ASR engine adapters for their REGISTRATION side effect: their module-level
# register() calls populate the registry. Without this, runner_v2 (unlike asr_bench, which
# imports them explicitly) left the registry EMPTY, so is_available()/get_asr() skipped every
# engine and every chunk came back empty. Light imports — heavy deps load lazily in load().
from .. import config
from ..engines import _env
from ..engines.asr import indic_core, whisper_engine  # noqa: F401 (registration side effect)

log = logging.getLogger(__name__)
_SR = 16000
STAGES = ["Ingesting", "Preprocessing", "Checking speech", "Diarizing",
          "Profiling language", "Chunking", "Transcribing", "Translating", "Assembling"]

_lid = None   # SpeechBrain detector cached across calls
# Rough VRAM estimates (MB) for the gpu_slot free-VRAM gate; conservative. ASR values are
# load footprints (used when an engine isn't resident); stage values cover diar/LID/ollama.
_VRAM_EST = {"indic_core": 4000, "indic_flex": 4000,
             "whisper_large_v3": 4000, "whisper_turbo": 2500,
             "diarization": 1500, "lid": 600, "ollama": 5600}


def _effective_filters() -> str:
    """The ffmpeg filter chain V2 actually applies. Empty unless ASR_V2_AUDIO_CLEANUP is on
    (default off) — fixes the inert-flag bug where filters were never passed to to_wav."""
    return ASR_V2_AUDIO_CLEANUP_FILTERS if ASR_V2_AUDIO_CLEANUP else ""


def _fallback_diar(duration):
    """Single-speaker fallback when diarization is unavailable (P1-6): one UNKNOWN speaker
    spanning the call, so the chunker still produces <=25s chunks and a native transcript is
    still generated. Speaker attribution is explicitly unavailable — no invented speakers."""
    from ..engines.speaker.diarization import DiarResult
    return DiarResult(speakers=["SPEAKER_00"],
                      segments=[{"speaker": "SPEAKER_00", "start": 0.0, "end": round(duration, 3)}],
                      overlapping_speech=[])


def _v1_roles(speaker_roles: dict, turns: list) -> dict:
    """Produce the V1-compatible roles map {"agent": <speaker_id>, "customer": <speaker_id>}
    that public._role_of expects (keys are the turn speaker ids). Picks the AGENT/CUSTOMER
    speaker with the most talk time when several share a role; omits a role nobody holds.
    The full, richer V2 map (incl. IVR/OTHER/UNKNOWN and every speaker) stays in the additive
    `speaker_roles` field — no role is fabricated here."""
    talk: dict[str, float] = {}
    for t in turns:
        talk[t["speaker"]] = talk.get(t["speaker"], 0.0) + max(0.0, t["end"] - t["start"])
    out = {}
    for role_key, role_val in (("agent", "AGENT"), ("customer", "CUSTOMER")):
        holders = [s for s, r in speaker_roles.items() if r == role_val]
        if holders:
            out[role_key] = max(holders, key=lambda s: talk.get(s, 0.0))
    return out


_lid_cache: dict = {}   # backend -> loaded detector (SpeechBrain stays the default + comparison option)


def _get_lid(backend: str | None = None):
    """Return the configured LID detector. Default 'speechbrain' (deployed); 'core' selects Core's own
    identify (playground's detector) — see PLAYGROUND_VS_V2_RCA. Cached per backend so both stay available."""
    backend = (backend or config.candidate_config()["lid_backend"]).strip().lower()
    d = _lid_cache.get(backend)
    if d is None:
        if backend == "core":
            from ..engines.language.core_lid import CoreLID
            d = CoreLID()
        else:
            from ..engines.language.speechbrain_lid import SpeechBrainLID
            d = SpeechBrainLID()
        d.load()
        _lid_cache[backend] = d
    return d


def _slice(waveform, start_s, end_s):
    return waveform[int(start_s * _SR):int(end_s * _SR)]


MAX_ASR_ATTEMPTS = int(os.getenv("V2_MAX_ASR_ATTEMPTS", "2"))
# P0.16: extra bounded ASR attempts for a FAILED/REJECTED speech chunk, using alternate engines chosen
# from the call's OTHER in-call detected languages (existing evidence — never a forced per-chunk guess).
MAX_ASR_RECOVERY_ATTEMPTS = int(os.getenv("V2_MAX_ASR_RECOVERY_ATTEMPTS", "2"))
# P0.18: a chunk with at least this much VAD-detected speech is treated as containing speech; an empty
# transcript for it is UNRESOLVED (not silence). Below it, an empty transcript is CONFIRMED SILENCE.
MIN_CHUNK_SPEECH_S = float(os.getenv("V2_MIN_CHUNK_SPEECH_S", "0.3"))
# Provisional safeguard: a recording is materially incomplete if unresolved speech turns are >= this
# fraction of (transcribed + unresolved) turns. 0.5 ⇒ "unresolved >= transcribed". Subject to Box's
# real-recording validation.
UNRESOLVED_MATERIAL_RATIO = float(os.getenv("V2_UNRESOLVED_MATERIAL_RATIO", "0.5"))


def _is_clean_attempt(a) -> bool:
    """True if an engine actually EXECUTED to a validation verdict (not a crash / admission refusal /
    unavailable). A clean execution that returns empty is the primary silence signal; VAD is secondary."""
    s = str(a.get("status", ""))
    return not (s.startswith("error:") or "gpu_admission" in s or s == "unavailable")


def _classify_empty_chunk(chunk_speech_s, attempts) -> str:
    """P0.18 (follow-up): classify an empty transcript. VAD alone can NEVER confirm silence — the primary
    signal is whether an engine executed cleanly; VAD is only secondary evidence on a clean empty.
      'crashed'   — no engine executed cleanly and it wasn't an admission refusal (all crashed) → HARD
                    failure (material; speech lost to engine crashes).
      'admission' — no clean execution and a GPU admission refusal was involved → caller raises
                    GpuAdmissionError for the bounded delayed retry.
      'unresolved'— a clean execution returned empty with VAD speech present OR with VAD unavailable:
                    ambiguous — alternate-engine recovery already ran; flag + count, don't hard-fail.
      'empty_no_speech' — a clean execution returned empty with LOW VAD evidence: likely silence, but not
                    CONFIRMED; flag + count, never fails the recording on its own."""
    clean = any(_is_clean_attempt(a) for a in attempts)
    admission = any("gpu_admission" in str(a.get("status", "")) for a in attempts)
    has_speech = chunk_speech_s >= MIN_CHUNK_SPEECH_S     # VAD unavailable → inf → treated as speech
    # A GPU-admission-refused fallback is an UNTRIED capability: if the chunk plausibly has speech and we
    # have no usable text, retry — even if another engine already executed cleanly and returned empty
    # (Box: Core clean-empty + VAD speech + Whisper refused must retry, not deliver immediately).
    if admission and has_speech:
        return "admission"
    if not clean:
        # nothing read the audio. With speech evidence and no retryable admission → hard crash; with low
        # VAD (likely silence, no clean read to confirm) → ambiguous empty (never fails the recording).
        return "crashed" if has_speech else "empty_no_speech"
    # a clean execution returned empty — ambiguous, never a hard crash. VAD only splits the warning.
    return "empty_no_speech" if not has_speech else "unresolved"


def _material_incomplete(crashed: int, unresolved: int, transcribed: int) -> bool:
    """P0.18 (follow-up) #6: a recording is MATERIALLY incomplete — and must not be a clean success —
    when:
      - speech was LOST to unrecoverable engine crashes, OR
      - it produced NO usable transcript at all while speech was present (zero transcribed, some
        unresolved), OR
      - unresolved speech turns are at least half of the (transcribed + unresolved) speech turns
        (i.e. unresolved >= transcribed) — a provisional 50% safeguard, subject to Box's real-recording
        validation; tune via V2_UNRESOLVED_MATERIAL_RATIO.
    An ISOLATED unresolved turn below that ratio is delivered WITH warnings (not a failure), never
    silently dropped. Low-VAD ambiguous empties are counted separately and never gate on their own."""
    if crashed > 0:
        return True
    if unresolved <= 0:
        return False
    # direct float comparison (no int/round): 3T+2U→ok, 2T+2U→incomplete, 2T+3U→incomplete, 1T+23U→incomplete
    return unresolved >= (transcribed + unresolved) * UNRESOLVED_MATERIAL_RATIO


def _fallback_warning(primary, chosen, attempts):
    """If a chunk was transcribed by a NON-primary engine (e.g. Indic→Whisper), surface WHY as a
    warning so the degradation is never silent. Returns None when the primary was used."""
    if not chosen or chosen == primary:
        return None
    reason = "unknown"
    for a in attempts:                      # the primary's recorded status = why it didn't win
        if a.get("engine") == primary:
            reason = a.get("status") or a.get("retry_reason") or "unknown"
            break
    return f"fallback_from_primary:{primary}->{chosen}:{reason}"


def _engine_language(seg_lang):
    """The language value handed to an ASR engine. 'unknown'/None → None (automatic detection);
    any confident code (incl. Indic ml/hi/ta/...) passes through so Indic Core routing is preserved.
    Never passes the literal 'unknown' to Whisper (which would treat it as an invalid forced language)."""
    if seg_lang is None or str(seg_lang).strip().lower() == "unknown":
        return None
    return seg_lang


def _transcribe_chunk(chunk_audio, seg_lang, duration_s, alt_langs=None, force_language=True):
    """Walk the router's candidates in policy order, trying each ELIGIBLE engine until the
    quality validator accepts a result or the attempt budget (V2_MAX_ASR_ATTEMPTS, default 2)
    is spent. Returns (ASRResult-or-None, chosen_engine, attempts).

    P0.16: if the chunk FAILS or is REJECTED by every primary candidate (e.g. an unknown-language chunk
    that only had Whisper, and Whisper crashed), a bounded alternate-engine recovery pass retries with
    engines reachable from the call's OTHER in-call detected languages (`alt_langs` — existing evidence,
    not a forced guess). Speech is never silently discarded on an engine exception.

    Distinguishes load-failure from inference-failure: an UNAVAILABLE engine (load failed /
    unregistered) or an admission rejection is recorded but does NOT consume the attempt
    budget (so a dead engine can't starve the real retries). Engines run via the model
    manager (bounded residency) under the GPU slot (serialized, VRAM-gated); admission is
    fail-closed per gpu_scheduler. No paid/cloud fallback exists."""
    from ..engines.asr.base import TranscribeOptions
    from ..engines.asr.quality_validator import validate
    from ..engines.asr.registry import is_available
    from ..engines.asr.router import route
    from ..infrastructure import model_manager
    from ..infrastructure.gpu_scheduler import GpuAdmissionError, gpu_slot

    candidates = route(seg_lang)
    # Never hand "unknown" to an engine as a language — Whisper would treat it as an invalid forced
    # language. Use None (automatic detection). Confident codes (incl. Indic) pass through unchanged,
    # so route()'s Indic Core routing for ml/hi/ta/... is preserved.
    # Q3: force_language=False (set by the runner when the chunk LID was a low-confidence/context
    # fallback and V2_CORE_RELAX_FORCED_LANG is on) routes by seg_lang but lets the engine self-decode
    # (language=None) instead of forcing a possibly-wrong single code — the playground's behaviour.
    lang_param = _engine_language(seg_lang) if force_language else None
    attempts = []
    best = None
    used = 0                                     # real inference attempts (bounded)
    for name in candidates:
        if used >= MAX_ASR_ATTEMPTS:
            break
        if not is_available(name):               # known-unavailable: skip, don't spend budget
            attempts.append({"engine": name, "status": "unavailable"})
            continue
        newly = name not in model_manager.resident()
        est = (_VRAM_EST.get(name, 4000) if newly else 400)
        try:
            with gpu_slot(est_vram_mb=est, label=f"asr:{name}"):
                eng = model_manager.get_asr(name)
                if eng is None:                  # load failed now: unavailable, no budget spent
                    attempts.append({"engine": name, "status": "unavailable"})
                    continue
                used += 1                         # a real inference attempt
                res = eng.transcribe(chunk_audio, TranscribeOptions(language=lang_param, task="transcribe"))
        except GpuAdmissionError as e:
            attempts.append({"engine": name, "status": "gpu_admission_rejected", "detail": str(e)[:120]})
            if candidates and name == candidates[0]:
                # the PRIMARY engine is temporarily unavailable (load/inference admission). Do NOT
                # silently substitute a secondary engine (e.g. Whisper for Malayalam) — propagate so the
                # recording is bounded-requeued when GPU memory frees (transient, never permanent).
                raise
            continue                              # a secondary admission rejection doesn't count as an attempt
        except Exception as e:
            used += 1
            attempts.append({"engine": name, "status": f"error:{type(e).__name__}"})
            continue
        v = validate(res.native_text, expected_lang=seg_lang, detected_lang=res.language,
                     duration_s=duration_s, had_speech=True)
        attempts.append({"engine": name, "status": v.status, "retry_reason": v.retry_reason})
        if best is None:
            best = (res, name, v)
        if v.status == "ok":
            res.warnings = list(res.warnings or []) + list(v.warnings)
            fw = _fallback_warning(candidates[0] if candidates else None, name, attempts)
            if fw:                               # non-primary engine used → expose the degradation
                res.warnings.append(fw)
            return res, name, attempts
    # P0.16: targeted alternate-engine recovery — only for a FAILED (no result) or REJECTED (best not ok)
    # speech chunk. Try engines reachable from the call's OTHER in-call languages, with that language as
    # evidence (never a forced guess). Bounded; best-effort (recovery never raises/discards speech).
    if alt_langs and (best is None or best[2].status != "ok"):
        tried = {a["engine"] for a in attempts}
        rec_used = 0
        for alt in alt_langs:
            if rec_used >= MAX_ASR_RECOVERY_ATTEMPTS:
                break
            alt_lp = _engine_language(alt)
            for name in route(alt):
                if rec_used >= MAX_ASR_RECOVERY_ATTEMPTS:
                    break
                if name in tried or not is_available(name):
                    continue
                tried.add(name)
                newly = name not in model_manager.resident()
                est = (_VRAM_EST.get(name, 4000) if newly else 400)
                try:
                    with gpu_slot(est_vram_mb=est, label=f"asr:{name}:recovery"):
                        eng = model_manager.get_asr(name)
                        if eng is None:
                            attempts.append({"engine": name, "status": "unavailable", "recovery": True})
                            continue
                        rec_used += 1
                        res = eng.transcribe(chunk_audio, TranscribeOptions(language=alt_lp, task="transcribe"))
                except GpuAdmissionError as e:    # recovery is best-effort — never propagate/discard
                    attempts.append({"engine": name, "status": "gpu_admission_rejected",
                                     "recovery": True, "detail": str(e)[:120]})
                    continue
                except Exception as e:
                    attempts.append({"engine": name, "status": f"error:{type(e).__name__}", "recovery": True})
                    continue
                v = validate(res.native_text, expected_lang=alt, detected_lang=res.language,
                             duration_s=duration_s, had_speech=True)
                attempts.append({"engine": name, "status": v.status,
                                 "retry_reason": v.retry_reason, "recovery": True})
                # prefer a recovery result that actually produced text over an empty/rejected best
                if best is None or (not best[0].native_text.strip() and res.native_text.strip()):
                    best = (res, name, v)
                if v.status == "ok":
                    res.warnings = list(res.warnings or []) + list(v.warnings) + ["asr_recovery_used"]
                    return res, name, attempts

    if best is not None:                         # nothing passed clean -> keep the first result,
        res0, name0, v0 = best                   # and SURFACE the validator warnings on the turn so a
        res0.warnings = list(res0.warnings or []) + list(v0.warnings)   # flagged (e.g. implausible_script)
        fw = _fallback_warning(candidates[0] if candidates else None, name0, attempts)
        if fw:
            res0.warnings.append(fw)
        return res0, name0, attempts             # transcript is never silently authoritative
    return None, None, attempts


def _batch_prepass(chunks, seg_langs, waveform, batch_size):
    """Pre-transcribe Indic-Core-routed chunks in bounded batches grouped by language (the adapter sorts
    pieces by length internally). Returns {chunk_index: (ASRResult, "indic_core")} for chunks that batched
    AND passed quality. A failed batch, or a chunk that fails validation, is simply NOT cached → the
    sequential loop handles it (quality retry + whisper fallback) — never dropped. GPU admission is sized
    for the padded batch. Preserves chunk identity: results are keyed by the chunk's index
    (order/id/timestamps/speaker stay with the chunk in the caller's loop).

    P0.13: a PROGRAMMING error (bad import, undefined name, wrong signature) is logged LOUDLY with a full
    traceback — batching is never *silently* disabled by a bug (that masked the whole feature being dead
    in 35c1f5a). Runtime admission/VRAM failures are an expected, quieter sequential fallback."""
    from ..engines.asr.base import TranscribeOptions
    from ..engines.asr.quality_validator import validate
    from ..engines.asr.registry import is_available
    from ..engines.asr.router import route
    from ..infrastructure import model_manager

    cache = {}
    groups: dict = {}                                         # engine-language -> [chunk indices], SAME language
    for i, (ch, lang) in enumerate(zip(chunks, seg_langs)):
        primary = (route(lang) or [None])[0]
        if primary != "indic_core" or not is_available("indic_core"):
            continue                                          # non-indic → sequential path
        # P0.13 defect 8: an unknown/None language can't be batched (encode_prompt(None) raises); keep it
        # on the existing sequential identification path, never a forced guess.
        eng_lang = _engine_language(lang)
        if eng_lang is None:
            continue
        groups.setdefault(eng_lang, []).append(i)
    if not groups:
        return cache
    try:
        eng = model_manager.get_asr("indic_core")
    except Exception:
        eng = None
    if eng is None or not hasattr(eng, "transcribe_batch"):
        log.info("indic_core batch pre-pass skipped: engine unavailable or no transcribe_batch")
        return cache
    total = sum(len(v) for v in groups.values())
    log.info("indic_core batch pre-pass: %d chunk(s) across %d language group(s), bs=%d",
             total, len(groups), batch_size)
    for lang, idxs in groups.items():                         # one same-language group at a time
        opts = TranscribeOptions(language=_engine_language(lang), task="transcribe")
        audios = [_slice(waveform, chunks[j].start, chunks[j].end) for j in idxs]
        try:
            # the adapter does piece-level batching (V2_INDIC_BATCH_SIZE) + per-batch GPU admission;
            # returns one result per input chunk, order-aligned.
            results = eng.transcribe_batch(audios, opts)
        except (ImportError, NameError, AttributeError, TypeError) as e:
            # P0.13: a bug in the batch path — surface it LOUDLY (never a silent sequential fallback).
            log.error("indic_core batch pre-pass has a PROGRAMMING error (%s) — batching is broken, not "
                      "just unavailable; falling back to sequential for %d %s chunks",
                      type(e).__name__, len(idxs), lang, exc_info=True)
            continue
        except Exception as e:                                # runtime (OOM/admission) → sequential recovery
            log.warning("indic_core batch failed for %d %s chunks (%s) — sequential fallback",
                        len(idxs), lang, e)
            continue
        if not results or len(results) != len(idxs):
            log.warning("indic_core batch returned %s results for %d %s chunks — sequential fallback",
                        (len(results) if results else 0), len(idxs), lang)
            continue
        for j, r in zip(idxs, results):                       # map 1:1 back to chunk indices (order preserved)
            dur = chunks[j].end - chunks[j].start
            v = validate(r.native_text, expected_lang=lang, detected_lang=r.language,
                         duration_s=dur, had_speech=True)
            if v.status == "ok":
                r.warnings = list(r.warnings or []) + list(v.warnings)
                cache[j] = (r, "indic_core")
            # else: leave uncached → sequential path redoes it (quality retry + fallback metadata)
    log.info("indic_core batch pre-pass: %d/%d chunk(s) batched+validated, %d → sequential",
             len(cache), total, total - len(cache))
    return cache


def transcribe_only_v2(src, language=None, speakers=None, target_language="English",
                       on_stage=None, on_progress=None, work_id=None,
                       allow_admission_retry=True) -> dict:
    from ..infrastructure.perf import Perf
    perf = Perf()
    _prev = {"name": None}

    def stage(n):
        if _prev["name"]:
            perf.mark(_prev["name"])     # close out the previous stage with its real duration
        _prev["name"] = n
        if on_stage:
            on_stage(n)

    t0 = time.time()
    timings = {}

    stage("Ingesting")
    audio_path = ingest.resolve_input(src)

    stage("Preprocessing")
    meta = preprocess.probe(audio_path)
    work_dir = DATA_DIR / (work_id or audio_path.stem)
    wav = preprocess.to_wav(audio_path, work_dir / "audio16k.wav",
                            clean=ASR_V2_AUDIO_CLEANUP, filters=_effective_filters())
    waveform, sr = preprocess.load_waveform(wav)
    duration = meta.get("duration", len(waveform) / _SR) or (len(waveform) / _SR)

    ring_safe = None                                 # (intervals, info) once the ring-safe detector has run
    second_look = False                              # True: only the ring-safe detector found speech in this call
    if VAD_GATE_ENABLED:
        stage("Checking speech")
        speech_sec, _seg_count = vad.speech_stats(waveform, sr)   # (seconds, COUNT) — NOT intervals
        if speech_sec < MIN_SPEECH_SECONDS:
            if not config.V2_RING_SAFE_VAD:
                return _no_speech_result(audio_path, duration, speech_sec, t0)
            ring_safe = vad.ring_safe_speech(waveform, sr)        # second look without the ringing
            heard = ring_safe[1]["speech_seconds"]                # None: detector failed -> transcribe, never drop
            if heard is not None and heard < MIN_SPEECH_SECONDS:
                return _no_speech_result(audio_path, duration, heard, t0, speech_check=ring_safe[1])
            second_look = heard is not None

    from ..infrastructure.gpu_scheduler import GpuAdmissionError, gpu_slot
    warnings_v2: list[str] = []

    # --- Diarizing (admission-gated; recoverable failure -> single-speaker fallback) ---
    stage("Diarizing")
    _t = time.time()
    from ..engines.speaker.diarization import diarize as v2_diarize
    diar = None
    attribution_available = True
    try:
        with gpu_slot(est_vram_mb=_VRAM_EST["diarization"], label="diarize"):
            diar = v2_diarize(waveform, sr, num_speakers=speakers)
    except GpuAdmissionError:
        raise                          # resource admission is FATAL — never bypass it (P1-6)
    except Exception as e:
        warnings_v2.append(f"diarization_failed:{type(e).__name__}")
        log.warning("V2 diarization failed (%s: %s) — single-speaker fallback, attribution "
                    "unavailable", type(e).__name__, e)
    if diar is None:
        diar = _fallback_diar(duration)
        attribution_available = False
    timings["diarize"] = round(time.time() - _t, 1)

    # --- Language profiling (admission-gated; recoverable failure -> explicit/unknown) ---
    stage("Profiling language")
    _t = time.time()
    from ..engines.language.base import UNKNOWN, LanguageProfile
    from ..engines.language.language_profile import build_recording_profile, segment_language
    detector = None
    profile = None
    try:
        detector = _get_lid()
        speech_intervals = [(s["start"], s["end"]) for s in diar.segments]
        with gpu_slot(est_vram_mb=_VRAM_EST["lid"], label="lid_profile"):
            profile = build_recording_profile(detector, waveform, speech_intervals, diar.segments)
    except GpuAdmissionError:
        raise
    except Exception as e:
        warnings_v2.append(f"lid_failed:{type(e).__name__}")
        log.warning("V2 LID profiling failed (%s: %s) — explicit/unknown language", type(e).__name__, e)
        detector = None
        profile = LanguageProfile(primary=(language or UNKNOWN),
                                  detected=[language] if language else [], is_multilingual=False)
    timings["language_profile"] = round(time.time() - _t, 1)

    stage("Chunking")
    # P0-A: when exclusive diarization is enabled AND the pipeline produced it, build chunks from the
    # non-overlapping partition so no audio interval is transcribed under two speaker IDs. The regular
    # (possibly-overlapping) diarization is retained for overlap diagnostics + the loss measurement below.
    _use_exclusive = bool(config.V2_EXCLUSIVE_DIARIZATION and getattr(diar, "exclusive_segments", None))
    chunk_segments = diar.exclusive_segments if _use_exclusive else diar.segments
    if _use_exclusive:
        # Do NOT silently discard overlapping speech — measure how much the exclusive partition reassigns.
        _overlap_lost = round(sum(max(0.0, o["end"] - o["start"]) for o in diar.overlapping_speech), 2)
        if _overlap_lost > 0:
            warnings_v2.append(f"exclusive_diarization_overlap_reassigned_s:{_overlap_lost}")
        # P2: measure short utterances the exclusive partition dropped (genuine-vs-duplicate sizing), and
        # optionally recover short backchannels (bounded re-duplication) when configured. MEASURED always.
        from ..engines.speaker.diarization import recover_short_overlaps
        chunk_segments, _dropped_short, _recovered_short = recover_short_overlaps(
            chunk_segments, diar.segments, config.V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S)
        if _dropped_short:
            warnings_v2.append(f"exclusive_short_overlap_dropped:{_dropped_short}")
        if _recovered_short:
            warnings_v2.append(f"exclusive_short_overlap_recovered:{_recovered_short}")
    # P0-B: VAD speech intervals (computed once; also reused by playground chunking + ringback).
    _speech_iv = None
    if config.V2_RINGBACK_SUPPRESS or config.candidate_config()["chunk_mode"] == "playground":
        if config.V2_RING_SAFE_VAD:                  # otherwise speech the detector missed counts as "no speech"
            ring_safe = ring_safe or vad.ring_safe_speech(waveform, sr)
            _speech_iv = ring_safe[0]
        else:
            _speech_iv = vad.speech_intervals(waveform, sr)
    _confirmed_rings = []                            # R1.5: padding must not re-enter these
    ring_diag = None                                 # R1.6: ring diagnostics for the internal result
    if config.V2_RINGBACK_SUPPRESS:
        from . import toneguard
        chunk_segments, _ring_info = toneguard.suppress_ringback(
            chunk_segments, waveform, sr, _speech_iv, confirm_tone=config.V2_RINGBACK_CONFIRM_TONE)
        _confirmed_rings = _ring_info.get("confirmed_rings", [])
        if _ring_info.get("removed_seconds", 0) > 0:
            warnings_v2.append(f"ringback_suppressed_s:{_ring_info['removed_seconds']}")
        if _ring_info.get("unconfirmed_spans"):      # R1.6: kept-not-cut spans + dropped tiny residuals
            warnings_v2.append(f"ringback_unconfirmed_spans:{len(_ring_info['unconfirmed_spans'])}")
        if _ring_info.get("dropped_pieces"):
            warnings_v2.append(f"ringback_dropped_fragments:{len(_ring_info['dropped_pieces'])}")
        ring_diag = _ring_info                        # surfaced in the internal result below
    _segments_modified = _use_exclusive or config.V2_RINGBACK_SUPPRESS
    if config.candidate_config()["chunk_mode"] == "playground":
        from .speaker_chunker import chunk_speakers_playground
        # P0-A applies to the PRODUCTION path too (candidate E uses playground): strict boundaries when
        # the exclusive partition drives chunking, so padding can't reintroduce the residual overlap.
        # R1.5: forbidden=confirmed rings so chunk padding never extends a piece back into a ring.
        chunks = chunk_speakers_playground(chunk_segments, duration, speech_segments=_speech_iv,
                                           waveform=waveform, sr=sr, strict_boundaries=_use_exclusive,
                                           forbidden=_confirmed_rings)
    else:
        chunks = chunk_speakers(chunk_segments, duration, strict_boundaries=_use_exclusive,
                                forbidden=_confirmed_rings,
                                pause_aware=config.V2_PAUSE_AWARE_SPLIT, waveform=waveform, sr=sr)
    # P0-A invariant: chunk construction must cover every diarized interval it was given — flag any
    # unexplained speech loss between the (exclusive) diarization and the submitted chunks.
    from .speaker_chunker import coverage_loss
    _cov_loss = coverage_loss(chunk_segments, chunks)
    if _cov_loss > 0.5:
        warnings_v2.append(f"chunk_coverage_loss_s:{_cov_loss}")

    stage("Transcribing")
    _t = time.time()
    turns = []
    model_attempts = []
    # routing language per chunk (explicit override > per-chunk LID > call primary), computed ONCE so
    # the batch pre-pass and the per-chunk loop agree.
    from ..engines.asr.router import route as _route
    _lid_backend = config.candidate_config()["lid_backend"]
    seg_langs = []
    force_langs = []                                 # Q3: per-chunk — force the LID code into the engine?
    lang_decisions = []                              # internal per-chunk routing diagnostics (admin-only)
    for ch in chunks:
        src, reason, conf = "lid", "chunk_lid", None
        if language:
            sl, src, reason = language, "override", "explicit_override"
        elif detector is not None:
            try:
                lr = segment_language(detector, _slice(waveform, ch.start, ch.end),
                                      profile=profile, speaker=ch.speaker)
                sl, src = lr.code, lr.source
                # genuine confidence only — SpeechBrain and Core both expose a probability now; a context
                # fallback has no score so this stays None.
                conf = (round(lr.scores[0].score, 3) if getattr(lr, "scores", None) else None)
                # a real per-chunk detection (speechbrain 'lid' OR core 'core') is a genuine chunk LID;
                # only a 'context'/'unknown' source is a fallback to the dominant/call language.
                reason = "chunk_lid" if src in ("lid", "core") else "context_fallback"
            except Exception:
                sl, src, reason = (profile.primary if profile else UNKNOWN), "context", "lid_error_fallback"
        else:
            sl = (profile.primary if (profile and profile.primary != UNKNOWN) else UNKNOWN)
            src, reason = "context", "no_detector"
        seg_langs.append(sl)
        # Q3: relax the forced language (let the engine self-decode) when the switch is on AND this was a
        # low-confidence/context fallback — never for a confident chunk LID or an explicit override.
        _relax = config.V2_CORE_RELAX_FORCED_LANG and reason not in ("chunk_lid", "explicit_override")
        force_langs.append(not _relax)
        try:
            _eng = (_route(sl) or [None])[0]
        except Exception:
            _eng = None
        lang_decisions.append({"chunk": getattr(ch, "chunk_id", None), "code": sl,
                               "detection_source": src, "confidence": conf, "routing_reason": reason,
                               "engine": _eng, "lid_backend": _lid_backend, "forced_language": not _relax,
                               "duration_s": round((ch.end - ch.start), 2)})
    # bounded Indic-Core batching (default size 1 = no batching → identical sequential behavior)
    batch_cache = {}
    if config.V2_INDIC_BATCH_SIZE > 1:
        try:
            batch_cache = _batch_prepass(chunks, seg_langs, waveform, config.V2_INDIC_BATCH_SIZE)
        except GpuAdmissionError:
            raise                                    # transient primary unavailability → propagate (requeue)
        except Exception as e:
            log.warning("V2 batch pre-pass failed (%s) — full sequential transcription", e)
            batch_cache = {}
        # P0.14 Priority 2 (#3): hand the batch's transient allocations back to the allocator before the
        # per-chunk/translation stages compete for admission.
        from ..infrastructure import model_manager as _mm
        _mm.release_cache()
    # P0.13 defect 9: surface the adapter's batch statistics in the result (not just logs) for the
    # throughput/accuracy benchmark. Results within a language group share one stats dict; dedupe by id.
    batch_stats = []
    _seen_stats = set()
    for res, _eng in batch_cache.values():
        st = (res.quality or {}).get("batch_stats") if res else None
        if st and id(st) not in _seen_stats:
            _seen_stats.add(id(st))
            batch_stats.append(st)
    # P0.16: the call's OTHER in-call detected languages (existing evidence) — used only to pick a
    # COMPATIBLE alternate engine when a chunk fails/rejects. Excludes unknown; never a forced guess.
    alt_langs = []
    for sl in seg_langs:
        el = _engine_language(sl)
        if el and el not in alt_langs:
            alt_langs.append(el)
    if profile and getattr(profile, "primary", None) and profile.primary != UNKNOWN \
            and profile.primary not in alt_langs:
        alt_langs.append(profile.primary)
    for i, ch in enumerate(chunks):
        seg_lang = seg_langs[i]
        chunk_audio = _slice(waveform, ch.start, ch.end)
        if i in batch_cache:                         # batched + quality-validated already
            res, engine = batch_cache[i]
            attempts = [{"engine": "indic_core", "status": "ok", "batched": True}]
        else:
            res, engine, attempts = _transcribe_chunk(
                chunk_audio, seg_lang, ch.end - ch.start, alt_langs=alt_langs,
                force_language=force_langs[i])
        model_attempts.append({"chunk": ch.chunk_id, "attempts": attempts})
        text = res.native_text if res else ""
        warns = list(res.warnings if res else []) + (["all_engines_failed"] if res is None else [])
        # P0.18: classify an EMPTY transcript using VAD/audio evidence, not the attempt outcomes alone.
        #   - A chunk with little/no VAD speech is CONFIRMED SILENCE → never a failure, even if a later
        #     fallback engine crashed or was admission-refused after a clean engine already read it.
        #   - A chunk WITH speech but no transcript is UNRESOLVED: if a capable engine couldn't run because
        #     GPU admission was refused, raise GpuAdmissionError → existing bounded delayed retry (#4);
        #     otherwise it's an explicit transcription failure after valid recovery (#5).
        asr_status = "ok"
        if not text.strip():
            asr_status = _classify_empty_chunk(vad.speech_stats(chunk_audio, sr)[0], attempts)
            if asr_status == "admission":
                if allow_admission_retry:
                    raise GpuAdmissionError(
                        f"chunk {ch.chunk_id}: required speech unresolved — a fallback engine was "
                        f"GPU-admission-refused; defer to bounded retry")
                # retries exhausted → stop retrying; treat as unresolved speech and let the completeness
                # safeguard decide deliver-with-warnings vs explicit error (native text is preserved).
                asr_status = "unresolved"
                warns.append("asr_admission_retry_exhausted")
            # P0.18: expose the right per-turn warning; recovery already ran inside _transcribe_chunk.
            warns.append("empty_no_speech_detected" if asr_status == "empty_no_speech"
                         else "asr_unresolved_speech")
        turns.append({"speaker": ch.speaker, "start": ch.start, "end": ch.end,
                      "text": text, "text_translated": "",
                      "language": (res.language if res else seg_lang),
                      "asr_engine": engine, "timestamp_source": "audio_chunk",
                      "has_overlap": ch.has_overlap, "quality_warnings": warns,
                      "asr_status": asr_status})
    timings["transcribe"] = round(time.time() - _t, 1)
    # P0.18 (follow-up): count turn classes in the transcription metadata and decide MATERIAL
    # incompleteness from existing signals (no arbitrary fraction threshold): a recording is incomplete
    # iff speech was LOST to engine crashes, OR it produced NO usable transcript at all while speech was
    # present. Isolated ambiguous empties among transcribed turns are delivered WITH warnings, not failed.
    _crashed = sum(1 for t in turns if t.get("asr_status") == "crashed")
    _unresolved = sum(1 for t in turns if t.get("asr_status") == "unresolved")
    _empty_no_speech = sum(1 for t in turns if t.get("asr_status") == "empty_no_speech")
    _transcribed = sum(1 for t in turns if t["text"].strip())
    _incomplete = _material_incomplete(_crashed, _unresolved, _transcribed)
    if second_look and not _crashed:
        # Calls like this used to end as no_speech. Engines that ran cleanly and read nothing are not a failure here:
        # no words at all -> still no speech (uncertain); some words -> deliver them, with the usual warning.
        if not _transcribed:
            return _no_speech_result(audio_path, duration, ring_safe[1]["speech_seconds"], t0,
                                     speech_check=ring_safe[1], verdict="uncertain")
        _incomplete = False
    if _crashed or _unresolved:
        warnings_v2.append("transcription_incomplete" if _incomplete
                           else "transcription_ambiguous_empty")

    stage("Translating")
    _t = time.time()
    _tr_required = sum(1 for t in turns if t["text"].strip())
    tr_info = {"required": _tr_required, "translated": 0, "transient": False}
    try:
        _tr_est, _fallback_admit = _translate_admission(gpu_slot)
        with gpu_slot(est_vram_mb=_tr_est, label="translate"):
            tr_info = _translate_turns(turns, fallback_admit=_fallback_admit,
                                       default_lang=getattr(profile, "primary", None)) or tr_info
    except GpuAdmissionError as e:
        log.warning("V2 translation GPU admission REJECTED: %s", e, exc_info=True)   # full exception
        warnings_v2.append("translation_skipped:gpu_admission")
        for tn in turns:                                      # native text preserved; degradation flagged
            tn["quality_warnings"].append("translation_skipped:gpu_admission")
        tr_info = {"required": _tr_required, "translated": 0, "transient": True}
    timings["translate"] = round(time.time() - _t, 1)
    # recompute translated from the turns if the translator didn't report it (e.g. stubbed/legacy)
    if not tr_info.get("translated"):
        tr_info["translated"] = sum(1 for t in turns if t.get("text_translated", "").strip())
    # P0.14: call-level English completeness. Native text is preserved regardless; the job lifecycle uses
    # this to refuse a false "transcribed" success when required English is missing.
    english_required = (tr_info["required"] > 0
                        and str(target_language or "English").strip().lower().startswith("en"))
    translation_status = {
        "required": english_required,
        "turns_requiring": tr_info["required"],
        "turns_translated": tr_info["translated"],
        "missing": max(0, tr_info["required"] - tr_info["translated"]),
        "complete": (not english_required) or tr_info["translated"] >= tr_info["required"],
        "transient_failure": bool(tr_info["transient"]),
    }
    if not translation_status["complete"]:
        warnings_v2.append("translation_incomplete")

    # R3: duplicate-speech reconciliation (flag-gated, NOT releasable). Runs BEFORE role resolution +
    # talk-stats so a removal is reflected consistently in transcript, timestamps, stats and roles. The
    # INDEPENDENT voice evidence (diarization embeddings) is a box/GPU capability not available here → the
    # voice margin is None → nothing is dropped, and the blocker is reported.
    dedupe_diag = None
    if config.V2_DEDUPE_OVERLAP_TURNS:
        from ..engines.speaker.dedupe import reconcile_duplicates, make_voice_margin
        _excl = getattr(diar, "exclusive_segments", None)
        # P1: build the INDEPENDENT voice evidence from pyannote's voiceprints + its embedder when the box
        # has populated them; otherwise None → reconcile keeps every turn (evidence unavailable).
        _emb = getattr(diar, "speaker_embeddings", None)
        _embfn = getattr(diar, "embed_turn", None)
        _voice = make_voice_margin(_embfn, _emb) if (_emb and callable(_embfn)) else None
        _kept_log = []
        try:                                            # the embedder runs on the GPU → normal admission
            with gpu_slot(est_vram_mb=_VRAM_EST["diarization"], label="dedupe_voice"):
                _kept, _dropped = reconcile_duplicates(turns, exclusive_segments=_excl, voice_favor_own=_voice,
                                                       kept_log=_kept_log)
        except Exception as e:                          # refused or failed → no evidence → keep every turn
            log.warning("V2 dedupe voice check skipped: %s", type(e).__name__)
            _voice, _kept, _dropped = None, turns, []
        dedupe_diag = {"candidates_considered": len(turns), "dropped": _dropped, "kept_repeats": _kept_log,
                       "voice_evidence": "available" if _voice else "unavailable_blocker"}
        warnings_v2.append(f"dedupe_dropped:{len(_dropped)}")
        if _voice is None:
            warnings_v2.append("dedupe_voice_evidence_unavailable")   # R3 blocker: nothing droppable yet
        turns = _kept                                   # consistent downstream (roles + stats below)

    stage("Assembling")
    from ..engines.speaker.role_resolver import resolve_roles
    if attribution_available:
        try:
            with gpu_slot(est_vram_mb=_env.ollama_incremental_est_mb, label="roles"):
                role_info = resolve_roles(turns, speakers=diar.speakers)
        except GpuAdmissionError as e:
            log.warning("V2 role-inference GPU admission REJECTED: %s", e, exc_info=True)  # full exception
            role_info = {"speakerRoles": {}, "assignmentSource": "gpu_admission_skipped", "confidence": None}
        except Exception as e:   # role resolution is non-critical -> never fail the job over it
            log.warning("V2 role-inference failed: %s", e, exc_info=True)
            warnings_v2.append(f"role_resolution_failed:{type(e).__name__}")
            role_info = {"speakerRoles": {}, "assignmentSource": "unavailable", "confidence": None}
    else:
        # diarization unavailable -> do NOT invent speakers/roles
        role_info = {"speakerRoles": {}, "assignmentSource": "diarization_unavailable", "confidence": None}
    roles_map = role_info["speakerRoles"]
    for t in turns:
        t["role"] = roles_map.get(t["speaker"], "UNKNOWN")

    # P0-A/P0-B: talk-time must share the chunks' basis — use the segments that actually drove chunking
    # (exclusive partition and/or ringback-suppressed) so seconds aren't double-counted or inflated by ring.
    # R3: when dedupe removed turns, take exactly those spans off the removed speaker's segments. (Turns
    # span the pauses inside them, so switching the basis to turns would inflate everyone's talk-time.)
    _talk_src = chunk_segments if _segments_modified else diar.segments
    if dedupe_diag and dedupe_diag.get("dropped"):
        from ..engines.speaker.dedupe import without_dropped
        _talk_src = without_dropped(_talk_src, dedupe_diag["dropped"])
    stats = assemble.talk_stats(
        [{"start": s["start"], "end": s["end"], "speaker": s["speaker"]} for s in _talk_src],
        duration)

    if _prev["name"]:
        perf.mark(_prev["name"])          # close the final stage
    performance = perf.finalize(duration)

    # A (E1): restore V1's English-in-`text` semantics. V1's Whisper wrote English into turns[].text;
    # V2 transcribed NATIVE there. Done HERE, at the END — after every native-dependent consumer has run
    # (per-chunk ASR, _translate_turns, role resolution, talk_stats, the native-based transcription/
    # translation completeness counts). We move native to the INTERNAL `text_native` and put the validated
    # English translation into the delivered `text`; `text_translated` stays filled. We NEVER substitute
    # untranslated native into the English field — if there's no English, `text` is blank. When NO
    # translation was requested (target_language falsy) we keep native in `text` exactly as V1 did.
    _english_requested = bool(target_language) and str(target_language).strip().lower().startswith("en")
    for t in turns:
        _native = t.get("text", "") or ""
        _eng = t.get("text_translated", "") or ""
        t["text_native"] = _native                       # internal; NOT serialized by public.py
        t["text"] = (_eng if _english_requested else _native)   # delivered field = validated English
    full_text = " ".join(t["text"] for t in turns if t["text"]).strip()            # English (or native if not requested)
    full_text_native = " ".join(t["text_native"] for t in turns if t["text_native"]).strip()
    full_text_tr = " ".join(t["text_translated"] for t in turns if t["text_translated"]).strip()

    result = {
        "input": str(audio_path), "filename": audio_path.name,
        "language": profile.primary, "language_probability": None,
        "target_language": target_language,
        "duration_seconds": round(duration, 1),
        # roles is the V1-COMPATIBLE shape {"agent":<speaker_id>,"customer":<speaker_id>} so
        # public._role_of resolves correctly; the full V2 map is in `speaker_roles` (additive).
        "stats": stats, "roles": _v1_roles(roles_map, turns), "turns": turns,
        "full_text": full_text, "full_text_translated": full_text_tr,
        "full_text_native": full_text_native,   # internal: native join (admin/diagnostics); public.py ignores it
        "language_decisions": lang_decisions,    # internal: per-chunk LID code/source/confidence/routing reason
        "ringback_diagnostics": ring_diag,       # internal (R1.6): confirmed rings / unconfirmed / dropped
        "dedupe_diagnostics": dedupe_diag,        # internal (R3): dropped duplicates + rejection reasons
        "v2_config": config.candidate_config(),  # internal: effective chunk/lid/translator arm for this run
        "summary": {}, "analytics": {},
        "elapsed_seconds": round(time.time() - t0, 1),
        # --- additive V2 fields (ignored by V1 consumers) ---
        "pipeline_version": "v2",
        "speaker_roles": roles_map,          # rich {speaker_id: AGENT/CUSTOMER/IVR/OTHER/UNKNOWN}
        "speaker_attribution_available": attribution_available,
        "language_profile": {"primary": profile.primary, "detected": profile.detected,
                             "is_multilingual": profile.is_multilingual,
                             "speaker_languages": profile.speaker_languages},
        "speakers": diar.speakers, "overlapping_speech": diar.overlapping_speech,
        "role_assignment_source": role_info["assignmentSource"],
        "model_attempts": model_attempts,
        "warnings": warnings_v2,
        "performance": performance,
        "batch_stats": batch_stats,                   # P0.13 defect 9: per-batch sizes/padding/retries/loops
        "translation": translation_status,           # P0.14: English completeness (gates job success)
        "transcription": {                            # P0.16/P0.18: native-ASR completeness (gates success)
            "complete": not _incomplete,              # _incomplete = _material_incomplete(...) result
            "failed_chunks": _crashed,                # speech lost to engine crashes (material)
            "unresolved_chunks": _unresolved,         # clean-empty with speech/unavailable VAD (ambiguous)
            "empty_no_speech_chunks": _empty_no_speech,   # clean-empty with low VAD (likely silence)
            "transcribed_chunks": _transcribed,
            "speech_chunks": len(turns),
        },
        "params": {"pipeline": "v2", "audio_cleanup": ASR_V2_AUDIO_CLEANUP,
                   "audio_cleanup_filters": _effective_filters(), "stage_timings": timings,
                   "target_language": target_language},
    }

    # V2 is fully self-hosted: NO cloud/Gemini escalation path exists. Local failures are
    # handled by the per-chunk fallback walk + quality validator above (recorded in
    # model_attempts); a chunk with no usable transcript returns empty text + warnings
    # rather than ever leaving the box.
    return result


# Translation failures that are worth a bounded retry (server frozen / unreachable / admission), vs
# content-specific partials that re-running won't fix. (P0.14)
_TRANSIENT_TR_ERRORS = {"ReadTimeout", "ConnectTimeout", "ConnectError", "ConnectionError",
                        "TimeoutException", "TimeoutError", "RemoteProtocolError", "PoolTimeout",
                        "GpuAdmissionError"}


def _translate_admission(gpu_slot):
    """F4: the translate stage's GPU-admission estimate + Qwen-fallback admitter, chosen by the resolved
    translator. Qwen → its live RESIDENT-AWARE estimator (a stale pre-lock 5600 can't reject once Qwen is
    resident), no separate fallback admitter. IndicTrans2 (Arm E) → a conservative, NON-ZERO sidecar
    estimate for its inference spike, plus a fallback admitter that admits the Qwen RECOVERY under Qwen's
    OWN estimate as a nested reentrant slot (the shared RLock makes the nesting deadlock-free). The 2000 MB
    reserve + fail-closed behaviour live in gpu_slot and are untouched. Returns (est, fallback_admit)."""
    if config.candidate_config()["translator"] == "indictrans2":
        return (config.V2_INDICTRANS2_VRAM_MB,
                lambda: gpu_slot(est_vram_mb=_env.ollama_incremental_est_mb, label="translate_fallback"))
    return (_env.ollama_incremental_est_mb, None)


def _reject_reason(w: str) -> str:
    """A compact reason label from an unresolved warning — NO transcript text, just the cause."""
    parts = w.split(":")
    if "quality" in parts:
        k = parts.index("quality")
        return parts[k + 1] if len(parts) > k + 1 else "quality"
    if "transient" in parts:
        return "transient"
    return parts[-1] if len(parts) > 1 else "unresolved"


# Unicode-block → internal language code. The native transcript's SCRIPT is deterministic evidence of
# the source language (Core writes Indic text in its own script, English in Latin) — no model needed.
_SCRIPT_BLOCKS = [
    ("ml", 0x0D00, 0x0D7F), ("ta", 0x0B80, 0x0BFF), ("te", 0x0C00, 0x0C7F),
    ("kn", 0x0C80, 0x0CFF), ("bn", 0x0980, 0x09FF), ("gu", 0x0A80, 0x0AFF),
    ("pa", 0x0A00, 0x0A7F), ("or", 0x0B00, 0x0B7F),
    ("hi", 0x0900, 0x097F),   # Devanagari → Hindi for these calls (mr/ne/sa share the block)
]


def _script_lang(text: str):
    """Dominant-script language of `text`, or None if inconclusive. An Indic script wins when it holds
    the most letters; otherwise Latin-dominant text → 'en'. Pure + deterministic (no GPU/model).
    Caveat: romanised Indic (Latin letters, Indic language) would read as 'en' — Core emits native
    script, so that's rare here; flagged for Box validation."""
    if not text:
        return None
    counts = {}
    latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 0x250:                      # Basic Latin + Latin-1/extended
            latin += 1
            continue
        for code, lo, hi in _SCRIPT_BLOCKS:
            if lo <= o <= hi:
                counts[code] = counts.get(code, 0) + 1
                break
    if counts:
        top = max(counts, key=counts.get)
        if counts[top] >= latin:           # an Indic script is at least as present as Latin → it wins
            return top
    return "en" if latin else None


def _translate_turns(turns, fallback_admit=None, default_lang=None) -> dict:
    """Attach text_translated via the translation router. English passes through; the non-English engine is
    config-selected (Arm E = IndicTrans2 with Qwen recovery). Failures leave text_translated empty with a
    turn warning. Returns {required, translated, transient}; native text is ALWAYS preserved.

    fallback_admit (F4): an optional GPU-admission context-manager FACTORY the router wraps around the Qwen
    recovery call so the fallback is admitted under QWEN's estimate (not IndicTrans2's), reentrantly.
    default_lang: the recording's dominant language — the source-language fallback when a turn's own LID is
    unknown. Previously hardcoded 'ml', which translated English/Hindi turns AS Malayalam source and
    corrupted their meaning; now we use the turn's code, then the recording primary, then 'ml' only as a
    last resort when nothing is known."""
    from ..engines.translation.base import TranslationItem
    from ..engines.translation.router import translate_items
    from ..engines.language.base import UNKNOWN

    def _src_lang(t):
        # Priority: confident per-turn LID → the native transcript's SCRIPT (deterministic, no model) →
        # recording-dominant language → 'ml' last resort. Recording-dominant is NOT assumed correct for an
        # unknown turn (Box's correction); the native script the engine actually produced is stronger
        # evidence. Script-detected English also means the router passes it through (no needless en→en).
        code = (t.get("language") or "").strip().lower()
        if code and code != UNKNOWN:
            return code
        scr = _script_lang(t.get("text", ""))
        if scr:
            return scr
        d = (default_lang or "").strip().lower()
        if d and d != UNKNOWN:
            return d
        return "ml"

    # R2: Malayalam "appam/then" translator-input correction (flag-gated). Changes ONLY the item text
    # handed to the translator — never the stored native text. Applies to both the primary translator and
    # the fallback because translate_items receives the corrected item text.
    _appam_fix = config.V2_ML_APPAM_FIX
    appam_turns = []
    if _appam_fix:
        from ..engines.translation.ml_corrections import correct_translator_text
    items, idx = [], []
    for i, t in enumerate(turns):
        if not t["text"].strip():
            continue
        src = _src_lang(t)
        tx = t["text"]
        if _appam_fix and src == "ml":
            nb = [turns[i - 1]["text"] if i > 0 else "", turns[i + 1]["text"] if i + 1 < len(turns) else ""]
            tx, applied = correct_translator_text(t["text"], nb)
            if applied:
                appam_turns.append(i)
        items.append(TranslationItem(i=len(items), text=tx, src_lang=src, speaker=t["speaker"]))
        idx.append(i)
    if not items:
        return {"required": 0, "translated": 0, "transient": False, "ml_appam_fix_turns": appam_turns}
    required = len(items)
    # config selects the non-English translator (default Qwen); English stays passthrough either way.
    _tr = config.candidate_config()["translator"]
    _overrides = {"_default": "indictrans2"} if _tr == "indictrans2" else None
    try:
        out = {o.i: o for o in translate_items(items, tgt_lang="en", overrides=_overrides,
                                               fallback_admit=fallback_admit)}
    except Exception as e:
        # the whole call raised (server unreachable before any per-window handling) — transient by type.
        for ti in idx:
            turns[ti]["quality_warnings"].append(f"translation_failed:{type(e).__name__}")
        return {"required": required, "translated": 0, "transient": type(e).__name__ in _TRANSIENT_TR_ERRORS,
                "ml_appam_fix_turns": appam_turns}
    translated = 0
    transient = False                                     # P0.14 gap 1: decide from timeout/connection evidence
    reasons: dict = {}                                    # reject-reason tally (no transcript text) for logs
    engines: dict = {}                                    # actual engine per translated turn, aggregated
    for j, ti in enumerate(idx):
        o = out.get(j)
        txt = (o.text if o else "") or ""
        warns = list(o.warnings) if (o and o.warnings) else []
        turns[ti]["text_translated"] = txt
        eng = getattr(o, "engine", None) if o else None
        if eng:                                           # F3: record the ACTUAL engine per turn (INTERNAL;
            turns[ti]["translation_engine"] = eng         # public/webhook serializers don't include it).
            engines[eng] = engines.get(eng, 0) + 1
        unresolved = [w for w in warns if "translation_unresolved" in w]
        if warns:
            turns[ti]["quality_warnings"].append("translation_partial")
        for w in unresolved:
            r = _reject_reason(w)
            reasons[r] = reasons.get(r, 0) + 1
        # P0.14 gap 2: a turn counts as translated ONLY if it has text AND no unresolved window — a
        # half-translated long turn is incomplete, not complete.
        if txt.strip() and not unresolved:
            translated += 1
        # evidence of a server-side (retry-worthy) shortfall: a :transient-tagged unresolved window. N2:
        # match ':transient' as a colon-delimited TAG anywhere, not only at the end — IndicTrans2 emits
        # 'translation_unresolved:transient:URLError' (transient in the middle), which the old endswith
        # check missed, so an IndicTrans2 outage errored at once instead of bounded-retrying like Qwen.
        if any("transient" in w.split(":") for w in unresolved):
            transient = True
    # F3: log engine mix + reject reasons/counts — NEVER any transcript text.
    log.info("V2 translation: required=%d translated=%d engines=%s rejects=%s", required, translated,
             engines, reasons)
    return {"required": required, "translated": translated, "transient": transient,
            "ml_appam_fix_turns": appam_turns}


def _no_speech_result(audio_path, duration, speech_sec, t0, speech_check=None, verdict=None) -> dict:
    return {
        "input": str(audio_path), "filename": audio_path.name,
        "language": None, "language_probability": 0.0, "target_language": None,
        "duration_seconds": round(duration, 1),
        "stats": {"duration_seconds": round(duration, 1), "speech_seconds": round(speech_sec, 1),
                  "silence_seconds": round(max(0.0, duration - speech_sec), 1),
                  "num_speakers": 0, "per_speaker": {}},
        "roles": {}, "turns": [], "full_text": "", "full_text_translated": "",
        "translation": {"required": False, "complete": True, "turns_requiring": 0,
                        "turns_translated": 0, "missing": 0, "transient_failure": False},
        "transcription": {"complete": True, "failed_chunks": 0, "unresolved_chunks": 0,
                          "empty_no_speech_chunks": 0, "transcribed_chunks": 0, "speech_chunks": 0},
        "summary": {}, "analytics": {}, "no_speech": True, "speech_seconds": round(speech_sec, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "pipeline_version": "v2", "params": {"pipeline": "v2", "vad_gate": True},
        # internal only: whether "no speech" is confirmed or merely uncertain
        **({"speech_check": {**speech_check, "verdict": verdict or vad.no_speech_verdict(speech_sec)}} if speech_check else {}),
    }
