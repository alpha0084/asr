"""Acoustic diarization adapter (V2 spec §10).

Reuses the WORKING V1 pyannote `speaker-diarization-community-1` call (don't rewrite a good
component) and reshapes it to the V2 contract: speakers, segments, and detected overlap.
Diarization identifies WHO spoke WHEN — it does NOT separate overlapping voices, and it
does NOT assign Agent/Customer roles (that's role_resolver, at call level). Pass audio as
a 16 kHz mono waveform; num_speakers stays unset unless the caller knows it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DiarResult:
    speakers: list[str]
    segments: list[dict]                       # [{speaker, start, end}] (internal key; may overlap)
    overlapping_speech: list[dict] = field(default_factory=list)  # [{start, end, speakers:[...]}]
    exclusive_segments: list[dict] | None = None  # non-overlapping partition (community-1), or None
    # P1: per-speaker voiceprints (pyannote's own embeddings, label -> vector) + a callable that embeds an
    # arbitrary turn's audio with the SAME loaded model — used by R3's independent voice evidence. Both
    # None until the box wiring populates them; R3 then keeps all turns (voice evidence unavailable).
    speaker_embeddings: dict | None = None
    embed_turn: object | None = None


def _overlaps(a, b) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def _find_overlaps(segs):
    out = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b = segs[i], segs[j]
            if a["speaker"] != b["speaker"] and _overlaps(a, b):
                out.append({"start": round(max(a["start"], b["start"]), 3),
                            "end": round(min(a["end"], b["end"]), 3),
                            "speakers": sorted({a["speaker"], b["speaker"]})})
    return out


def _norm(segs):
    return [{"speaker": s["speaker"], "start": round(s["start"], 3), "end": round(s["end"], 3)}
            for s in segs]


def recover_short_overlaps(exclusive, regular, max_s):
    """P2: the exclusive partition assigns overlaps to ONE speaker, deleting the other speaker's
    audio there — which can drop a GENUINE short backchannel. Returns
    (segments, dropped_count, recovered_count):
      - dropped_count: short (<= max_s, or <= 2s for the measurement when max_s<=0) regular segments the
        exclusive partition does NOT cover with the SAME speaker — MEASURED always, so Box can quantify
        how many short utterances the exclusive mode removed (genuine vs duplicate).
      - when max_s > 0, those dropped shorts are re-inserted as their own chunks (bounded re-duplication
        of only short spans), and recovered_count reflects them; otherwise segments == exclusive and
        recovered_count == 0 (do not blindly restore overlaps)."""
    if not exclusive:
        return list(regular), 0, 0
    measure_max = max_s if max_s > 0 else 2.0

    def _ov(a, b):
        return a["start"] < b["end"] and b["start"] < a["end"]

    dropped = []
    for r in regular:
        if (r["end"] - r["start"]) > measure_max:
            continue
        if any(e["speaker"] == r["speaker"] and _ov(e, r) for e in exclusive):
            continue                                  # already represented by the same speaker
        dropped.append(r)
    if max_s > 0:
        recov = [dict(r) for r in dropped if (r["end"] - r["start"]) <= max_s]
        return list(exclusive) + recov, len(dropped), len(recov)
    return list(exclusive), len(dropped), 0


def diarize(waveform, sr, num_speakers=None) -> DiarResult:
    from ... import config
    from ...pipeline import diarize as _dz         # reuse the working pyannote call (one run, all outputs)
    voiceprints, embed_turn = None, None
    if config.V2_DEDUPE_OVERLAP_TURNS:             # R3 only: keep the voiceprints this run already computed
        segs, exclusive, voiceprints = _dz.diarize_with_voiceprints(waveform, sr, num_speakers=num_speakers)

        def embed_turn(turn):
            return _dz.embed_span(waveform, sr, turn["start"], turn["end"])
    else:
        segs, exclusive = _dz.diarize_both(waveform, sr, num_speakers=num_speakers)  # sorted by start
    speakers = sorted({s["speaker"] for s in segs})
    # Keep the INTERNAL key "speaker" (what chunker/profile/talk_stats all expect) — the
    # external spec's "speakerId" naming is applied only where the result is serialized.
    return DiarResult(speakers=speakers, segments=_norm(segs),
                      overlapping_speech=_find_overlaps(segs),
                      exclusive_segments=(_norm(exclusive) if exclusive else None),
                      speaker_embeddings=voiceprints, embed_turn=embed_turn)
