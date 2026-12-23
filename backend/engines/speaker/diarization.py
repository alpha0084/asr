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
    segments: list[dict]                       # [{speaker, start, end}] (internal key)
    overlapping_speech: list[dict] = field(default_factory=list)  # [{start, end, speakers:[...]}]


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


def diarize(waveform, sr, num_speakers=None) -> DiarResult:
    from ...pipeline.diarize import diarize as _v1_diarize   # reuse the working pyannote call
    segs = _v1_diarize(waveform, sr, num_speakers=num_speakers)   # [{start,end,speaker}] sorted
    speakers = sorted({s["speaker"] for s in segs})
    # Keep the INTERNAL key "speaker" (what chunker/profile/talk_stats all expect) — the
    # external spec's "speakerId" naming is applied only where the result is serialized.
    out_segs = [{"speaker": s["speaker"], "start": round(s["start"], 3), "end": round(s["end"], 3)}
                for s in segs]
    return DiarResult(speakers=speakers, segments=out_segs, overlapping_speech=_find_overlaps(segs))
