"""Speaker-aware audio chunking (V2 spec §11).

Turns pyannote diarization into speaker-PURE chunks sized for the ASR models (Indic Core
is single-speaker, ~30s). Never merges across another speaker, prefers to keep chunks
within a preferred length, preserves short utterances and original timestamps, clamps
padding so it can't pull in a neighbour's speech, tracks every source interval, and flags
overlap. It does NOT invent word timestamps and does NOT physically separate overlapping
voices (diarization can't).

Algorithm:
  1. Pre-split any single-speaker region longer than pref_max into consecutive <=pref_max
     pieces (continuous speech; a refinement would cut at VAD pauses).
  2. Greedily merge consecutive SAME-speaker pieces while the gap is small and the running
     length stays <= pref_max (so no chunk ever exceeds pref_max <= hard_max).
  3. Pad + clamp against neighbours; flag overlap against other speakers' regions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MERGE_GAP_S = 0.4
PAD_S = 0.2
PREF_MAX_S = 25.0
MAX_S = 30.0


@dataclass
class Chunk:
    chunk_id: str
    speaker: str
    start: float
    end: float
    source_intervals: list[tuple[float, float]] = field(default_factory=list)
    has_overlap: bool = False

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


def _overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _presplit(segs, pref_max):
    """Split any segment longer than pref_max into consecutive <=pref_max pieces."""
    out = []
    for s in segs:
        st, en, spk = s["start"], s["end"], s["speaker"]
        if en - st <= pref_max:
            out.append((st, en, spk))
            continue
        cur = st
        while cur < en:
            nxt = min(cur + pref_max, en)
            out.append((cur, nxt, spk))
            cur = nxt
    return out


def chunk_speakers(diar_segments, duration, *, merge_gap=MERGE_GAP_S, pad=PAD_S,
                   pref_max=PREF_MAX_S, hard_max=MAX_S) -> list[Chunk]:
    """diar_segments: [{start,end,speaker}] (pyannote). Returns chronological Chunks,
    each speaker-pure and <= pref_max long. Overlap vs other speakers is flagged."""
    raw = sorted((s for s in diar_segments if s["end"] > s["start"]),
                 key=lambda s: (s["start"], s["end"]))
    if not raw:
        return []
    pieces = _presplit(raw, pref_max)

    # group: merge same-speaker, small-gap, while staying within pref_max
    groups: list[list[tuple[float, float, str]]] = []
    for st, en, spk in pieces:
        if groups:
            g = groups[-1]
            g_spk = g[0][2]
            if spk == g_spk and (st - g[-1][1]) <= merge_gap and (en - g[0][0]) <= pref_max:
                g.append((st, en, spk))
                continue
        groups.append([(st, en, spk)])

    # realize chunks with padding clamped against neighbouring (different-speaker) regions
    chunks: list[Chunk] = []
    for idx, g in enumerate(groups):
        spk = g[0][2]
        g_start, g_end = g[0][0], g[-1][1]
        lo = max(0.0, g_start - pad)
        hi = min(duration or g_end, g_end + pad)
        for s in raw:
            if s["speaker"] == spk:
                continue
            if s["end"] <= g_start:                 # earlier other-speaker region
                lo = max(lo, min(s["end"], g_start))
            if s["start"] >= g_end:                 # later other-speaker region
                hi = min(hi, max(s["start"], g_end))
        has_ov = any(s["speaker"] != spk and _overlaps((g_start, g_end), (s["start"], s["end"]))
                     for s in raw)
        chunks.append(Chunk(chunk_id=f"chunk_{idx:03d}", speaker=spk,
                            start=round(lo, 3), end=round(hi, 3),
                            source_intervals=[(round(a, 3), round(b, 3)) for a, b, _ in g],
                            has_overlap=has_ov))
    return chunks
