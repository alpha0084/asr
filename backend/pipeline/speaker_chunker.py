"""Speaker-aware audio chunking (V2 spec §11).

Turns VAD speech + pyannote diarization into speaker-PURE chunks sized for the ASR
models (Indic Core is single-speaker, ~30s). Merges nearby same-speaker turns, never
merges across another speaker, prefers natural pauses, preserves short utterances and
original timestamps, clamps padding so it can't pull in a neighbour's speech, tracks
every source interval, and flags overlap. It does NOT invent word timestamps and does
NOT physically separate overlapping voices (that's not what diarization does).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Defaults mirror configs/ (spec §11); all overridable.
MERGE_GAP_S = 0.4
PAD_S = 0.2
PREF_MIN_S = 5.0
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


def chunk_speakers(diar_segments, duration, *, merge_gap=MERGE_GAP_S, pad=PAD_S,
                   pref_max=PREF_MAX_S, hard_max=MAX_S) -> list[Chunk]:
    """diar_segments: [{start,end,speaker}] (pyannote). Returns chronological Chunks.
    Overlap is detected against OTHER speakers' segments and flagged, not merged."""
    segs = sorted((s for s in diar_segments if s["end"] > s["start"]),
                  key=lambda s: (s["start"], s["end"]))
    if not segs:
        return []

    chunks: list[Chunk] = []
    counter = 0
    cur_spk = None
    cur_start = cur_end = 0.0
    cur_sources: list[tuple[float, float]] = []

    def flush():
        nonlocal counter
        if cur_spk is None:
            return
        # clamp padding so it never crosses into a different speaker's region
        lo = max(0.0, cur_start - pad)
        hi = min(duration or cur_end, cur_end + pad)
        for s in segs:
            if s["speaker"] == cur_spk:
                continue
            if s["start"] < cur_start and s["start"] >= lo:   # earlier neighbour
                lo = max(lo, s["end"]) if s["end"] <= cur_start else lo
            if s["end"] > cur_end and s["end"] <= hi:         # later neighbour
                hi = min(hi, s["start"]) if s["start"] >= cur_end else hi
        has_ov = any(s["speaker"] != cur_spk and _overlaps((cur_start, cur_end), (s["start"], s["end"]))
                     for s in segs)
        chunks.append(Chunk(chunk_id=f"chunk_{counter:03d}", speaker=cur_spk,
                            start=round(lo, 3), end=round(hi, 3),
                            source_intervals=list(cur_sources), has_overlap=has_ov))
        counter += 1

    for s in segs:
        spk, st, en = s["speaker"], s["start"], s["end"]
        if cur_spk is None:
            cur_spk, cur_start, cur_end, cur_sources = spk, st, en, [(st, en)]
            continue
        same = spk == cur_spk
        gap = st - cur_end
        would = en - cur_start
        # merge only same-speaker, small-gap, and within the hard duration cap
        if same and gap <= merge_gap and would <= hard_max:
            cur_end = max(cur_end, en)
            cur_sources.append((st, en))
            # soft-split at a natural pause once past the preferred max
            if (cur_end - cur_start) >= pref_max and gap > 0:
                flush()
                cur_spk = None
        else:
            flush()
            cur_spk, cur_start, cur_end, cur_sources = spk, st, en, [(st, en)]
        # hard cap: never exceed hard_max in one chunk
        if cur_spk is not None and (cur_end - cur_start) > hard_max:
            cur_end = cur_start + hard_max
            flush()
            cur_spk = None
    flush()
    return chunks
