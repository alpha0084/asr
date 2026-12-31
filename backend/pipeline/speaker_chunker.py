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


def _clamp_padding(lo, hi, g_start, g_end, spk, raw, strict):
    """Pull a chunk's padded [lo,hi] back so it never includes another speaker's audio. Shared by both
    chunkers. strict (P0-A, exclusive diarization): split the gap to the nearest different-speaker region
    at its MIDPOINT so two adjacent chunks can never pad into the same span, and never extend into an
    overlapping other-speaker region. Non-strict: the original earlier/later-only clamp (baseline)."""
    if strict:
        prev_other = max((s["end"] for s in raw if s["speaker"] != spk and s["end"] <= g_start),
                         default=None)
        next_other = min((s["start"] for s in raw if s["speaker"] != spk and s["start"] >= g_end),
                         default=None)
        if prev_other is not None:
            lo = max(lo, (prev_other + g_start) / 2.0)
        if next_other is not None:
            hi = min(hi, (g_end + next_other) / 2.0)
        for s in raw:
            if s["speaker"] != spk and _overlaps((g_start, g_end), (s["start"], s["end"])):
                lo, hi = max(lo, g_start), min(hi, g_end)
    else:
        for s in raw:
            if s["speaker"] == spk:
                continue
            if s["end"] <= g_start:
                lo = max(lo, min(s["end"], g_start))
            if s["start"] >= g_end:
                hi = min(hi, max(s["start"], g_end))
    return lo, hi


def _enforce_coverage(lo, hi, g_start, g_end, hard_max):
    """SPEECH-PRESERVATION INVARIANT (P0-A): clamping (padding / VAD speech / strict boundaries) may only
    trim the PADDING around a chunk — it must NEVER pull a bound inside the diarized speaker interval
    [g_start, g_end]. A quiet speaker whose speech is below VAD threshold otherwise gets clamped away and
    disappears. So the diarized interval is always fully covered; then we keep within the ASR input limit
    by trimming padding back toward the interval, never into it."""
    lo = min(lo, g_start)
    hi = max(hi, g_end)
    if hi - lo > hard_max:
        excess = (hi - lo) - hard_max
        cut = min(g_start - lo, excess)       # give back the leading pad first
        lo += cut
        excess -= cut
        hi -= min(hi - g_end, excess)         # then the trailing pad — never below g_end
    return lo, hi


def _covered(st, en, intervals):
    """Length of [st,en] covered by the union of `intervals` (each clipped to [st,en])."""
    clipped = sorted((max(st, a), min(en, b)) for a, b in intervals if b > st and a < en)
    total, cur = 0.0, None
    for a, b in clipped:
        if cur is None or a > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        total += cur[1] - cur[0]
    return total


def coverage_loss(diar_segments, chunks) -> float:
    """Invariant check (P0-A): seconds of diarized speaker audio NOT covered by any same-speaker chunk.
    0.0 means chunk construction dropped no detected speech. Any positive value is unexplained loss
    between the (exclusive) diarization intervals and the submitted chunks — surfaced as a warning."""
    by_spk: dict = {}
    for c in chunks:
        by_spk.setdefault(c.speaker, []).append((c.start, c.end))
    lost = 0.0
    for s in diar_segments:
        st, en = s["start"], s["end"]
        if en <= st:
            continue
        lost += max(0.0, (en - st) - _covered(st, en, by_spk.get(s["speaker"], [])))
    return round(lost, 2)


def _clamp_forbidden(lo, hi, g_start, g_end, forbidden):
    """R1.5: chunk PADDING must not extend a piece back into a confirmed-ring interval. Only trims the
    pad on each side (a ring ending at/before the interval, or starting at/after it) — never the
    diarized interval [g_start,g_end] itself (which is already ring-free after subtraction)."""
    for fs, fe in forbidden or []:
        if fe <= g_start and fe > lo:       # ring ends inside the LEADING pad
            lo = fe
        if fs >= g_end and fs < hi:         # ring starts inside the TRAILING pad
            hi = fs
    return lo, hi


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


# --- Playground-inspired variant (V2_CHUNK_MODE=playground / candidate C/D/E) ---
# The playground joined across slightly larger pauses, cut overlong continuous speech at the QUIETEST
# instant (not a fixed offset), clamped chunks to VAD-detected speech, and kept the Core limit at 28s.
# Default stays the spec chunker above; this is a selectable comparison and must not regress it.
PLAYGROUND_MERGE_GAP_S = 0.8
PLAYGROUND_MAX_S = 28.0


def _quietest_cut(waveform, sr, search_lo, search_hi, *, frame=0.02):
    """Time in [search_lo, search_hi] with the lowest short-time energy — the least disruptive place to
    split a long continuous-speech run. Falls back to search_hi (a fixed cut) when audio is unavailable."""
    if waveform is None or sr is None:
        return search_hi
    try:
        import numpy as np
        w = np.asarray(waveform, dtype="float32").reshape(-1)
    except Exception:
        return search_hi
    a, b = max(0, int(search_lo * sr)), min(len(w), int(search_hi * sr))
    step = max(1, int(frame * sr))
    if b - a < step:
        return search_hi
    best_t, best_e = search_hi, None
    for i in range(a, b, step):
        seg = w[i:i + step]
        if seg.size == 0:
            continue
        e = float(np.mean(seg * seg))
        if best_e is None or e < best_e:
            best_e, best_t = e, round(i / sr, 3)
    return best_t


def _presplit_quiet(segs, hard_max, waveform, sr):
    """Split any segment longer than hard_max at the quietest moment inside the last fifth of the allowed
    window, so no piece exceeds the Core input limit while cuts avoid landing mid-word."""
    out = []
    for st, en, spk in segs:
        cur = st
        while en - cur > hard_max:
            limit = cur + hard_max
            cut = _quietest_cut(waveform, sr, cur + hard_max * 0.8, limit)
            cut = min(max(cut, cur + hard_max * 0.5), limit)   # keep the piece within sane bounds
            out.append((cur, round(cut, 3), spk))
            cur = round(cut, 3)
        out.append((cur, en, spk))
    return out


def _clamp_to_speech(lo, hi, speech):
    """Pull chunk bounds in to the outermost VAD speech inside [lo,hi] so padding/gap-joining can't annex
    silence. No-op when VAD speech is unavailable, or when the chunk holds no detected speech (keep it)."""
    if not speech:
        return lo, hi
    inside = [(s, e) for s, e in speech if e > lo and s < hi]
    if not inside:
        return lo, hi
    return max(lo, min(s for s, _ in inside)), min(hi, max(e for _, e in inside))


def chunk_speakers_playground(diar_segments, duration, *, speech_segments=None, waveform=None, sr=None,
                              merge_gap=PLAYGROUND_MERGE_GAP_S, pad=PAD_S,
                              hard_max=PLAYGROUND_MAX_S, strict_boundaries=False,
                              forbidden=None) -> list[Chunk]:
    """Playground-inspired speaker-aware chunking. Same guarantees as chunk_speakers (speaker-pure, never
    merges across a different speaker, preserves timestamps + short utterances, flags overlap), but joins
    across larger pauses, cuts long speech at the quietest instant, limits chunks to detected speech, and
    caps at the 28s Core input limit. diar_segments: [{start,end,speaker}]."""
    raw = sorted((s for s in diar_segments if s["end"] > s["start"]),
                 key=lambda s: (s["start"], s["end"]))
    if not raw:
        return []
    pieces = _presplit_quiet([(s["start"], s["end"], s["speaker"]) for s in raw], hard_max, waveform, sr)

    groups: list[list[tuple[float, float, str]]] = []
    for st, en, spk in pieces:
        if groups:
            g = groups[-1]
            if spk == g[0][2] and (st - g[-1][1]) <= merge_gap and (en - g[0][0]) <= hard_max:
                g.append((st, en, spk))
                continue
        groups.append([(st, en, spk)])

    chunks: list[Chunk] = []
    for idx, g in enumerate(groups):
        spk = g[0][2]
        g_start, g_end = g[0][0], g[-1][1]
        lo = max(0.0, g_start - pad)
        hi = min(duration or g_end, g_end + pad)
        lo, hi = _clamp_padding(lo, hi, g_start, g_end, spk, raw, strict_boundaries)
        lo, hi = _clamp_to_speech(lo, hi, speech_segments)   # trim PADDING onto detected speech...
        lo, hi = _enforce_coverage(lo, hi, g_start, g_end, hard_max)  # ...but never the speaker interval
        lo, hi = _clamp_forbidden(lo, hi, g_start, g_end, forbidden)  # R1.5: pad can't re-enter a ring
        has_ov = any(s["speaker"] != spk and _overlaps((g_start, g_end), (s["start"], s["end"]))
                     for s in raw)
        chunks.append(Chunk(chunk_id=f"chunk_{idx:03d}", speaker=spk,
                            start=round(lo, 3), end=round(hi, 3),
                            source_intervals=[(round(a, 3), round(b, 3)) for a, b, _ in g],
                            has_overlap=has_ov))
    return chunks


def _dist(durations):
    """Compact duration distribution for a chunk-count diagnostic."""
    n = len(durations)
    if not n:
        return {"n": 0}
    s = sorted(durations)
    under = lambda x: sum(1 for d in s if d < x)
    return {"n": n, "total_s": round(sum(s), 1), "min": round(s[0], 2), "max": round(s[-1], 2),
            "mean": round(sum(s) / n, 2), "median": round(s[n // 2], 2),
            "under_1_5s": under(1.5), "under_1_5s_pct": round(100 * under(1.5) / n),
            "under_0_5s": under(0.5), "ge_10s": sum(1 for d in s if d >= 10)}


def chunk_stage_report(diar_segments, duration, *, speech_segments=None, waveform=None, sr=None,
                       mode="playground") -> dict:
    """M4: STAGE-BY-STAGE chunk counts + duration distributions, so fragmentation can be traced to its
    source on the known comparison recording rather than guessed. Pure (no GPU) given diar segments +
    optional VAD intervals/waveform. Stages:
      raw            — diarization segments as given (+ #speakers, #speaker-change boundaries)
      presplit       — after cutting >hard_max runs (quiet-cut for playground, fixed for v2)
      grouped        — after same-speaker small-gap merging (pre-padding)
      final          — realized chunks from the selected chunker
    Also reports speaker-label churn (adjacent same-vs-different) — a prime fragmentation driver when
    diarization is unstable. Does NOT merge across speakers or alter timestamps."""
    raw = sorted((s for s in diar_segments if s["end"] > s["start"]), key=lambda s: (s["start"], s["end"]))
    speakers = sorted({s["speaker"] for s in raw})
    changes = sum(1 for a, b in zip(raw, raw[1:]) if a["speaker"] != b["speaker"])
    rep = {"mode": mode, "speakers": len(speakers),
           "speaker_change_boundaries": changes, "duration_s": round(duration or 0, 1),
           "raw": _dist([s["end"] - s["start"] for s in raw])}
    if mode == "playground":
        pieces = _presplit_quiet([(s["start"], s["end"], s["speaker"]) for s in raw],
                                 PLAYGROUND_MAX_S, waveform, sr)
        gap, cap = PLAYGROUND_MERGE_GAP_S, PLAYGROUND_MAX_S
    else:
        pieces = _presplit(raw, PREF_MAX_S)
        pieces = [(st, en, spk) for st, en, spk in pieces]
        gap, cap = MERGE_GAP_S, PREF_MAX_S
    rep["presplit"] = _dist([en - st for st, en, _ in pieces])
    # same-speaker small-gap grouping (shared shape with both chunkers)
    groups: list[list] = []
    for st, en, spk in pieces:
        if groups and spk == groups[-1][0][2] and (st - groups[-1][-1][1]) <= gap \
                and (en - groups[-1][0][0]) <= cap:
            groups[-1].append((st, en, spk))
        else:
            groups.append([(st, en, spk)])
    rep["grouped"] = _dist([g[-1][1] - g[0][0] for g in groups])
    chunks = (chunk_speakers_playground(diar_segments, duration, speech_segments=speech_segments,
                                        waveform=waveform, sr=sr) if mode == "playground"
              else chunk_speakers(diar_segments, duration))
    rep["final"] = _dist([c.duration for c in chunks])
    return rep


def chunk_speakers(diar_segments, duration, *, merge_gap=MERGE_GAP_S, pad=PAD_S,
                   pref_max=PREF_MAX_S, hard_max=MAX_S, strict_boundaries=False,
                   pause_aware=False, waveform=None, sr=None, forbidden=None) -> list[Chunk]:
    """diar_segments: [{start,end,speaker}] (pyannote). Returns chronological Chunks,
    each speaker-pure and <= pref_max long. Overlap vs other speakers is flagged.

    strict_boundaries (P0-A): also clamp padding against OTHER-speaker regions that overlap the group's
    span — so when fed exclusive (non-overlapping) diarization, grouping/padding can never reintroduce
    another speaker's audio into a chunk (no interval transcribed under two speaker IDs).
    pause_aware (P0-D): pre-split over-long runs at the quietest instant (reuses _presplit_quiet) instead
    of a fixed boundary, so cuts avoid landing mid-word. Requires waveform+sr; falls back to fixed cut."""
    raw = sorted((s for s in diar_segments if s["end"] > s["start"]),
                 key=lambda s: (s["start"], s["end"]))
    if not raw:
        return []
    pieces = (_presplit_quiet([(s["start"], s["end"], s["speaker"]) for s in raw], pref_max, waveform, sr)
              if pause_aware else _presplit(raw, pref_max))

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
        lo, hi = _clamp_padding(lo, hi, g_start, g_end, spk, raw, strict_boundaries)
        lo, hi = _enforce_coverage(lo, hi, g_start, g_end, hard_max)  # never trim the speaker interval
        lo, hi = _clamp_forbidden(lo, hi, g_start, g_end, forbidden)  # R1.5: pad can't re-enter a ring
        has_ov = any(s["speaker"] != spk and _overlaps((g_start, g_end), (s["start"], s["end"]))
                     for s in raw)
        chunks.append(Chunk(chunk_id=f"chunk_{idx:03d}", speaker=spk,
                            start=round(lo, 3), end=round(hi, 3),
                            source_intervals=[(round(a, 3), round(b, 3)) for a, b, _ in g],
                            has_overlap=has_ov))
    return chunks
