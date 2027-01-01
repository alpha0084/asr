"""R3: duplicate-speech reconciliation (behind V2_DEDUPE_OVERLAP_TURNS, default off; NOT releasable).

Overlapping speaker spans can be transcribed twice. Drop the SHORTER turn only when ALL of Box's
conditions hold, so genuine repeated phrases, backchannels and true simultaneous speech are preserved:
  1. >= OVERLAP_MIN of the short turn overlaps ONE longer turn of the OTHER speaker;
  2. >= WORD_MIN of the short turn's words occur IN ORDER in that longer turn;
  3. the exclusive speaker track gives >= EXCL_MIN of the short turn's span to the other speaker;
  (turns under V2_DEDUPE_MIN_WORDS words are always kept: a short reply can be genuine)
  4. an INDEPENDENT voice comparison does NOT favour the short turn's OWN label by > VOICE_MAX_COS.
Turns shorter than MIN_DUR_S are not voice-tested → kept. Ownership uncertain / voice evidence missing
→ keep both (never drop). Never uses global exclusive diarization. Pure; records rejection reasons.

The voice evidence (condition 4) is a per-turn cosine margin from the diarization model's embeddings —
INDEPENDENT of condition 3's exclusive track. It is produced on the GPU box; when unavailable here,
NOTHING is dropped and the caller reports the blocker.
"""
from __future__ import annotations

from ... import config


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _unmatched(short_words, long_words):
    """The short_words that do NOT appear, in order, within long_words (greedy subsequence match)."""
    j, missing = 0, []
    for w in short_words:
        try:
            j = long_words.index(w, j) + 1
        except ValueError:
            missing.append(w)
    return missing


def _word_order_ratio(short_words, long_words):
    """Fraction of short_words that appear IN ORDER within long_words (a subsequence match)."""
    if not short_words:
        return 0.0
    return 1.0 - len(_unmatched(short_words, long_words)) / len(short_words)


def _best_stretch(short_words, long_words):
    """(ratio, stretch): _word_order_ratio inside the best single stretch of the longer turn (half as long again as the short
    one). A long turn contains most common words somewhere; only a compact repeat is the same speech."""
    span = len(short_words) + max(1, len(short_words) // 2)
    stretches = [long_words[k:k + span] for k in range(max(1, len(long_words) - len(short_words) + 1))]
    return max(((_word_order_ratio(short_words, s), s) for s in stretches), key=lambda r: r[0])


# Words whose loss changes the meaning. A turn holding one that the kept turn lacks is never dropped.
_NEGATION = frozenset(
    "no not never none nothing cannot can't don't doesn't didn't won't isn't aren't wasn't wouldn't shouldn't "
    "nahi nahin \u0928\u0939\u0940\u0902 \u0928\u0939\u0940 \u0928\u093e \u092e\u0924 "                    # Hindi
    "\u0d07\u0d32\u0d4d\u0d32 \u0d05\u0d32\u0d4d\u0d32 \u0d35\u0d47\u0d23\u0d4d\u0d1f "                   # Malayalam
    "\u0b87\u0bb2\u0bcd\u0bb2 \u0b87\u0bb2\u0bcd\u0bb2\u0bc8 \u0bb5\u0bc7\u0ba3\u0bcd\u0b9f\u0bbe\u0bae\u0bcd "  # Tamil
    "\u09a8\u09be \u09a8\u09c7\u0987"                                                          # Bengali
    .split())


def _meaning_lost(short_words, stretch):
    """True when the shorter turn has a negation or a number that the matching phrase does not repeat."""
    return any(w in _NEGATION or any(c.isdigit() for c in w) for w in _unmatched(short_words, stretch))


def _words(text):
    """Words without surrounding punctuation or case, so 'Okay,' and 'okay' compare equal."""
    return [w for w in (x.strip(".,?!\"'\u0964").lower() for x in (text or "").split()) if w]


def _excl_other_fraction(turn, exclusive, other_speaker):
    s0, s1 = turn["start"], turn["end"]
    dur = s1 - s0
    if dur <= 0 or not exclusive:
        return 0.0
    cov = sum(_overlap(s0, s1, seg["start"], seg["end"])
              for seg in exclusive if seg["speaker"] == other_speaker)
    return cov / dur


def _cosine(a, b):
    import math
    if len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    c = dot / (na * nb) if na > 1e-6 and nb > 1e-6 else None      # empty voiceprint → no evidence
    return c if c is not None and math.isfinite(c) else None


def make_voice_margin(embed_turn, centroids):
    """P1: build the INDEPENDENT voice_favor_own(turn) -> cosine margin by which the turn's voiceprint
    favours its OWN assigned speaker over the best OTHER speaker. `embed_turn(turn)` embeds the turn's
    audio with the ALREADY-LOADED diarization voice model (box/GPU — no new model); `centroids` maps
    speaker label -> voiceprint (pyannote's per-speaker embedding we currently discard). Returns None for
    a turn when its own or the comparison centroid is missing, or the embedding fails → caller keeps it
    (uncertain). Overlap makes attribution less reliable, so the caller also gates on min-duration."""
    def margin(turn):
        own = centroids.get(turn.get("speaker"))
        others = [v for k, v in centroids.items() if k != turn.get("speaker")]
        if own is None or not others:
            return None
        try:
            emb = embed_turn(turn)
        except Exception:
            return None
        if emb is None:
            return None
        own_sim, other_sims = _cosine(emb, own), [_cosine(emb, o) for o in others]
        if own_sim is None or any(o is None for o in other_sims):
            return None                                 # invalid evidence → uncertain → keep
        return own_sim - max(other_sims)
    return margin


def reconcile_duplicates(turns, exclusive_segments=None, voice_favor_own=None, kept_log=None):
    """Return (kept_turns, dropped). voice_favor_own(turn) -> cosine margin by which the turn favours its
    OWN speaker label, or None when the embedding is unavailable. A turn is dropped only if all four
    conditions hold; when the voice margin is None (unavailable) nothing is dropped (preserve). A repeat in words
    that is kept for another reason is appended to `kept_log` (a list), with the reason; it changes no decision."""
    def kept_because(i, s, why, reasons):
        if kept_log is not None:
            kept_log.append({"index": i, "speaker": s["speaker"], "start": s["start"], "end": s["end"], **reasons, "kept": why})

    ov_min = config.V2_DEDUPE_OVERLAP_MIN
    wd_min = config.V2_DEDUPE_WORD_MIN
    ex_min = config.V2_DEDUPE_EXCL_MIN
    v_max = config.V2_DEDUPE_VOICE_MAX_COS
    min_dur = config.V2_DEDUPE_MIN_DUR_S
    drop_ids, dropped = set(), []
    order = sorted(range(len(turns)), key=lambda k: turns[k]["start"] - turns[k]["end"])   # longest first
    for i in order:
        s = turns[i]
        sd = s["end"] - s["start"]
        s_words = _words(s.get("text"))
        if sd < min_dur or len(s_words) < config.V2_DEDUPE_MIN_WORDS:   # voice-test floor / short reply → keep
            continue
        for j, l in enumerate(turns):
            if i == j or j in drop_ids or l["speaker"] == s["speaker"] or (l["end"] - l["start"]) <= sd:
                continue                                  # l must be a KEPT, LONGER, OTHER-speaker turn
            reasons = {"owner": l["speaker"]}
            c1 = _overlap(s["start"], s["end"], l["start"], l["end"]) / sd if sd else 0.0
            reasons["overlap_frac"] = round(c1, 3)
            if c1 < ov_min:
                continue
            c2, stretch = _best_stretch(s_words, _words(l.get("text")))
            reasons["word_order_frac"] = round(c2, 3)
            if c2 < wd_min:
                continue
            if _meaning_lost(s_words, stretch):   # "...sir? No." is an answer, not a repeat
                kept_because(i, s, "meaning", reasons)
                continue
            c3 = _excl_other_fraction(s, exclusive_segments, l["speaker"])
            reasons["excl_other_frac"] = round(c3, 3)
            if c3 < ex_min:
                kept_because(i, s, "speaker_track_favours_own", reasons)
                continue
            margin = voice_favor_own(s) if voice_favor_own is not None else None
            reasons["voice_favor_own"] = (None if margin is None else round(margin, 3))
            if margin is None:                            # INDEPENDENT voice evidence missing → keep
                kept_because(i, s, "voice_evidence_unavailable", reasons)
                continue
            if margin > v_max:                            # voice favours its OWN label → genuine → keep
                kept_because(i, s, "voice_favours_own", reasons)
                continue
            drop_ids.add(i)                               # all four conditions hold → drop the duplicate
            dropped.append({"index": i, "speaker": s["speaker"], "start": s["start"],
                            "end": s["end"], **reasons})
            break
    dropped.sort(key=lambda d: d["index"])
    kept = [t for k, t in enumerate(turns) if k not in drop_ids]
    return kept, dropped


def without_dropped(segments, dropped):
    """Speaker segments minus the spans of the dropped turns, for the dropped turn's speaker only."""
    out = []
    for g in segments:
        parts = [(g["start"], g["end"])]
        for d in dropped:
            if d["speaker"] != g["speaker"]:
                continue
            parts = [p for a, b in parts for p in ((a, min(b, d["start"])), (max(a, d["end"]), b)) if p[1] > p[0]]
        out += [{**g, "start": a, "end": b} for a, b in parts]
    return out
