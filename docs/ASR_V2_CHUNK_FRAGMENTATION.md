# M4 — chunk fragmentation investigation (179 vs 207 vs 32)

Box observed the playground-inspired chunker produce **179 chunks** on the known comparison recording vs
deployed V2's **207**, with **61% still under 1.5 s** — while the playground produced **32**. This note
records where the fragmentation comes from and how to measure it per stage. **It does not blindly raise
merge thresholds or merge across speakers** — those preserve correctness and attribution.

## The playground's 32 is not an apples-to-apples target
The playground ran its **own speaker mode fixed at 2 speakers**; on this call V2's diarization found **3**,
and the audio has up to ~24% overlap. Fewer speakers ⇒ far fewer speaker-change boundaries ⇒ fewer forced
cuts. So part of the gap is a **diarization/speaker-count difference, not a chunker bug** — chasing 32 by
merging across speakers would corrupt attribution (explicitly disallowed).

## Where fragmentation originates (candidate sources, in cut order)
1. **Raw diarization granularity** — many short turns ⇒ many pieces before the chunker sees them.
2. **Speaker changes / label instability** — every `S0→S1` boundary is a hard cut (never merged across).
   Unstable labels (the same voice flipping `S1↔S2`) multiply boundaries; this is a diarization quality
   issue, addressed upstream (refine_speakers), not by cross-speaker merging.
3. **VAD intersection** — clamping to detected speech can shrink a chunk but does not itself split one.
4. **Pause handling** — same-speaker gaps **> 0.8 s** are NOT joined, so natural call pauses fragment a
   single speaker's turn into several chunks. This is the main *tunable* source.
5. **Same-speaker merging cap** — grouping stops at the 28 s Core limit; long turns legitimately split.
6. **Overlap boundaries** — overlapped regions flag but don't merge.

Sub-1.5 s chunks come predominantly from (1)+(2): short diarization turns and frequent speaker changes,
which the chunker must honour.

## Measure it per stage (no repeated GPU)
`chunk_stage_report()` (backend/pipeline/speaker_chunker.py) reports counts + duration distributions at
**raw → presplit → grouped → final** for both modes, plus speaker count and change-boundary count. Box:

```bash
# dump the recording's diarization once (segments + duration + optional VAD speech_intervals) to diar.json
python -m benchmarks.chunk_diag --data diar.json        # prints playground AND speaker_v2 side by side
```

Read the stage where `n` jumps and where `under_1_5s_pct` is set: if it's already high at **raw**, the
driver is diarization (sources 1–2); if it only grows at **presplit/grouped**, it's pause/cap handling
(4–5). This tells us whether the fix belongs in diarization/speaker-refinement or in chunk pause handling —
before changing any threshold.

## What was NOT changed
No merge threshold was increased, no cross-speaker merge was introduced, timestamps/short-utterance
preservation/speaker attribution are unchanged. Any threshold change will follow the per-stage evidence
from the real recording, not a guess.
