"""M4 — stage-by-stage chunk diagnostics on a known recording's SAVED diarization, so fragmentation is
traced without re-running the GPU each time. Box dumps the recording's diar segments (+ optional VAD
intervals) once; this runs purely on CPU.

    # diar.json: {"duration": 1234.5,
    #             "segments": [{"start","end","speaker"}, ...],
    #             "speech_intervals": [[s,e], ...]}        # optional (seconds)
    python -m benchmarks.chunk_diag --data diar.json              # both modes
    python -m benchmarks.chunk_diag --data diar.json --mode playground

Prints a per-stage count + duration distribution for playground AND speaker_v2 so the two can be compared
on the SAME diarization. Waveform-dependent quiet-cutting degrades to fixed cuts when no audio is supplied
(counts stay representative; exact cut points need the audio on Box)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["playground", "speaker_v2", "both"], default="both")
    args = ap.parse_args()

    from backend.pipeline.speaker_chunker import chunk_stage_report
    d = json.loads(Path(args.data).read_text())
    segs, dur = d.get("segments") or [], d.get("duration") or 0
    speech = [tuple(x) for x in (d.get("speech_intervals") or [])] or None
    modes = ["playground", "speaker_v2"] if args.mode == "both" else [args.mode]
    out = {}
    for m in modes:
        rep = chunk_stage_report(segs, dur, speech_segments=speech, mode=m)
        out[m] = rep
        print(f"\n=== {m} ===", flush=True)
        print(f"  speakers={rep['speakers']} change_boundaries={rep['speaker_change_boundaries']} "
              f"duration={rep['duration_s']}s", flush=True)
        for stage in ("raw", "presplit", "grouped", "final"):
            s = rep[stage]
            print(f"  {stage:9} n={s.get('n')} mean={s.get('mean')} median={s.get('median')} "
                  f"<1.5s={s.get('under_1_5s')} ({s.get('under_1_5s_pct')}%) >=10s={s.get('ge_10s')}",
                  flush=True)
    Path("chunk_diag_out.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("\nwrote chunk_diag_out.json", flush=True)


if __name__ == "__main__":
    main()
