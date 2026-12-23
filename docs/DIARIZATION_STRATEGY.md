# DIARIZATION_STRATEGY

- **Model:** `pyannote/speaker-diarization-community-1` (already in V1; CC-BY-4.0; pin `3533c8cf…`). V2 reuses the working V1 call via `engines/speaker/diarization.py`.
- **Mono reality:** all calls are mono → diarization tells WHO spoke WHEN; it does **not** separate overlapping voices. Overlap is detected and flagged (`overlapping_speech`), never treated as source separation (spec §12). Overlapping audio isn't transcribed twice.
- **Diarize-first:** V2 diarizes before ASR so each ASR chunk is speaker-pure (Indic Core is single-speaker). `speaker_chunker` merges same-speaker turns (≤0.4s gap), never across speakers, caps at ≤25s (pre-splits longer regions), clamps padding so it can't pull in a neighbour, preserves short utterances + original timestamps.
- **Roles ≠ identities:** acoustic IDs (`SPEAKER_00…`) are mapped to Agent/Customer/IVR/OTHER/UNKNOWN **once per call** by `role_resolver` (one LLM call), never per-sentence. First speaker is not assumed to be the agent; UNKNOWN when evidence is thin.
- **Timestamps:** Core has none → `timestamp_source="audio_chunk"` (chunk bounds), never invented. Whisper provides word timestamps.
- **Open:** evaluate pyannote `community-1` device (CPU default in V1 → consider CUDA for latency); exclusive-diarization output for cleaner ASR alignment (Phase 4 validation).
