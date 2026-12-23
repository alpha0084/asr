"""Translation abstraction — ASR-independent, pluggable, benchmark-selectable.

Phase 2 keeps the existing Ollama Qwen translator as the default (Option B) so the ASR
improvement is measured in isolation. IndicTrans2 and Whisper-direct-translate are
registered as alternative engines for the Phase-5 translation benchmark; the final
engine is chosen by results, not assumption. Native transcript is always the canonical
output — translation never overwrites it.
"""
