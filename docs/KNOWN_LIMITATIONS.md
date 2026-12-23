# KNOWN_LIMITATIONS

**Validation**
- V2 is code-complete + unit-tested (router, chunker, quality validator) but **not yet GPU-run end-to-end**. Phase-8 validation (dev run → benchmark → shadow) must produce real numbers before any rollout. Code review ≠ accuracy proof.

**Models**
- Indic Core/Flex emit **no timestamps** → chunk-boundary timing only. Core transcribes code-switched English into Malayalam script (not Latin). Flex `mode` support unvalidated here.
- SpeechBrain LID telephony/8 kHz accuracy unverified (≈6.7% on clean VoxLingua107 dev — not our audio).
- Whisper turbo cannot translate; large-v3 can. Whisper language auto-detect can misfire (Malayalam→Punjabi) — the quality validator catches wrong-script and retries, but detection itself stays imperfect.
- IndicTrans2 isolated in a tf-4.38.2 sidecar (hard conflict with Core tf5); not default; known "sir"→"ZAR"/number errors to measure.

**Data / eval**
- 52/56 calls have Malayalam references (native WER/CER possible for those); references are imperfect (CER spread 9-112% → some incomplete/mismatched). The 56 calls are a **dev set** (used in earlier eval) — not a held-out test set.
- Critical-entity accuracy not computed (no entity reference annotations).

**Infra**
- Single shared GPU, no container memory isolation; `gpu_slot` serializes + VRAM-gates but can't guarantee prod is never slowed under load — measure under real concurrency.
- VRAM figure is a load footprint (nvidia-smi delta), not a true peak.
- Weight downloads can saturate the shared cloudflared uplink (took the tunnel down once) — throttle + off-peak.
- V1-vs-V2 end-to-end bench needs a DB for V1; `--v2-only` otherwise.

**Deferred**
- Ingest SSRF/timeout/size hardening (spec §7). ModelManager VRAM budget is advisory. Role resolver / translation accuracy unbenchmarked. Arabic path (Whisper large-v3) untested.
