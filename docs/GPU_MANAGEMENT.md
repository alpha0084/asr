# GPU_MANAGEMENT

- **Hardware (box):** 1× RTX 5090, 32,607 MiB; ~16 GB free with V1 + Ollama (qwen2.5:7b, 5.6 GB) loaded. Driver 610.88 / CUDA 13.3. torch 2.8.0+cu128. **No container memory isolation** — V2 shares the one GPU with production (spec §6).
- **Protection:** `infrastructure/gpu_scheduler.gpu_slot` serializes V2 inference through one lock and waits (bounded) until `est + V2_GPU_RESERVE_MB` (default 2000) is free, so V2 can't starve the live pipeline. Falls open if nvidia-smi is unavailable.
- **Residency:** `infrastructure/model_manager` keeps ≤`V2_MAX_RESIDENT_ENGINES` (default 2) ASR engines loaded, LRU-evicting via the registry. Benchmarks run engines strictly sequentially (load→run→unload+evict).
- **Measured footprints (smoke):** Whisper turbo ~2.0 GB, Core ~2.4 GB (PyTorch), both load in 3.7 s / 6.8 s. Whisper (CTranslate2) VRAM isn't visible to torch → measured via nvidia-smi delta, labeled a **load footprint**, not a peak.
- **CUDA libs:** faster-whisper dlopens `libcublas.so.12`/`libcudnn` by bare name → `LD_LIBRARY_PATH` baked in `Dockerfile.v2` to the torch nvidia wheel dirs (else Whisper crashes). No silent cuda→CPU fallback — a cuda load failure marks the engine unavailable.
- **Open (needs measurement):** true peak VRAM under concurrent prod load; whether Core+Whisper+pyannote+LID+2×Ollama co-reside under 32 GB during a full run; pyannote on CUDA vs CPU.
