"""Central config — loads .env and exposes settings + paths."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- Secrets / models ---
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()

# Diarization model (gated on HuggingFace — accept its license once, see README).
# community-1 is the native model for pyannote.audio 4.x (self-contained).
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

# ASR backend: "mlx" = Apple GPU (fast), "cuda" = NVIDIA GPU (fast), "faster" = CPU.
# mlx/cuda both fall back to CPU faster-whisper if their accelerator is unavailable.
ASR_BACKEND = os.getenv("ASR_BACKEND", "mlx").strip()

# faster-whisper model replicas, i.e. how many transcribe() calls run truly in parallel across
# worker threads (they share one WhisperModel). Keep 1 on a single GPU: benchmarked on the RTX 5090
# (8–16 calls, large-v3-turbo fp16) 2 replicas were ~45% SLOWER, and one replica already runs ~40x
# realtime — transcription isn't the pipeline bottleneck.
WHISPER_NUM_WORKERS = int(os.getenv("WHISPER_NUM_WORKERS", "1"))

# pyannote uses torch and CAN use MPS; CPU is the reliable default. Override
# with DIARIZE_DEVICE=mps to use Metal.
DIARIZE_DEVICE = os.getenv("DIARIZE_DEVICE", "cpu").strip()

# Speaker separation strategy:
#   "hybrid"   -> acoustic word-level turns (pyannote) PLUS one global LLM call to
#                 name the two clusters Agent/Customer. Clean turn grouping without
#                 per-line wobble, and roles populated. Recommended default.
#   "llm"      -> split the transcript into sentences (word-timestamp anchored) and
#                 label each line agent/customer with the LLM. Finest splits but the
#                 per-line labels can wobble on garbled/small-talk audio.
#   "acoustic" -> pyannote + word-level overlap only; generic Speaker 1/2, no roles.
# hybrid/llm fall back to acoustic automatically if the LLM step errors.
SPEAKER_MODE = os.getenv("SPEAKER_MODE", "hybrid").strip().lower()

# LLM speaker mode: also break an utterance when the silence gap between two
# consecutive words exceeds this many seconds — not just at sentence punctuation.
# This splits run-on ASR output (common on 8kHz mono) at natural turn pauses so
# different speakers stop merging. Lower = more splits (0.4–0.8 is sensible).
SPEAKER_PAUSE_GAP = float(os.getenv("SPEAKER_PAUSE_GAP", "0.6"))

# --- Audio cleanup (pre-ASR) ---
# Runs an ffmpeg filter chain before resampling to help Whisper on noisy/quiet
# phone audio. Default chain: drop sub-100Hz rumble, FFT denoise, then dynamic
# loudness-normalise so quiet speech is audible. Override the chain via
# AUDIO_CLEANUP_FILTERS; disable entirely with AUDIO_CLEANUP=false.
AUDIO_CLEANUP = os.getenv("AUDIO_CLEANUP", "true").strip().lower() in {"1", "true", "yes", "on"}
AUDIO_CLEANUP_FILTERS = os.getenv(
    "AUDIO_CLEANUP_FILTERS",
    "highpass=f=100,afftdn=nf=-25,dynaudnorm=f=200:g=15",
).strip()

# --- Public API ---
# Third parties must send this in the `X-API-Key` header. Set in .env.
API_KEY = os.getenv("API_KEY", "").strip()

# --- Admin portal ---
# First admin seeded on boot from ADMIN_EMAIL + ADMIN_PASSWORD (if no admins exist
# yet). After that, admins are managed in the DB (admin_users table) and more can be
# added from the portal — the portal supports multiple email/password logins.
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@asr.local").strip().lower()

# --- Admin session cookie hardening (S4). Secure defaults; set ADMIN_COOKIE_SECURE=1 in any
# HTTPS deployment (the production tunnel). Kept default-off so plain-HTTP box access still works;
# SameSite=strict blunts CSRF on its own and the double-submit CSRF token (S3) is always enforced.
ADMIN_COOKIE_SECURE = os.getenv("ADMIN_COOKIE_SECURE", "0").lower() in ("1", "true", "yes")
ADMIN_COOKIE_SAMESITE = os.getenv("ADMIN_COOKIE_SAMESITE", "strict").strip().lower()
# Minimum admin password length enforced on create/seed (S4 password policy).
ADMIN_PASSWORD_MIN_LEN = int(os.getenv("ADMIN_PASSWORD_MIN_LEN", "10"))

# --- Global webhook default (admin can still change it live; the live value is
# persisted in the DB. These .env values are the fallback default so the webhook
# stays configured even if settings are ever reset). ---
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
WEBHOOK_ENABLED = os.getenv("WEBHOOK_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}

# --- Database (dedicated PostgreSQL instance, isolated from production) ---
# Loopback-only Postgres on port 5433 (see data/pgdata). Every transcribe/
# summarize/analyze run is stored as a versioned row with the params used, plus
# normalized turns/scorecard tables for SQL analytics + accuracy verification.
DATABASE_URL = os.getenv("DATABASE_URL", "host=127.0.0.1 port=5433 dbname=asr user=asr_admin")

# Worker pool: how many recordings to process in parallel. The queue is durable
# (Postgres), so workers on other machines can pull from the same DB later — just
# point them at the same DATABASE_URL. Sized to GPU capacity; raise as GPUs are added.
# This is the BOOT default; the live value is set from the DB (settings.worker_concurrency)
# and can be changed at runtime from the admin panel (jobs.set_concurrency).
WORKER_CONCURRENCY = int(os.getenv("WORKER_CONCURRENCY", "3"))

# No-speech gate: a cheap VAD pass (Silero, bundled with faster-whisper) runs before the GPU
# pipeline; a recording with less than MIN_SPEECH_SECONDS of detected speech OR fewer than
# MIN_SPEECH_SEGMENTS speech regions is skipped — no Whisper / pyannote / LLM — and reported as
# no-speech. Kills wasted transcription of dead-air / voicemail / hold-music calls. Threshold is
# deliberately low so a genuine 2-second "hello?" still transcribes.
VAD_GATE_ENABLED = os.getenv("VAD_GATE_ENABLED", "true").lower() not in ("0", "false", "no")
MIN_SPEECH_SECONDS = float(os.getenv("MIN_SPEECH_SECONDS", "2.0"))
MIN_SPEECH_SEGMENTS = int(os.getenv("MIN_SPEECH_SEGMENTS", "1"))

# Per-worker resource estimates for the admin concurrency headroom check. The Whisper /
# pyannote models are loaded ONCE and shared across worker threads, so a worker's marginal
# cost is the per-inference activation (not a full model copy) plus its audio buffers —
# hence the modest per-worker figures. Conservative defaults; override via env if profiling
# says otherwise. RESERVE keeps VRAM/RAM free for the co-located production stack + safety.
WORKER_VRAM_MB = int(os.getenv("WORKER_VRAM_MB", "2200"))      # est. VRAM per concurrent job
WORKER_RAM_GB = float(os.getenv("WORKER_RAM_GB", "1.5"))       # est. system RAM per concurrent job
VRAM_RESERVE_MB = int(os.getenv("VRAM_RESERVE_MB", "3000"))    # keep free for prod + headroom
RAM_RESERVE_GB = float(os.getenv("RAM_RESERVE_GB", "2"))       # keep free for the OS + prod
MAX_WORKER_CONCURRENCY = int(os.getenv("MAX_WORKER_CONCURRENCY", "12"))  # absolute hard cap (V1)
# V2-ONLY hard worker ceiling. V2 degrades/loses text above a low concurrency, so while V2 is active NO
# path (startup baseline, DB-persisted settings, manual resize, autoscaler) may exceed this. Default 1
# (conservative) until the Box establishes the safe value; env-tunable. V1 is unaffected.
V2_WORKER_CEILING = int(os.getenv("V2_WORKER_CONCURRENCY", "1"))
# V2 must not activate if the PRIMARY Indic engine (Core) isn't ready (missing/invalid/unusable model) —
# otherwise it would silently transcribe Malayalam with Whisper. Default: require readiness; set
# V2_PRIMARY_FULL_READINESS=1 to also load the weights at startup (catches init failures up front).
V2_REQUIRE_PRIMARY = os.getenv("V2_REQUIRE_PRIMARY", "true").strip().lower() in {"1", "true", "yes", "on"}
V2_PRIMARY_FULL_READINESS = os.getenv("V2_PRIMARY_FULL_READINESS", "false").strip().lower() in {"1", "true", "yes", "on"}
# F2: when the resolved translator needs an external service (Arm E = IndicTrans2 sidecar), V2 must NOT
# start claiming jobs until that service reports ready — otherwise Arm E would silently route every turn to
# the Qwen fallback. Fail-closed at startup, mirroring the primary-engine gate. Bounded wait for warm-up.
V2_REQUIRE_TRANSLATION_SERVICE = os.getenv(
    "V2_REQUIRE_TRANSLATION_SERVICE", "true").strip().lower() in {"1", "true", "yes", "on"}
V2_TRANSLATION_SERVICE_WAIT_S = float(os.getenv("V2_TRANSLATION_SERVICE_WAIT_S", "180"))
# F4/G1: IndicTrans2 runs in the sidecar but shares the physical GPU; the translate stage must reserve for
# ITS inference, not Qwen's. G1 — Box MEASURED on the GPU (44-min call, 958 turns, batch≤8): resident model
# 2,614 MB + incremental peak 6,180 MB ≈ 8,800 MB total. The incremental admission estimate is raised from
# 4,500 to Box's recommended 7,000 MB; the 2,000 MB reserve is preserved by gpu_slot. Still configurable.
V2_INDICTRANS2_VRAM_MB = int(os.getenv("V2_INDICTRANS2_VRAM_MB", "7000"))
# D2 recovery: a V2 summary/scorecard GPU-admission REFUSAL (sidecar busy/unavailable past the admission
# wait) is TEMPORARY — the stage is bounded-requeued (persisted, with backoff) this many times before it
# becomes an explicit error, so it auto-recovers when the GPU frees without a tight loop or an infinite one.
# Separate from execution-failure handling (those still error at once). Generous: spans a long outage.
V2_STAGE_GPU_MAX_RETRIES = int(os.getenv("V2_STAGE_GPU_MAX_RETRIES", "60"))

# --- Playground-comparison candidate configs (PLAYGROUND_VS_V2_RCA, controlled eval). Three independent
# dimensions, each default = the DEPLOYED behaviour so production is unchanged until real-audio validation.
#   LID backend:  "speechbrain" (deployed) | "core" (Core's own identify, playground's detector)
#   chunk mode:   "speaker_v2"  (deployed) | "playground" (playground-inspired merge rules)
#   translator:   "qwen"        (deployed) | "indictrans2" (dedicated MT, loaded only if available)
V2_LID_BACKEND = os.getenv("V2_LID_BACKEND", "speechbrain").strip().lower()
V2_CHUNK_MODE = os.getenv("V2_CHUNK_MODE", "speaker_v2").strip().lower()
V2_TRANSLATOR = os.getenv("V2_TRANSLATOR", "qwen").strip().lower()
# A named candidate (A-E) OVERRIDES the three above for a benchmark arm; empty = use them as-is (deployed).
V2_CANDIDATE = os.getenv("V2_CANDIDATE", "").strip().upper()
_CANDIDATE_MAP = {
    "A": ("speaker_v2", "speechbrain", "qwen"),         # deployed-equivalent
    "B": ("speaker_v2", "core", "qwen"),
    "C": ("playground", "speechbrain", "qwen"),
    "D": ("playground", "core", "qwen"),
    "E": ("playground", "core", "indictrans2"),
}


def candidate_config() -> dict:
    """Resolve the effective (chunk_mode, lid_backend, translator). A named V2_CANDIDATE wins; otherwise
    the three individual flags (default = deployed: speaker_v2 + speechbrain + qwen)."""
    if V2_CANDIDATE in _CANDIDATE_MAP:
        chunk, lid, tr = _CANDIDATE_MAP[V2_CANDIDATE]
    else:
        chunk, lid, tr = V2_CHUNK_MODE, V2_LID_BACKEND, V2_TRANSLATOR
    return {"candidate": V2_CANDIDATE or "default", "chunk_mode": chunk, "lid_backend": lid, "translator": tr}
# Bounded Indic-Core batch inference. Default 1 = the EXISTING sequential path (zero behavior change);
# production stays at 1 until the Box validates accuracy + memory. 16 is the initial candidate.
V2_INDIC_BATCH_SIZE = int(os.getenv("V2_INDIC_BATCH_SIZE", "1"))
# GPU-admission estimate for one generate batch. The Indic-Core weights are already RESIDENT (pinned),
# so the slot only needs to cover the batch's *incremental* activation/workspace, NOT the whole model.
# Box measured peak-allocated 2382MB (batch 1) → 3386MB (batch 32): ~32 MB per added row over a small
# fixed working set. BASE is a conservative activation/workspace headroom above the resident model;
# PER_CHUNK is the measured per-row increment (rounded up). batch16 ⇒ 1200 + 16×50 = 2000MB (+2000MB
# reserve = 4000MB free needed), vs the old 4000+16×350 = 9600MB that made batching un-admittable.
V2_INDIC_BATCH_BASE_VRAM_MB = int(os.getenv("V2_INDIC_BATCH_BASE_VRAM_MB", "1200"))
V2_INDIC_BATCH_VRAM_MB_PER_CHUNK = int(os.getenv("V2_INDIC_BATCH_VRAM_MB_PER_CHUNK", "50"))
# Per-row cost also scales with the PADDED duration (longest piece in the batch) — Box's increments grow
# super-linearly with batch size on longer audio, so account for seconds-per-row, not just row count.
V2_INDIC_BATCH_VRAM_MB_PER_CHUNK_SECOND = int(os.getenv("V2_INDIC_BATCH_VRAM_MB_PER_CHUNK_SECOND", "2"))
# P0.14: a recording whose required English translation came back incomplete because the translation
# server was unreachable is bounded-retried this many TOTAL transcribe attempts before it becomes an
# explicit error (never a false "transcribed" success). Only transient (server-side) failures retry.
V2_TRANSLATE_MAX_ATTEMPTS = int(os.getenv("V2_TRANSLATE_MAX_ATTEMPTS", "3"))
# M8: an ISOLATED untranslated turn must not fail an otherwise useful recording. The English shortfall is
# MATERIAL (→ error/retry) only when nothing translated OR unresolved English turns are >= this fraction of
# the required turns (mirrors the transcription 50% safeguard). Below it: deliver with the warning, native
# preserved, translation.complete stays false. Shares the transcription env knob by default.
V2_UNRESOLVED_MATERIAL_RATIO = float(os.getenv("V2_UNRESOLVED_MATERIAL_RATIO", "0.5"))
# M5: the playground kept English chunks on Indic-Core (lang=en) instead of routing them to Whisper. This
# is an UNCONTROLLED difference in the current candidate — expose it as an INDEPENDENT, default-OFF option
# so Core-English vs Whisper-English can be compared on identical segments. Default off ⇒ routing unchanged.
V2_ENGLISH_ON_CORE = os.getenv("V2_ENGLISH_ON_CORE", "").strip().lower() in ("1", "true", "yes", "on")

# --- Audio-quality corrections (fix/asr-v2-audio-quality). Each is an INDEPENDENT switch, default OFF
# so the default path reproduces 25760d2 exactly (experiment A0). The Box enables them per A/B arm. ---
def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


# P0-A: build ASR chunks from pyannote EXCLUSIVE (non-overlapping) diarization so no audio interval is
# transcribed under two speaker IDs; the regular diarization is kept for overlap diagnostics.
V2_EXCLUSIVE_DIARIZATION = _flag("V2_EXCLUSIVE_DIARIZATION")
# P2: exclusive diarization drops the non-dominant speaker during overlaps, which can delete a GENUINE
# short backchannel (acknowledgement/interruption). When > 0, re-insert regular-diarization segments up
# to this length that the exclusive partition dropped, as their own short chunks — bounding the
# re-duplicated audio to short spans. Default 0 = off (do not blindly restore overlaps); the dropped
# count is MEASURED regardless so Box can size genuine-vs-duplicate before enabling.
V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S = float(os.getenv("V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S", "0"))
# P0-B: drop confirmed ringback/tone intervals that carry NO detected speech before chunking (tone + VAD
# together — never a blanket VAD-only hard filter; no fixed-duration trim).
V2_RINGBACK_SUPPRESS = _flag("V2_RINGBACK_SUPPRESS")
# ~400–450 Hz call-progress tones; a frame is "tonal" when its energy concentrates in this band and it is
# spectrally peaky (low flatness). Env-tunable for other telephony tone plans.
V2_TONE_BAND_LOW_HZ = float(os.getenv("V2_TONE_BAND_LOW_HZ", "380"))
V2_TONE_BAND_HIGH_HZ = float(os.getenv("V2_TONE_BAND_HIGH_HZ", "480"))
V2_TONE_BAND_ENERGY_MIN = float(os.getenv("V2_TONE_BAND_ENERGY_MIN", "0.6"))   # ≥60% energy in-band
V2_TONE_FLATNESS_MAX = float(os.getenv("V2_TONE_FLATNESS_MAX", "0.25"))        # peaky, not noise-like
# Ringback has a cadence (tone · silence · tone …). Bridge detected tones across an intervening gap up
# to this long WHEN the gap carries no VAD speech, so a ring region is removed as ONE block instead of
# leaving the inter-ring silences as separate segments (which fragments into extra hallucinated turns).
V2_RING_MAX_BRIDGE_S = float(os.getenv("V2_RING_MAX_BRIDGE_S", "6.0"))
# R1 (Box): confirm a tone span is a real ring BEFORE cutting — the prior logic cut any 0.2s narrowband
# no-speech span (12/704 spans in 143 calls were voice/background). Default OFF ⇒ suppress_ringback keeps
# its prior behaviour. Thresholds are CONFIGURABLE and NOT universally validated.
V2_RINGBACK_CONFIRM_TONE = _flag("V2_RINGBACK_CONFIRM_TONE")
V2_RING_MIN_CONFIRM_S = float(os.getenv("V2_RING_MIN_CONFIRM_S", "0.30"))    # necessary, NOT sufficient
V2_RING_NEAR_S = float(os.getenv("V2_RING_NEAR_S", "3.0"))                   # or within this of a long one
V2_RING_PITCH_TOL_HZ = float(os.getenv("V2_RING_PITCH_TOL_HZ", "60"))        # at a similar pitch
# R1b (Box's VALIDATED algorithm): confirm a ring by MEDIAN spectral PURITY measured on the span itself
# (energy share in 360-500 Hz over energy >100 Hz, 50ms/10ms/1024-FFT), NOT by pitch spread — a pitch
# spread test wrongly rejects dual-frequency (400+450) and warbling rings whose 32ms-frame pitch looks
# unstable. anchor = length >= V2_RING_MIN_CONFIRM_S AND purity >= V2_RING_PURITY_MIN; also-confirmed =
# purity >= V2_RING_NEAR_PURITY_MIN AND within V2_RING_NEAR_S / V2_RING_PITCH_TOL_HZ of an anchor.
# NOT universally validated — speech mixed with LOUD ringing can still be lost (no complete-preservation).
V2_RING_PURITY_MIN = float(os.getenv("V2_RING_PURITY_MIN", "0.98"))           # anchor purity
V2_RING_NEAR_PURITY_MIN = float(os.getenv("V2_RING_NEAR_PURITY_MIN", "0.95")) # nearby-tone purity
V2_RING_LEFTOVER_MAX_S = float(os.getenv("V2_RING_LEFTOVER_MAX_S", "0.10"))  # drop residual shorter than
V2_RING_EDGE_TOL_S = float(os.getenv("V2_RING_EDGE_TOL_S", "0.02"))          # only if its edge is a cut edge
# Ringing upsets the speech detector: after loud ringback it can miss real speech for the rest of the call, so the
# no-speech gate rejected genuine conversations. When on, a call that fails the gate gets a second look with the
# confirmed rings taken out of the audio, and the later stages use those speech intervals too. Default OFF.
V2_RING_SAFE_VAD = _flag("V2_RING_SAFE_VAD")
# P0-C: don't route a short/uncertain turn to the English engine purely because the speaker's inherited
# language is English on a non-English-primary call — fall back to auto language detection instead.
V2_SHORT_TURN_LANG_GUARD = _flag("V2_SHORT_TURN_LANG_GUARD")
# R2 (Box): Core writes spoken "then" (അപ്പം) as the word that also means the food appam; IndicTrans2
# then reads it as food. Behind this flag (default off), change ONLY the translator INPUT for ml turns —
# the exact standalone word → അപ്പോൾ ("then") — unless a food cue is present in this/adjacent turns.
# Native transcript is never changed. Cue list is CONFIGURABLE and must be reviewed by a Malayalam
# speaker (Box: 6/10 food cases protected — NOT production-ready).
V2_ML_APPAM_FIX = _flag("V2_ML_APPAM_FIX")
V2_ML_FOOD_CUES = os.getenv("V2_ML_FOOD_CUES", "").strip()   # comma-separated Malayalam cue words (reviewed)
# R3 (Box, NOT releasable yet): overlapping speaker spans transcribed twice. Behind this flag (default
# off), drop the SHORTER turn only if ALL hold: >= OVERLAP_MIN of it overlaps one LONGER other-speaker
# turn; >= WORD_MIN of its words occur IN ORDER in that turn; the exclusive track gives >= EXCL_MIN of
# its span to the other speaker; AND an INDEPENDENT voice comparison does NOT favour its own label by
# more than VOICE_MAX_COS. Turns under MIN_DUR_S are not voice-tested → kept. Ownership uncertain /
# evidence missing → keep both. Thresholds configurable, NOT validated.
# Role correction from explicit evidence: the one speaker who says they are calling FROM a company is the AGENT.
V2_ROLE_INTRO_EVIDENCE = _flag("V2_ROLE_INTRO_EVIDENCE")
# Same correction, but the evidence is read from the ORIGINAL language (Hindi, Malayalam, English and mixtures)
# as well as the English text, and includes account follow-ups and repeated one-sided company talk
# (engines/speaker/role_evidence.py). Supersedes V2_ROLE_INTRO_EVIDENCE when on. Default OFF.
V2_ROLE_NATIVE_EVIDENCE = _flag("V2_ROLE_NATIVE_EVIDENCE")
V2_DEDUPE_OVERLAP_TURNS = _flag("V2_DEDUPE_OVERLAP_TURNS")
V2_DEDUPE_OVERLAP_MIN = float(os.getenv("V2_DEDUPE_OVERLAP_MIN", "0.5"))
V2_DEDUPE_WORD_MIN = float(os.getenv("V2_DEDUPE_WORD_MIN", "0.8"))
V2_DEDUPE_EXCL_MIN = float(os.getenv("V2_DEDUPE_EXCL_MIN", "0.5"))
V2_DEDUPE_VOICE_MAX_COS = float(os.getenv("V2_DEDUPE_VOICE_MAX_COS", "-0.05"))   # voice must clearly favour the OTHER speaker
V2_DEDUPE_MIN_WORDS = int(os.getenv("V2_DEDUPE_MIN_WORDS", "3"))   # shorter replies ("no", "okay sir") may be genuine -> keep
V2_DEDUPE_MIN_DUR_S = float(os.getenv("V2_DEDUPE_MIN_DUR_S", "0.5"))
# Q3 (mixed-language): when the per-chunk LID is a LOW-CONFIDENCE/context fallback (not a confident
# chunk detection), DON'T force that single code into the engine — pass language=None so IndicTranscribe
# Core self-decodes (the playground's behaviour), while STILL routing to Core by the call's context
# language. A confident chunk LID still forces the language. Targets Hindi+English / Malayalam+English
# degradation caused by forcing a possibly-wrong single language. Default off ⇒ routing unchanged.
V2_CORE_RELAX_FORCED_LANG = _flag("V2_CORE_RELAX_FORCED_LANG")
# P0-D: pre-split over-long single-speaker runs at the QUIETEST instant (reuse the playground quiet-cut)
# instead of a fixed boundary, so cuts avoid landing mid-word. Respects speaker boundaries + the ASR limit.
V2_PAUSE_AWARE_SPLIT = _flag("V2_PAUSE_AWARE_SPLIT")
# A recording whose REQUIRED primary engine couldn't be GPU-admitted (transient shortage) is bounded-
# requeued this many times before becoming an explicit error — prevents an infinite requeue loop while
# letting it wait for memory to free (never substitutes a secondary engine for the primary).
V2_ADMISSION_MAX_REQUEUES = int(os.getenv("V2_ADMISSION_MAX_REQUEUES", "10"))
# Bounded delayed-retry backoff for transient transcribe requeues (translation/admission). Spacing the
# retries (next_attempt_at) stops a short outage from burning the whole attempt budget in seconds and
# stops the oldest failing recording from continuously re-claiming the worker (P0.14 gap 3 / Priority 2 #6).
V2_RETRY_BACKOFF_BASE_S = int(os.getenv("V2_RETRY_BACKOFF_BASE_S", "30"))
V2_RETRY_BACKOFF_MAX_S = int(os.getenv("V2_RETRY_BACKOFF_MAX_S", "300"))

# Autoscaling: when a backlog of recordings builds, temporarily raise the live worker count above
# the admin-set resting baseline toward the backlog size — bounded by AUTOSCALE_MAX and the
# real-time VRAM/RAM headroom so a burst never overcommits the shared GPU — then settle back to the
# baseline after the queue has been idle for the cooldown. Toggleable live from the admin panel.
AUTOSCALE_ENABLED_DEFAULT = os.getenv("AUTOSCALE_ENABLED", "true").lower() not in ("0", "false", "no")
AUTOSCALE_MAX = int(os.getenv("AUTOSCALE_MAX", str(MAX_WORKER_CONCURRENCY)))   # burst ceiling
AUTOSCALE_INTERVAL_SEC = float(os.getenv("AUTOSCALE_INTERVAL_SEC", "5"))       # poll cadence
AUTOSCALE_COOLDOWN_SEC = float(os.getenv("AUTOSCALE_COOLDOWN_SEC", "45"))      # idle before scale-down
AUTOSCALE_STEP = int(os.getenv("AUTOSCALE_STEP", "2"))                         # scale-down granularity

# --- Paths ---
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
DOWNLOAD_DIR = DATA_DIR / "_downloads"
DB_PATH = str(DATA_DIR / "tasks.db")   # legacy SQLite (kept for reference/migration)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# --- Gemini LIVE routing (real calls) ---
# Tries Gemini first on real incoming calls (any language, auto-detected — no upfront
# language routing needed); falls back to the existing Whisper+diarization pipeline the
# moment the shared daily budget is used up OR Gemini errors for any reason. Off by
# default — an explicit opt-in, not something a fresh deploy silently turns on.
GEMINI_LIVE_ROUTING_ENABLED = os.getenv("GEMINI_LIVE_ROUTING_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
# Google's free tier is 500 requests/day per project; the /gemini-draft page shares the
# SAME GEMINI_API_KEY and daily pool, so this stays under 500 to leave it headroom.
# Both consumers read/increment the SAME counter (backend/gemini_quota.py) — this is not
# two independent 500/day budgets. Lowered from 450->400 after real traffic pushed
# Google's actual RPD to 452 against the 450 cap (the draft page's own retries on
# 429/503 each cost an extra real request our counter doesn't see) — this margin
# covers that, on top of the live-routing path no longer retrying at all.
GEMINI_DAILY_BUDGET = int(os.getenv("GEMINI_DAILY_BUDGET", "400"))

# --- ASR V2 (language-aware multi-engine pipeline) ---
# All additive and OFF by default: V1 stays the production path until V2 is benchmarked
# and explicitly rolled out. Flipping these never mutates V1 behavior.
#   v1 = current single-Whisper pipeline (runner.transcribe_only)
#   v2 = diarize-first + LID + ASR router + translation router (backend/engines/*)
ASR_PIPELINE_VERSION = os.getenv("ASR_PIPELINE_VERSION", "v1").strip().lower()
ASR_V2_ENABLED = os.getenv("ASR_V2_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}

_BOOL_TRUE = {"1", "true", "yes", "on"}
_BOOL_FALSE = {"0", "false", "no", "off", ""}


class PipelineConfigError(RuntimeError):
    """Invalid/mismatched ASR pipeline configuration — fail CLOSED (never silently run V1)."""


def resolved_pipeline() -> tuple[str, bool]:
    """Validate ASR_PIPELINE_VERSION + ASR_V2_ENABLED from the environment and return (version,
    enabled). FAILS CLOSED: an unknown version, a malformed boolean, or a conflicting combination
    raises PipelineConfigError instead of silently selecting V1 (which could invoke Gemini). The only
    valid combinations are ('v1', False) and ('v2', True)."""
    ver = os.getenv("ASR_PIPELINE_VERSION", "v1").strip().lower()
    raw_en = os.getenv("ASR_V2_ENABLED", "false").strip().lower()
    if ver not in {"v1", "v2"}:
        raise PipelineConfigError(f"ASR_PIPELINE_VERSION={ver!r} is invalid — must be 'v1' or 'v2'.")
    if raw_en not in (_BOOL_TRUE | _BOOL_FALSE):
        raise PipelineConfigError(f"ASR_V2_ENABLED={raw_en!r} is not a valid boolean.")
    enabled = raw_en in _BOOL_TRUE
    if (ver == "v2") != enabled:
        raise PipelineConfigError(
            f"conflicting pipeline flags: ASR_PIPELINE_VERSION={ver!r}, ASR_V2_ENABLED={enabled} — "
            "use ('v1', false) for V1 or ('v2', true) for V2.")
    return ver, enabled


def require_v2_preservation() -> None:
    """Recording preservation CANNOT be disabled while V2 is active: V2 gates transcription on
    durable-acquired audio, so running V2 with V2_DURABLE_INGEST off would risk losing accepted
    recordings. Raises PipelineConfigError (fail-closed at startup) if V2 is active without it. V1 is
    unaffected; rollback to V1 keeps V2_DURABLE_INGEST on so previously-saved recordings stay usable."""
    _, enabled = resolved_pipeline()
    if enabled and not V2_DURABLE_INGEST:
        raise PipelineConfigError(
            "V2 is active but V2_DURABLE_INGEST is off — recording preservation cannot be disabled "
            "while V2 runs. Set V2_DURABLE_INGEST=true.")
# Shadow mode: run V2 alongside V1 for comparison WITHOUT replacing the V1 result or
# firing duplicate customer webhooks (spec §40 step 3). Off by default.
ASR_SHADOW_MODE = os.getenv("ASR_SHADOW_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}

# V2 denoising defaults OFF (spec §8: telephony denoise can remove speech info; prove it
# helps before enabling). V1's AUDIO_CLEANUP above is unchanged. Benchmark raw vs denoised.
ASR_V2_AUDIO_CLEANUP = os.getenv("ASR_V2_AUDIO_CLEANUP", "false").strip().lower() in {"1", "true", "yes", "on"}
# The ffmpeg filter chain V2 applies WHEN ASR_V2_AUDIO_CLEANUP is on (mirrors V1's default
# chain). Kept separate from V1's AUDIO_CLEANUP_FILTERS so V2 can tune independently.
ASR_V2_AUDIO_CLEANUP_FILTERS = os.getenv(
    "ASR_V2_AUDIO_CLEANUP_FILTERS", "highpass=f=100,afftdn=nf=-25,dynaudnorm=f=200:g=15").strip()

# NOTE: V2 is fully self-hosted — it has NO Gemini/cloud path. The V1 Gemini settings above
# (GEMINI_API_KEY / GEMINI_LIVE_ROUTING_ENABLED / GEMINI_DAILY_BUDGET) belong to the live V1
# service only and are intentionally left untouched. No V2-specific Gemini config exists.

# ---------------------------------------------------------------- durable recording ingestion
# Strategy A: capture the recording to durable local storage AT ACCEPTANCE, before its signed
# URL (~6 h TTL, no re-sign) can expire — so a maintenance pause / backlog can never outlive the
# link and lose accepted audio. OFF by default: when off, acceptance behaves exactly as today
# (download lazily at process time). V1 behavior is unchanged unless this is explicitly enabled.
V2_DURABLE_INGEST = os.getenv("V2_DURABLE_INGEST", "false").strip().lower() in {"1", "true", "yes", "on"}
# Best-effort SYNCHRONOUS acquisition at acceptance: shrink the accept→durable window to ~0 for the
# common case by trying one fast download BEFORE returning 202. The HTTP response/shape is unchanged
# (contract preserved) — only latency differs. On failure it falls back to the async ingest queue, so
# acceptance never blocks on a slow/unavailable provider. OFF by default.
V2_SYNC_ACQUIRE_AT_ACCEPT = os.getenv("V2_SYNC_ACQUIRE_AT_ACCEPT", "false").strip().lower() in {"1", "true", "yes", "on"}
V2_SYNC_ACQUIRE_TIMEOUT_S = float(os.getenv("V2_SYNC_ACQUIRE_TIMEOUT_S", "8"))   # tight cap for the inline attempt
# Durable store for acquired audio (separate from the lazy _downloads cache). Tenant-subdir'd.
RECORDING_STORE_DIR = DATA_DIR / "recordings"
# Acquisition limits (SSRF/DoS hardening). Measured prod: max recording 8.0 MB, p95 0.67 MB —
# a 50 MiB cap is generous headroom (subject to provider confirmation per the clarification email).
INGEST_MAX_BYTES = int(os.getenv("INGEST_MAX_BYTES", str(50 * 1024 * 1024)))    # 50 MiB per download
INGEST_CONNECT_TIMEOUT = float(os.getenv("INGEST_CONNECT_TIMEOUT", "10"))       # seconds
INGEST_READ_TIMEOUT = float(os.getenv("INGEST_READ_TIMEOUT", "60"))             # per-socket-op
INGEST_WALL_TIMEOUT = float(os.getenv("INGEST_WALL_TIMEOUT", "600"))            # whole-download cap (anti-slow-loris)
# HARD end-to-end per-attempt deadline enforced by a watchdog that CLOSES the socket (so a blocked
# connect / header-read / body-read actually unblocks and fails transient) — not just a between-reads
# time check. Covers connection + headers + body. The box sets this low (e.g. 3s) for testing.
INGEST_ATTEMPT_DEADLINE_S = float(os.getenv("INGEST_ATTEMPT_DEADLINE_S", "120"))
INGEST_MAX_REDIRECTS = int(os.getenv("INGEST_MAX_REDIRECTS", "3"))
# Dedicated acquisition threads, separate from the transcription pool so ingestion is never
# starved by long/queued transcriptions. Only spawned when V2_DURABLE_INGEST is on.
INGEST_WORKERS = int(os.getenv("INGEST_WORKERS", "3"))
# Storage admission: refuse to start a download that would breach the budget or the free-disk
# reserve. Defaults from measured host capacity (269 GiB vol, V2 budget 50 GB; 14-day retention
# estimate ~14-20 GB). 0 budget = bounded only by the free-disk reserve.
INGEST_MAX_STORAGE_BYTES = int(os.getenv("INGEST_MAX_STORAGE_BYTES", str(50 * 1024 * 1024 * 1024)))   # 50 GB budget
INGEST_MIN_FREE_DISK_BYTES = int(os.getenv("INGEST_MIN_FREE_DISK_BYTES", str(50 * 1024 * 1024 * 1024)))  # 50 GiB reserve
INGEST_STORAGE_WARN_PCT = float(os.getenv("INGEST_STORAGE_WARN_PCT", "80"))     # observability
INGEST_STORAGE_CRIT_PCT = float(os.getenv("INGEST_STORAGE_CRIT_PCT", "90"))
INGEST_STORE_WALK_CACHE_S = float(os.getenv("INGEST_STORE_WALK_CACHE_S", "60")) # cache the store-size walk
INGEST_MAX_RETRIES = int(os.getenv("INGEST_MAX_RETRIES", "5"))                  # transient only
INGEST_BACKOFF_BASE = float(os.getenv("INGEST_BACKOFF_BASE", "2"))              # seconds, exponential
INGEST_BACKOFF_CAP = float(os.getenv("INGEST_BACKOFF_CAP", "120"))             # per-attempt ceiling
# Persistent long-horizon retry: the in-CLAIM burst is kept short (threads aren't held asleep);
# anything still transient is RESCHEDULED in the DB (next_attempt_at) and re-claimed when due, up to
# the acquisition deadline (URL expiry, or INGEST_UNKNOWN_DEADLINE_S when the URL carries no expiry).
INGEST_INCLAIM_RETRIES = int(os.getenv("INGEST_INCLAIM_RETRIES", "1"))          # fast retries per claim
INGEST_INCLAIM_BACKOFF_CAP = float(os.getenv("INGEST_INCLAIM_BACKOFF_CAP", "3"))  # keep the thread brief
INGEST_RETRY_MAX_INTERVAL = float(os.getenv("INGEST_RETRY_MAX_INTERVAL", "600"))  # DB reschedule cap (s)
INGEST_UNKNOWN_DEADLINE_S = float(os.getenv("INGEST_UNKNOWN_DEADLINE_S", "3600"))  # when URL TTL unknown
# A URL expiring within this window is URGENT — claimed ahead of everything (can't wait), so a
# near-expiry retry is never starved by a stream of fresh first-attempts.
INGEST_URGENT_EXPIRY_S = float(os.getenv("INGEST_URGENT_EXPIRY_S", "600"))
# Keep acquired audio this long after a job finishes; the reaper enforces it.
INGEST_RETENTION_DAYS = int(os.getenv("INGEST_RETENTION_DAYS", "14"))
# Automatic retention sweep: OFF by default (manual endpoint always available). When on, a single
# owner (Postgres advisory lock) runs reap() every INGEST_REAP_INTERVAL_S; last stats are persisted.
INGEST_REAP_ENABLED = os.getenv("INGEST_REAP_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
INGEST_REAP_INTERVAL_S = float(os.getenv("INGEST_REAP_INTERVAL_S", "86400"))    # daily
# Disk-sweep grace: NEVER delete an orphan/partial file younger than this — protects in-flight '.part'
# downloads and just-published audio whose DB local_path write is still in flight (fixes the race that
# lost files under concurrency). Must exceed a worst-case download + DB-commit latency.
INGEST_REAP_GRACE_S = float(os.getenv("INGEST_REAP_GRACE_S", "3600"))
# Allow acquisition from private/loopback hosts — ONLY for isolated tests. NEVER set in prod.
INGEST_ALLOW_PRIVATE_HOSTS = os.getenv("INGEST_ALLOW_PRIVATE_HOSTS", "false").strip().lower() in {"1", "true", "yes", "on"}
