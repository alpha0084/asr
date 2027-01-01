# ASR V2 release 2b8e42c

- Deployed source: commit `2b8e42cb2176b0a9af78207e52b0f647c984e0b1`. Every backend file in the live image matches it. This note is the only later commit on the branch.
- Image: `asr-app-v2:cand-2b8e42c`, `sha256:9e597a3763e82618686e5cda5e458041177a9d456a24cef56c403293ead68a4a`
- Live since 1 January 2027, 12:51 IST. Rollback: `17ef966`.
- Changes since 7b20964: duplicate removal with voice evidence, role correction from company introductions (English text only), tests.

## Switches set in production

| Switch | Value |
|---|---|
| V2_CANDIDATE | E |
| V2_RINGBACK_SUPPRESS | true |
| V2_RINGBACK_CONFIRM_TONE | true |
| V2_DEDUPE_OVERLAP_TURNS | true |
| V2_ROLE_INTRO_EVIDENCE | true |
| V2_ML_APPAM_FIX | false |
| V2_EXCLUSIVE_DIARIZATION | false |
| V2_SHORT_TURN_LANG_GUARD | false |
| V2_PAUSE_AWARE_SPLIT | false |
| V2_CORE_RELAX_FORCED_LANG | false |
| V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S | 0 |

Duplicate thresholds are the code defaults: V2_DEDUPE_MIN_WORDS 3, V2_DEDUPE_WORD_MIN 0.8, V2_DEDUPE_VOICE_MAX_COS -0.05.
All other settings are unchanged from 17ef966. Addresses and credentials are kept on the server only.
