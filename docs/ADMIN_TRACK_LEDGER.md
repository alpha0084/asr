# ASR Admin Dashboard track — shared-backend change ledger

Branch: `feat/asr-admin-v2` (off production baseline `85c2dc1`). **Not for production deploy / not merged to the production branch without approval.**

Purpose: track every change this track makes, flag any touch to **shared** backend files so the ASR-performance track can avoid merge conflicts, and record coordination notes.

**Ownership:** dashboard UI/UX, admin APIs, analytics, dashboard-security.
**Do NOT touch:** ASR inference pipeline, GPU scheduling, production config, Rhymecall integration, public API contracts.

## Shared files (coordinate before editing)
| File | Why shared | This track's intended touch |
|---|---|---|
| `backend/server.py` | app wiring, audio endpoint, public routes | add admin auth to `/api/jobs/{id}/audio` (additive dependency only) |
| `backend/public.py` | shapes public + webhook payloads | **avoid**; only read. Secret masking done in the admin layer, not here |
| `backend/db.py` | schema + all SQL | additive read-only query helpers + indexes for analytics (coordinate). **Touched:** added `analytics_aggregates()` — read-only, no schema change |
| `backend/server.py` | app wiring + static | **Touched:** added `GET /admin/vendor/{name}` (whitelisted static for the vendored ECharts asset); no change to public/audio routes yet |
| `backend/settings.py` | runtime settings | read-only; masking applied in `admin_api`, stored secret untouched |
| `backend/webhooks.py` | signing/delivery | **do not modify** — signing must stay byte-identical (Rhymecall compat) |

## Admin-only files (free to edit)
`backend/admin_api.py`, `backend/admin_auth.py`, `frontend/admin.html` (+ future `frontend/` modules), new `backend/admin_*` modules, `tests/test_admin_*`.

## Audio-endpoint consumer investigation (fix #2) — DONE
- Only consumer of `GET /api/jobs/{id}/audio`: `frontend/admin.html:604` `<audio>` player (same-origin, carries `admin_session` cookie).
- `public.py`/webhooks expose `audio_path` = the **client-submitted source URL** (`result.input`), NOT this endpoint → **Rhymecall does not use it**.
- Conclusion: requiring admin auth is safe; cookie rides the same-origin `<audio>` request; Starlette `FileResponse` already serves HTTP Range (seeking preserved). Implement as a dedicated security commit with a 401-without-session / 200+Range-with-session test.

## Security commit log (Track 1)
| # | Fix | Files | Shared? | Commit | Tests |
|---|---|---|---|---|---|
| S1 | Mask webhook/API-key secrets in admin responses | `admin_api.py` | no | **done** | `test_admin_secret_masking.py` (6) |
| S2 | Login rate-limit + bounded lockout + trusted-proxy IP | `admin_ratelimit.py` (new), `admin_api.py` | no | **done** | `test_admin_rate_limit.py` (9) |
| S3 | CSRF (session-bound token + Origin) for cookie auth | `admin_auth.py`, `admin_api.py`, `admin.html` | no | _pending_ | |
| S4 | Cookie Secure/SameSite (env) + password policy + current-pw + session invalidation | `admin_auth.py`, `admin_api.py` | no | _pending_ | |
| S5 | XSS: remove inline handlers, safe DOM, audit innerHTML/URLs | `admin.html` | no | _pending_ | |
| S6 | Destructive-op confirmations + running/critical state validation | `admin.html`, `admin_api.py` | no | _pending_ | |
| S7 | Authenticated audio access (preserve Range/Rhymecall) | `server.py` | **yes** | _pending_ | |

## Track 2 (dashboard: B1 layout / B2 analytics / B3 detail) — IN PROGRESS
| # | Feature | Files | Shared? | Commit | Tests |
|---|---|---|---|---|---|
| B3-be | Admin-only recording detail (3 formats) + native-field leak guard | `admin_api.py` | no | `1b15512` | `test_admin_recording_detail.py` |
| B3-be2 | V1 engine attribution from metadata (not assumed whisper) + validation vocabulary | `admin_api.py` | no | `7564389` | `test_admin_recording_detail.py` (+3) |
| vendor | Pinned local ECharts 5.5.1 (Apache-2.0) + `/admin/vendor` route | `frontend/vendor/*`, `server.py` | server.py **yes** | `52e04e8` | — |
| B2-be | `analytics_aggregates()` + `/analytics` + pure `_shape_analytics` (unavailable≠zero) | `db.py`, `admin_api.py` | db.py **yes** (read-only) | `52e04e8` | `test_admin_analytics.py` (6) |
| B1/B2/B3-ui | Full-width + rail; Analytics charts (IST, lazy ECharts); bilingual detail UI | `admin.html` | no | `12bcb5c` | node --check |

Validation terminology (automated-only) is backend-driven via `translation_validation {code,label}`; UI
copy: "Automated checks passed" / "Unvalidated historical translation" / "Validation unavailable", plus a
per-turn "Unresolved translation" badge. List queries stay metadata-only; detail + charts load lazily.

## Track 1 security — remaining
S3–S7 still pending (CSRF, cookie hardening, XSS sweep, destructive-op guards, authenticated audio).
