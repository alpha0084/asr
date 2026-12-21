"""The /gemini-draft page -- a manual escape hatch for the data provider: upload a
call recording (or paste a URL to one), get back a bilingual-verbatim draft
transcript from Gemini to correct in the Call Transcriber tool. Separate from the
Tasks API / job queue entirely -- no GPU, no worker pool, one outbound Gemini call
per submission. Gated by its own password (HTTP Basic), NOT the admin login.
"""
import hmac
import json
import secrets
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from . import config, gemini_client, gemini_quota

router = APIRouter(include_in_schema=False)
_basic = HTTPBasic()

LANGNAME = {"ml": "Malayalam", "ta": "Tamil", "te": "Telugu", "hi": "Hindi", "ar": "Arabic", "en": "English"}
MAX_UPLOAD_MB = 18


def require_draft_password(creds: HTTPBasicCredentials = Depends(_basic)):
    if not config.GEMINI_DRAFT_PASSWORD:
        raise HTTPException(503, "GEMINI_DRAFT_PASSWORD is not configured")
    if not hmac.compare_digest(creds.password, config.GEMINI_DRAFT_PASSWORD):
        raise HTTPException(401, "Incorrect password", headers={"WWW-Authenticate": "Basic"})
    return True


_AUTH = [Depends(require_draft_password)]


def _entries():
    """Every past submission, newest first, read from its meta.json."""
    out = []
    for d in sorted(config.GEMINI_DRAFT_DIR.iterdir(), reverse=True):
        meta_fp = d / "meta.json"
        if d.is_dir() and meta_fp.exists():
            out.append(json.loads(meta_fp.read_text(encoding="utf-8")))
    return out


def _next_call_number(lang):
    return sum(1 for e in _entries() if e["lang"] == lang) + 1


def _fetch_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    suffix = Path(url.split("?")[0]).suffix.lower() or ".mp3"
    return data, suffix


def _render_page(message="", new_id=""):
    entries = _entries()
    rows = "".join(f"""
      <tr{' class="new"' if e['id'] == new_id else ''}>
        <td>{e['name']}</td><td>{LANGNAME.get(e['lang'], e['lang'])}</td>
        <td>{e['created']}</td><td>{e['turns']} turns</td>
        <td class="dl">
          <a href="/gemini-draft/download/{e['id']}/audio">audio</a>
          <a href="/gemini-draft/download/{e['id']}/draft">draft.json</a>
          <a href="/gemini-draft/download/{e['id']}/raw">raw.txt</a>
        </td>
      </tr>""" for e in entries) or '<tr><td colspan="5" class="empty">No submissions yet.</td></tr>'

    banner = f'<div class="banner">{message}</div>' if message else ""
    lang_options = "".join(f'<option value="{c}">{n}</option>' for c, n in LANGNAME.items())

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Gemini Draft — ASR</title>
<style>
  body{{font-family:system-ui,-apple-system,sans-serif;max-width:860px;margin:40px auto;padding:0 20px;
       color:#1b2130;background:#f7f8fa}}
  h1{{font-size:22px;margin-bottom:4px}} p.sub{{color:#5b6475;margin-top:0}}
  form{{background:#fff;border:1px solid #e3e7ee;border-radius:12px;padding:20px;margin:20px 0;
       display:flex;flex-direction:column;gap:12px}}
  label{{font-size:13px;font-weight:600;color:#5b6475}}
  select,input[type=text],input[type=file]{{font:inherit;padding:8px 10px;border:1px solid #dde3ec;
       border-radius:8px;width:100%}}
  .row{{display:flex;gap:16px;align-items:flex-end}}
  .row > div{{flex:1}}
  button{{background:#2f54c8;color:#fff;border:none;border-radius:8px;padding:10px 18px;
       font-weight:600;cursor:pointer;align-self:flex-start}}
  .hint{{font-size:12px;color:#5b6475}}
  .banner{{background:#edf7f1;border:1px solid #bfe3cf;color:#1f8a5b;border-radius:10px;
       padding:12px 16px;margin:16px 0;font-weight:600}}
  table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e3e7ee;border-radius:12px;
       overflow:hidden}}
  th,td{{text-align:left;padding:10px 14px;border-bottom:1px solid #eef1f6;font-size:14px}}
  th{{background:#eef1f6;font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#5b6475}}
  tr.new{{background:#fbf3e2}}
  td.dl a{{margin-right:10px;color:#2f54c8;text-decoration:none;font-size:13px}}
  td.empty{{text-align:center;color:#5b6475}}
</style></head><body>
<h1>Gemini Draft</h1>
<p class="sub">Upload a call recording (or paste a URL) and get back a bilingual draft transcript to correct in the Call Transcriber tool.</p>
{banner}
<form method="post" action="/gemini-draft/submit" enctype="multipart/form-data">
  <div><label>Language</label><select name="lang" required>{lang_options}</select></div>
  <div class="row">
    <div><label>Upload audio file</label><input type="file" name="file" accept="audio/*"></div>
    <div><label>...or paste a URL</label><input type="text" name="url" placeholder="https://..."></div>
  </div>
  <p class="hint">Give one or the other, not both. Max {MAX_UPLOAD_MB} MB for an upload. Takes 10-30 seconds.</p>
  <button type="submit">Generate draft</button>
</form>
<table>
  <thead><tr><th>File</th><th>Language</th><th>Submitted</th><th>Result</th><th>Download</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
</body></html>"""


@router.get("/gemini-draft", response_class=HTMLResponse)
def gemini_draft_page(new: str = "", auth: bool = Depends(require_draft_password)):
    msg = "Draft ready — download links below." if new else ""
    return _render_page(message=msg, new_id=new)


@router.post("/gemini-draft/submit")
def gemini_draft_submit(
    lang: str = Form(...),
    url: str = Form(""),
    file: UploadFile | None = File(None),
    auth: bool = Depends(require_draft_password),
):
    if lang not in LANGNAME:
        raise HTTPException(400, "Unknown language code")
    has_file = bool(file is not None and file.filename)
    has_url = bool(url.strip())
    if has_file == has_url:
        raise HTTPException(400, "Provide exactly one of: a file upload, or a URL")

    if has_file:
        data = file.file.read()
        suffix = Path(file.filename).suffix.lower() or ".mp3"
        orig_name = file.filename
    else:
        try:
            data, suffix = _fetch_url(url.strip())
        except (urllib.error.URLError, urllib.error.HTTPError) as e:
            raise HTTPException(400, f"Couldn't fetch that URL: {e}")
        orig_name = url.strip().split("/")[-1].split("?")[0] or "recording"

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"File is over {MAX_UPLOAD_MB} MB")

    # Shares one daily budget with live call routing -- same GEMINI_API_KEY, same
    # Google free-tier quota. Not two independent 500/day assumptions.
    if not gemini_quota.try_reserve():
        raise HTTPException(429, "Today's shared Gemini quota is used up -- try again "
                                  "after it resets (midnight Pacific Time).")

    mime_type = gemini_client.mime_for(Path(f"x{suffix}"))
    try:
        draft, raw = gemini_client.make_draft(data, mime_type, lang)
    except Exception as e:
        raise HTTPException(502, f"Gemini request failed: {e}")

    eid = uuid.uuid4().hex[:12]
    d = config.GEMINI_DRAFT_DIR / eid
    d.mkdir(parents=True, exist_ok=True)
    call_no = _next_call_number(lang)
    display_name = f"{LANGNAME[lang]}_Call_{call_no:03d}"

    (d / f"{display_name}{suffix}").write_bytes(data)
    draft_out = {**draft, "call": call_no, "audio": f"{display_name}{suffix}"}
    (d / f"{display_name}.draft.json").write_text(
        json.dumps(draft_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / f"{display_name}.raw.txt").write_text(raw, encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({
        "id": eid, "lang": lang, "name": display_name, "turns": len(draft["turns"]),
        "orig_name": orig_name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }), encoding="utf-8")

    return RedirectResponse(f"/gemini-draft?new={eid}", status_code=303)


def _download(eid: str, kind: str):
    d = config.GEMINI_DRAFT_DIR / eid
    meta_fp = d / "meta.json"
    if not meta_fp.exists():
        raise HTTPException(404, "Not found")
    name = json.loads(meta_fp.read_text(encoding="utf-8"))["name"]
    if kind == "draft":
        path = d / f"{name}.draft.json"
    elif kind == "raw":
        path = d / f"{name}.raw.txt"
    else:  # audio -- whatever extension it was uploaded/fetched as
        path = next((p for p in d.iterdir() if p.suffix not in (".json", ".txt") and p.stem == name), None)
    if not path or not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, filename=path.name)


@router.get("/gemini-draft/download/{eid}/{kind}", dependencies=_AUTH)
def gemini_draft_download(eid: str, kind: str):
    if kind not in ("audio", "draft", "raw"):
        raise HTTPException(404, "Not found")
    return _download(eid, kind)
