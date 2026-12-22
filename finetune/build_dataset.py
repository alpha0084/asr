"""Build the Indian-call -> English-reference dataset for eval + fine-tune.

Scans ASR_FT_SRC for call data in two shapes and writes finetune/data/dataset.json:
  1. Per-call folders: any folder with exactly ONE audio + ONE .docx (English transcript).
     Covers the Drive drop (drive-drop/Call N/<lang> - <agent>.mp3 + Call N.docx) AND the
     original Sreethu folders. Language is read from the audio filename prefix when present
     ("Mal - ..." -> ml, "Tamil - ..." -> ta). Falls back to the docx's full text if it
     isn't in CA:/CX: turn format, so no call is silently dropped.
  2. One combined .docx with inline `Call N - M:SS` markers + loose audio (original Nexora
     set), paired to audio by duration.

Each entry: {id, group, lang, audio, duration_s, ref_en, turns:[{speaker,text}]}.
ref_en = full English text (speaker labels stripped); turns keeps CA/CX for role eval.
"""
import json, os, re, subprocess, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(os.environ.get("ASR_FT_SRC", "/Users/admin/Downloads"))
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# speaker line: optional leading [MM:SS], a speaker, an optional (Language) tag, then : or -
SPK_RE = re.compile(r"^\s*(?:\[?\s*(\d{1,2}:\d{2})\s*\]?\s*)?"
                    r"(CA|CX|Agent|Advisor|Advisors|Customer|Client|Caller)\b"
                    r"\s*(?:\(([^)]*)\))?\s*[:\-]\s*", re.I)
AGENT = {"ca", "agent", "advisor", "advisors"}
AUDIO_EXT = {".mp3", ".mpeg", ".wav", ".m4a", ".ogg", ".opus", ".aac", ".flac"}
HDR_RE = re.compile(r"^(CA & CX|Call\s*\d+\s*$)", re.I)

# language guessed from an audio filename prefix ("Mal - Nidha...", "Tamil - Nibisha...").
LANG_MAP = {"mal": "ml", "malayalam": "ml", "tamil": "ta", "hindi": "hi", "hinglish": "hi",
            "arabic": "ar", "english": "en", "telugu": "te", "kannada": "kn"}
LANG_RE = re.compile(r"^\s*([a-z]+)", re.I)
# a "(Language)" tag on a turn marks the original-script line -> kept as src, excluded from the English ref
NATIVE_TAGS = {k for k in LANG_MAP if k != "english"}


def lang_from_name(name):
    m = LANG_RE.match(name)
    return LANG_MAP.get(m.group(1).lower()) if m else None


def lang_from_path(rec, folder):
    # audio filename first ("Mal - ...", "Malayalam_Call_001..."); then ANY path segment
    # named for a language ("drive-drop/malayalam/Call 1/<uuid>.mp3" -> ml). Uses the
    # absolute path, not relative-to-SRC -- if ASR_FT_SRC is scoped to exactly the
    # language folder itself (e.g. ASR_FT_SRC=/data/drive-drop/malayalam), "malayalam"
    # is SRC's own name, not a traversable ancestor relative to it, and a relative-only
    # check would silently miss it.
    lg = lang_from_name(rec.name)
    if lg:
        return lg
    for part in folder.parts:
        lg = lang_from_name(part)
        if lg:
            return lg
    return None


def paras(docx):
    # accept plain-text transcripts too (tool "Copy" / manual saves come as .txt)
    if Path(docx).suffix.lower() == ".txt":
        text = Path(docx).read_text(encoding="utf-8", errors="ignore")
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    out = []
    for p in ET.fromstring(xml).iter(NS + "p"):
        t = "".join(x.text for x in p.iter(NS + "t") if x.text).strip()
        if t:
            out.append(t)
    return out


def duration_s(audio):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nk=1:nw=1", str(audio)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def _mmss(ts):
    if not ts:
        return None
    m, s = ts.split(":")
    return int(m) * 60 + int(s)


def parse_turns(lines):
    turns = []
    for ln in lines:
        m = SPK_RE.match(ln)
        if m:
            ts, who, tag = m.group(1), m.group(2), (m.group(3) or "").strip().lower()
            spk = "agent" if who.lower() in AGENT else "customer"
            turns.append({"t": _mmss(ts), "speaker": spk,
                          "lang": "native" if tag in NATIVE_TAGS else "en",
                          "text": ln[m.end():].strip()})
        elif turns:
            turns[-1]["text"] += " " + ln.strip()
    return [t for t in turns if t["text"]]


def ref_text(turns):
    # English training target: skip the original-script (native) lines
    return " ".join(t["text"] for t in turns if t.get("lang") != "native").strip()


# ---------------------------------------------------------------------------------
# A second transcript dump from the same Drive source turned out to use FIVE other
# layouts, discovered by surveying all 37 "0 turns" calls (see project-log). Each docx
# is consistently ONE layout throughout, so parse_any_transcript() detects which one
# from the file's own structure and dispatches -- falling back to parse_turns() above
# (unchanged) for anything that matches none of them, so the original calls keep
# working exactly as before. All five converge on the same {t, speaker, lang, text}
# turn shape, so ref_text() needs no changes.
MALAYALAM_RE = re.compile(r"[ഀ-ൿ]")
LAYOUT_SPK = {"agent": "agent", "caller": "customer", "customer": "customer", "tag": None}


def _norm_speaker(s):
    return LAYOUT_SPK.get((s or "").strip().lower(), "customer")


def _mal(text):
    return bool(MALAYALAM_RE.search(text or ""))


def _split_en_mal(parts):
    """1-2 text strings -> (original, english), classified by Malayalam script, not by
    position -- the two real tables (layout C2) disagree on which column comes first
    depending on the call, so trusting the header/position is unsafe."""
    parts = [p for p in (parts or []) if p]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return (parts[0], "") if _mal(parts[0]) else ("", parts[0])
    a, b = parts[0], parts[1]
    if _mal(a) and not _mal(b):
        return a, b
    if _mal(b) and not _mal(a):
        return b, a
    return a, b   # neither/both match -- fall back to positional order


def _table_rows(docx):
    """Read the FIRST w:tbl directly -- paras() linearizes every paragraph in document
    order with no row/cell boundaries, which is useless for an actual table (layouts
    C1/C2). Returns rows -> cells -> that cell's own paragraph strings (kept, including
    empty ones -- C2's middle paragraph is always '', a real separator, not noise)."""
    if Path(docx).suffix.lower() != ".docx":
        return None
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    tbl = ET.fromstring(xml).find(f".//{NS}tbl")
    if tbl is None:
        return None
    rows = []
    for tr in tbl.findall(f"{NS}tr"):
        cells = []
        for tc in tr.findall(f"{NS}tc"):
            cells.append(["".join(x.text for x in p.iter(NS + "t") if x.text).strip()
                          for p in tc.findall(f"{NS}p")])
        rows.append(cells)
    return rows


_TS_START = re.compile(r"^(\d+):(\d{2})")


def _parse_table_layout(docx):
    """Layouts C1 (4 cols: Timestamp/Speaker/English/Malayalam) and C2 (3 cols, the 3rd
    holding both language lines). A row with no leading timestamp is a header row
    (including a stray wrapped header cell) -- skipped without special-casing. Event
    rows (phone ringing, etc.) have '-- ' em-dash as the speaker -- skipped regardless
    of column count, since there's no real speech to train on."""
    rows = _table_rows(docx)
    if not rows:
        return []
    out = []
    for row in rows:
        if len(row) < 3:
            continue
        m = _TS_START.match(" ".join(row[0]).strip())
        if not m:
            continue   # header row
        speaker_cell = " ".join(row[1]).strip()
        if speaker_cell == "—":
            continue   # event row -- a description, not speech
        t = int(m.group(1)) * 60 + int(m.group(2))
        speaker = _norm_speaker(speaker_cell)
        texts = ([" ".join(row[2]).strip(), " ".join(row[3]).strip()] if len(row) >= 4
                 else [p.strip() for p in row[2] if p.strip()])
        src, en = _split_en_mal(texts)
        if src:
            out.append({"t": t, "speaker": speaker, "lang": "native", "text": src})
        if en:
            out.append({"t": t, "speaker": speaker, "lang": "en", "text": en})
    return out


_LAYOUT_B_HEADER = re.compile(r"^\[(\d+):(\d{2})\s*[-–]\s*\d+:\d{2}\]\s*(.+)$")

# A minority of Layout B rows hold more than one speaker's words -- found via a real
# verbatim dump of 9 calls (call_24/27/29/30/31/32/33/34/36) before writing this, not
# guessed. Two distinct patterns, both confirmed from real paragraphs:
#   Pattern 1 (single-speaker header): the OTHER speaker's short reply sits bracketed
#     inside the main speaker's paragraph, e.g. (Customer: "Yes, yes."). These are real
#     spoken words at that point in time, so stripped down to just the words, in place
#     -- not dropped, since the words really were said and Whisper should still learn
#     to transcribe them; only the document's labelling/quoting convention is removed.
#   Pattern 2 (two-speaker header, e.g. "Customer / Agent"): the paragraph is several
#     "Speaker: text" pieces joined by " / ", each piece's OWN label giving its speaker
#     -- piece order can differ from the header's own order (confirmed: call_32 04:22's
#     header says "Customer / Agent" but the text starts with "Agent:").
_LAYOUT_B_TWO_SPK_HEADER = re.compile(r"^(agent|customer|caller)\s*/\s*(agent|customer|caller)$", re.I)
_LAYOUT_B_PIECE_EN = re.compile(r"^(Agent|Customer|Caller)\s*:\s*(.*)$", re.I)
_LAYOUT_B_PIECE_MAL = re.compile(r"^(ഏജന്റ്|കസ്റ്റമർ)\s*:\s*(.*)$")
# A source typo can drop the " / " before a label, leaving a stray "Agent:"/"Customer:"
# mid-piece (confirmed in call_32 05:18). Inside two-speaker rows ONLY, strip such a
# mid-text label but keep the words after it -- they were still spoken, and segment.py
# trains on the English text, not the speaker attribution, so the exact split doesn't
# matter for the target. Scoped to two-speaker rows so ordinary prose containing a
# word like "Customer:" elsewhere isn't touched.
_LAYOUT_B_MIDTEXT_LABEL_EN = re.compile(r"\s*\b(?:Agent|Customer|Caller)\s*:\s*", re.I)
_LAYOUT_B_MIDTEXT_LABEL_MAL = re.compile(r"\s*(?:ഏജന്റ്|കസ്റ്റമർ)\s*:\s*")
_LAYOUT_B_INTERJECTION_EN = re.compile(r'\(\s*(?:Agent|Customer|Caller)\s*:\s*"(.*?)"\s*\)', re.I)
_LAYOUT_B_INTERJECTION_MAL = re.compile(r'\(\s*(?:ഏജന്റ്|കസ്റ്റമർ)\s*:\s*"(.*?)"\s*\)')
_MAL_SPK = {"ഏജന്റ്": "agent", "കസ്റ്റമർ": "customer"}


def _strip_interjections(en, mal):
    en = _LAYOUT_B_INTERJECTION_EN.sub(r"\1", en)
    mal = _LAYOUT_B_INTERJECTION_MAL.sub(r"\1", mal)
    return re.sub(r"\s{2,}", " ", en).strip(), re.sub(r"\s{2,}", " ", mal).strip()


def _parse_layout_b(body):
    """Layout B: 3 paragraphs per turn -- "[MM:SS - MM:SS] Speaker", "English: ...",
    "Malayalam: ...", always in that exact order. An event row's "speaker" is a bracketed
    marker like "[Ringing]" -- its English/Malayalam lines describe the sound, not
    speech, so the whole group of 3 is skipped. See the two-speaker-row patterns noted
    above _LAYOUT_B_TWO_SPK_HEADER."""
    out = []
    i = 0
    while i + 2 < len(body):
        m = _LAYOUT_B_HEADER.match(body[i].strip())
        if not m:
            i += 1
            continue
        t = int(m.group(1)) * 60 + int(m.group(2))
        speaker_text, en_para, mal_para = m.group(3).strip(), body[i + 1].strip(), body[i + 2].strip()
        i += 3
        if speaker_text.startswith("["):
            continue   # event row, e.g. [Ringing]
        en = re.sub(r"(?i)^English:\s*", "", en_para).strip()
        mal = re.sub(r"(?i)^Malayalam:\s*", "", mal_para).strip()
        if _LAYOUT_B_TWO_SPK_HEADER.match(speaker_text):
            for piece in re.split(r"\s*/\s*", mal):
                pm = _LAYOUT_B_PIECE_MAL.match(piece.strip())
                if pm and pm.group(2).strip():
                    _, mtxt = _strip_interjections("", pm.group(2))
                    mtxt = _LAYOUT_B_MIDTEXT_LABEL_MAL.sub(" ", mtxt).strip()
                    if mtxt:
                        out.append({"t": t, "speaker": _MAL_SPK.get(pm.group(1), "customer"),
                                    "lang": "native", "text": mtxt})
            for piece in re.split(r"\s*/\s*", en):
                pe = _LAYOUT_B_PIECE_EN.match(piece.strip())
                if pe and pe.group(2).strip():
                    etxt, _ = _strip_interjections(pe.group(2), "")
                    etxt = _LAYOUT_B_MIDTEXT_LABEL_EN.sub(" ", etxt).strip()
                    if etxt:
                        out.append({"t": t, "speaker": _norm_speaker(pe.group(1)),
                                    "lang": "en", "text": etxt})
            continue
        speaker = _norm_speaker(speaker_text)
        en, mal = _strip_interjections(en, mal)
        if mal:
            out.append({"t": t, "speaker": speaker, "lang": "native", "text": mal})
        if en:
            out.append({"t": t, "speaker": speaker, "lang": "en", "text": en})
    return out


_LAYOUT_A_LINE = re.compile(r"^\d+:\d{2}\s*-\s*\d+:\d{2}\s*(.*)$")
_LAYOUT_A_SPK = re.compile(r"^\|\s*(Agent|Customer|Caller)\s*:\s*(.*)$", re.I)
_LAYOUT_A_OE = re.compile(r"Original:\s*(.*?)\s*English:\s*(.*)$", re.I | re.S)


def _parse_layout_a(body):
    """Layout A: one paragraph per turn -- "MM:SS - MM:SS | Speaker:Original: ...
    English: ..." (spacing around the colons and before "English:" both vary). A line
    with no "|" at all is a pure event ("(Phone ringing)"); a line with a speaker but
    only a parenthetical note ("Agent:(Laughs)") has no Original:/English: pair to
    extract, so it's skipped rather than guessed at."""
    out = []
    for p in body:
        p = p.strip()
        tm = _TS_START.match(p)
        if not tm:
            continue
        rest = _LAYOUT_A_LINE.match(p)
        if not rest:
            continue
        rest = rest.group(1).strip()
        if rest.startswith("("):
            continue   # pure event, no speaker
        sm = _LAYOUT_A_SPK.match(rest)
        if not sm:
            continue
        body_txt = sm.group(2).strip()
        if body_txt.startswith("("):
            continue   # speaker present, but only a note e.g. "(Laughs)"
        oe = _LAYOUT_A_OE.search(body_txt)
        if not oe:
            continue
        t = int(tm.group(1)) * 60 + int(tm.group(2))
        speaker = _norm_speaker(sm.group(1))
        native, en = oe.group(1).strip(), oe.group(2).strip()
        if native:
            out.append({"t": t, "speaker": speaker, "lang": "native", "text": native})
        if en:
            out.append({"t": t, "speaker": speaker, "lang": "en", "text": en})
    return out


_LAYOUT_D_HEADER_STRIP = re.compile(r"^.*?(?=\d+:\d{2}\s*[-–]\s*\d+:\d{2})", re.S)
_LAYOUT_D_ROW = re.compile(r"(\d+):(\d{2})\s*[-–]\s*\d+:\d{2}\s*(Agent|Customer|Caller|—)", re.I)


def _parse_layout_d(body):
    """Layout D: a table whose row/cell boundaries are gone from the source text itself
    (not a paras() artifact -- it really is flattened in the docx). Normally 3 paragraphs
    per row (fused "MM:SS-MM:SSSpeaker" header, then its 2 content lines as separate
    paragraphs), EXCEPT paragraph 0, which has the document's header text AND sometimes
    more than one row's header run together with no paragraph break at all (observed:
    an event row's single content line glued directly between two timestamp markers).

    Joining all paragraphs with a sentinel and matching timestamp markers across the
    WHOLE joined string (not paragraph-by-paragraph) handles both cases with one pass:
    a normal paragraph boundary still shows up as a sentinel in the content between two
    markers; a same-paragraph run stays glued with no sentinel, and splitting on the
    sentinel degrades gracefully to a single content string either way."""
    if not body:
        return []
    body = list(body)
    body[0] = _LAYOUT_D_HEADER_STRIP.sub("", body[0], count=1)
    SENT = "\x00"
    joined = SENT.join(body)
    matches = list(_LAYOUT_D_ROW.finditer(joined))
    out = []
    for i, m in enumerate(matches):
        speaker_raw = m.group(3)
        if speaker_raw == "—":
            continue   # event row
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(joined)
        content = [seg.strip() for seg in joined[start:end].split(SENT) if seg.strip()]
        t = int(m.group(1)) * 60 + int(m.group(2))
        speaker = _norm_speaker(speaker_raw)
        src, en = _split_en_mal(content[:2])
        if src:
            out.append({"t": t, "speaker": speaker, "lang": "native", "text": src})
        if en:
            out.append({"t": t, "speaker": speaker, "lang": "en", "text": en})
    return out


def parse_any_transcript(docx, body):
    """Each docx is consistently ONE layout throughout, so detect from the file's own
    structure and dispatch -- trying the newer layouts first (each has a distinctive,
    cheap-to-check signature), falling back to the original parse_turns() unchanged for
    anything that matches none of them."""
    table_turns = _parse_table_layout(docx)
    if table_turns:
        return table_turns
    if body and _LAYOUT_B_HEADER.match(body[0].strip()):
        turns = _parse_layout_b(body)
        if turns:
            return turns
    if body and body[0].strip().startswith("Timestamp"):
        turns = _parse_layout_d(body)
        if turns:
            return turns
    if body and re.match(r"^\d+:\d{2}\s*-\s*\d+:\d{2}\s*[(|]", body[0].strip()):
        turns = _parse_layout_a(body)
        if turns:
            return turns
    return parse_turns(body)


# Known-bad source data (not a parser problem): call_34 and call_35 carry the IDENTICAL
# transcript despite different-length audio (227s vs 323s) -- one has the wrong .docx
# attached. Excluded until the Drive source is checked; re-including needs confirming
# which (if either) is actually correct, not just un-commenting this.
SKIP_CALLS = {"call_35"}


def main():
    dataset, seen_docx = [], set()

    # ---- 1. per-call folders: exactly one audio + one docx ----
    for folder in sorted(p for p in SRC.rglob("*") if p.is_dir()):
        auds = [p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT]
        docs = [p for p in folder.iterdir() if p.suffix.lower() in (".docx", ".txt")]
        if len(auds) != 1 or len(docs) != 1:
            continue
        rec, docx = auds[0], docs[0]
        rel = folder.relative_to(SRC)
        cid = re.sub(r"[^a-z0-9]+", "_", str(rel).lower()).strip("_")
        if cid in SKIP_CALLS:
            print(f"!! skip {folder.name}: known-bad source (see SKIP_CALLS)"); continue
        try:
            body = [p for p in paras(docx) if not HDR_RE.match(p)]
        except Exception as e:
            print(f"!! skip {folder.name}: bad docx ({type(e).__name__})"); continue
        turns = parse_any_transcript(docx, body)
        ref = ref_text(turns) if turns else " ".join(body).strip()   # fallback: unlabeled transcript
        if not ref:
            print(f"!! skip {folder.name}: empty transcript"); continue
        dataset.append({
            "id": cid, "group": rel.parts[0] if rel.parts else "root",
            "lang": lang_from_path(rec, folder), "audio": str(rec),
            "duration_s": round(duration_s(rec), 1), "ref_en": ref, "turns": turns,
        })
        seen_docx.add(docx.resolve())

    # ---- 2. combined docx with `Call N - M:SS` markers (original Nexora set) ----
    for nex in SRC.rglob("*.docx"):
        if nex.resolve() in seen_docx or not re.search(r"1-2-3-4-5", nex.name):
            continue
        pool = [p for p in nex.parent.iterdir() if p.suffix.lower() in AUDIO_EXT]
        dur = {a: duration_s(a) for a in pool}
        parts = re.split(r"(?i)call\s*(\d+)\s*[–\-]\s*(\d+:\d+)", "\n".join(paras(nex)))
        for i in range(1, len(parts), 3):
            num, mmss = parts[i], parts[i + 1]
            body = re.sub(r"(?i)^\s*mins?\b\s*", "", parts[i + 2] if i + 2 < len(parts) else "")
            turns = parse_turns([ln.strip() for ln in body.split("\n") if ln.strip()])
            m, s = mmss.split(":"); target = int(m) * 60 + int(s)
            rec = min(pool, key=lambda a: abs(dur[a] - target), default=None)
            if rec is not None and abs(dur[rec] - target) > 12:
                rec = None
            dataset.append({
                "id": f"nexora_{num}", "group": "nexora", "lang": "ml",
                "audio": str(rec) if rec else None,
                "duration_s": round(dur[rec], 1) if rec else None,
                "marker": mmss, "ref_en": ref_text(turns), "turns": turns,
            })

    (OUT / "dataset.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- report ----
    with_audio = [e for e in dataset if e["audio"]]
    mins = sum(e["duration_s"] for e in with_audio) / 60
    print(f"built {len(dataset)} entries ({len(with_audio)} with audio, {mins:.1f} min) -> {OUT/'dataset.json'}\n")
    print(f"{'id':30} {'lang':5} {'dur_s':>7} {'turns':>5} {'ref_chars':>9}  audio")
    for e in dataset:
        a = Path(e["audio"]).name if e["audio"] else "** NO AUDIO **"
        print(f"{e['id'][:30]:30} {str(e.get('lang') or '?'):5} {str(e.get('duration_s') or ''):>7} "
              f"{len(e['turns']):>5} {len(e['ref_en']):>9}  {a}")
    miss = [e["id"] for e in dataset if not e["audio"]]
    if miss:
        print("\n!! no audio:", miss)
    langs = {}
    for e in with_audio:
        langs[e.get("lang") or "?(assume ml)"] = langs.get(e.get("lang") or "?(assume ml)", 0) + 1
    print("by language (with audio):", langs)


if __name__ == "__main__":
    main()
