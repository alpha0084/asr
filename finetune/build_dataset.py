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
    # audio filename first ("Mal - ...", "Malayalam_Call_001..."); then any ancestor
    # folder named for a language ("drive-drop/malayalam/Call 1/<uuid>.mp3" -> ml).
    lg = lang_from_name(rec.name)
    if lg:
        return lg
    try:
        parts = folder.relative_to(SRC).parts
    except ValueError:
        parts = folder.parts
    for part in parts:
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




def main():
    dataset, seen_docx = [], set()

    # ---- 1. per-call folders: exactly one audio + one docx ----
    for folder in sorted(p for p in SRC.rglob("*") if p.is_dir()):
        auds = [p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT]
        docs = [p for p in folder.iterdir() if p.suffix.lower() in (".docx", ".txt")]
        if len(auds) != 1 or len(docs) != 1:
            continue
        rec, docx = auds[0], docs[0]
        try:
            body = [p for p in paras(docx) if not HDR_RE.match(p)]
        except Exception as e:
            print(f"!! skip {folder.name}: bad docx ({type(e).__name__})"); continue
        turns = parse_turns(body)
        ref = ref_text(turns) if turns else " ".join(body).strip()   # fallback: unlabeled transcript
        if not ref:
            print(f"!! skip {folder.name}: empty transcript"); continue
        rel = folder.relative_to(SRC)
        cid = re.sub(r"[^a-z0-9]+", "_", str(rel).lower()).strip("_")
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
