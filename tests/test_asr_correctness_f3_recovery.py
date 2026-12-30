"""F3: Arm-E router recovery. IndicTrans2 stays primary; its NON-transient rejects (repetition /
mixed-script / unsupported) are recovered through the existing Qwen translator, Qwen output is
quality-validated, valid results merge by original id (order preserved), and anything Qwen also fails
stays honestly unresolved. Transient outages are NOT masked by Qwen. Stubs both translators — no net/GPU."""
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation import router  # noqa: E402
from backend.engines.translation.base import TranslationItem, TranslationOut  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _items(specs):
    # specs: list of (text, src_lang)
    return [TranslationItem(i=i, text=t, src_lang=s, speaker="S%d" % (i % 2))
            for i, (t, s) in enumerate(specs)]


OV = {"_default": "indictrans2"}   # arm E routing: non-English → indictrans2


def test_non_transient_rejects_recovered_by_qwen():
    items = _items([("ok native", "ml"), ("rep native", "ml"), ("mixed native", "ml")])
    # IndicTrans2: item0 fine; item1 repetition reject; item2 mixed-script reject
    it2_out = [TranslationOut(i=0, text="all good", engine="indictrans2"),
               TranslationOut(i=1, text="", engine="indictrans2",
                              warnings=["translation_unresolved:quality:repetition"]),
               TranslationOut(i=2, text="", engine="indictrans2",
                              warnings=["translation_unresolved:quality:mixed_script"])]
    qwen_out = [TranslationOut(i=1, text="recovered one", engine="ollama_qwen"),
                TranslationOut(i=2, text="recovered two", engine="ollama_qwen")]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2_out), \
         mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", return_value=qwen_out):
        out = router.translate_items(items, overrides=OV)
    by = {o.i: o for o in out}
    ck([o.i for o in out] == [0, 1, 2], "order/ids preserved")
    ck(by[0].engine == "indictrans2" and by[0].text == "all good", "primary success untouched")
    ck(by[1].text == "recovered one" and by[1].engine == "ollama_qwen_fallback", f"item1 recovered: {by[1]}")
    ck(by[2].text == "recovered two", "item2 recovered")
    ck(all("translation_recovered:indictrans2->qwen" in (by[i].warnings or []) for i in (1, 2)),
       "recovery is tagged (not silent)")
    ck(not any("translation_unresolved" in w for w in by[1].warnings), "resolved item drops the unresolved marker")


def test_transient_rejects_not_sent_to_qwen():
    items = _items([("native", "ml")])
    it2_out = [TranslationOut(i=0, text="", engine="indictrans2",
                              warnings=["translation_unresolved:transient:URLError"])]
    called = {"qwen": False}
    def _q(group, tgt_lang="en"):
        called["qwen"] = True
        return [TranslationOut(i=g.i, text="should not happen", engine="ollama_qwen") for g in group]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2_out), \
         mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", side_effect=_q):
        out = router.translate_items(items, overrides=OV)
    ck(called["qwen"] is False, "a transient outage must NOT be masked by Qwen (retry the service instead)")
    ck(out[0].text == "" and "transient" in out[0].warnings[0], "transient reject preserved for retry")


def test_qwen_also_fails_stays_unresolved():
    items = _items([("native", "ml")])
    it2_out = [TranslationOut(i=0, text="", engine="indictrans2",
                              warnings=["translation_unresolved:quality:repetition"])]
    qwen_out = [TranslationOut(i=0, text="", engine="ollama_qwen",
                              warnings=["translation_unresolved:window_0:hard"])]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2_out), \
         mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", return_value=qwen_out):
        out = router.translate_items(items, overrides=OV)
    ck(out[0].text == "" and any("translation_unresolved" in w for w in out[0].warnings),
       "Qwen also failed → honest unresolved, no fabrication")


def test_qwen_bad_quality_output_rejected():
    items = _items([("നമസ്കാരം", "ml")])
    it2_out = [TranslationOut(i=0, text="", engine="indictrans2",
                              warnings=["translation_unresolved:quality:mixed_script"])]
    # Qwen returns a non-empty but wrong-script output → the explicit quality gate must reject it
    qwen_out = [TranslationOut(i=0, text="നമസ്കാരം", engine="ollama_qwen")]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2_out), \
         mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", return_value=qwen_out):
        out = router.translate_items(items, overrides=OV)
    ck(out[0].text == "" and out[0].engine == "indictrans2", "unvalidated Qwen fallback output is not accepted")


def test_qwen_default_route_has_no_recovery():
    # when Qwen IS the primary (default routing), there is no non-Qwen primary → no recovery pass
    items = _items([("native", "ml")])
    q_out = [TranslationOut(i=0, text="", engine="ollama_qwen",
                            warnings=["translation_unresolved:window_0:hard"])]
    calls = {"n": 0}
    def _q(group, tgt_lang="en"):
        calls["n"] += 1
        return q_out
    with mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", side_effect=_q):
        out = router.translate_items(items)       # no override → ollama_qwen default
    ck(calls["n"] == 1, "Qwen called once; no recovery re-run when Qwen is already the primary")
    ck(out[0].text == "", "Qwen reject stands")


def test_english_passthrough_never_recovered():
    items = _items([("hello", "en"), ("native", "ml")])
    it2_out = [TranslationOut(i=1, text="hi there", engine="indictrans2")]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2_out):
        out = router.translate_items(items, overrides=OV)
    by = {o.i: o for o in out}
    ck(by[0].engine == "passthrough" and by[0].text == "hello", "English passthrough untouched")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("F3 recovery tests OK")
