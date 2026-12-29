"""V2 correctness (playground restoration): minimal interchangeable IndicTrans2 translator adapter.
Verifies index-alignment, honest unresolved gaps (no fabricated fallback), FLORES mapping, the
explicit missing-sidecar error, and that it is SELECTABLE via config without displacing the Qwen
default or English passthrough. Sidecar HTTP is mocked — no network, no model, no download."""
import io
import json
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation.base import TranslationItem  # noqa: E402
from backend.engines.translation.indictrans2 import FLORES, IndicTrans2Translator  # noqa: E402
from backend.engines.translation import router  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _fake_http(response_items):
    """Patch urllib.request.urlopen to return a sidecar-shaped JSON body."""
    body = json.dumps({"items": response_items}).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    return mock.patch("urllib.request.urlopen", return_value=_Resp(body))


def _tr():
    t = IndicTrans2Translator()
    t._endpoint = "http://sidecar:8081"      # pretend provisioned (no real load/network)
    return t


def test_missing_sidecar_is_explicit():
    t = IndicTrans2Translator()
    t._endpoint = ""
    try:
        t.translate([TranslationItem(i=0, text="hola", src_lang="hi")])
        raise AssertionError("expected RuntimeError when sidecar URL unset")
    except RuntimeError as e:
        ck("INDICTRANS2_SIDECAR_URL" in str(e), f"clear config error: {e}")


def test_index_aligned_and_flores_sent():
    items = [TranslationItem(i=0, text="ஒன்று", src_lang="ta"),
             TranslationItem(i=1, text="ரெண்டு", src_lang="ta")]
    captured = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _Resp(json.dumps({"items": [{"i": 1, "text": "two"}, {"i": 0, "text": "one"}]}).encode())

    with mock.patch("urllib.request.urlopen", _urlopen):
        out = _tr().translate(items)
    ck([o.i for o in out] == [0, 1], "output order follows input (not sidecar order)")
    ck(out[0].text == "one" and out[1].text == "two", "index-aligned by i, not position")
    ck(all(o.engine == "indictrans2" for o in out), "engine tagged")
    ck(captured["payload"]["items"][0]["src_lang"] == FLORES["ta"], "src mapped to FLORES code")
    ck(captured["payload"]["tgt_lang"] == "eng_Latn", "tgt mapped to FLORES English")


def test_missing_item_is_unresolved_not_fabricated():
    items = [TranslationItem(i=0, text="a", src_lang="hi"), TranslationItem(i=1, text="b", src_lang="hi")]
    with _fake_http([{"i": 0, "text": "alpha"}]):          # sidecar omitted i=1
        out = _tr().translate(items)
    ck(out[0].text == "alpha" and not out[0].warnings, "present item resolved")
    ck(out[1].text == "" and "translation_unresolved" in out[1].warnings[0], "missing item → honest gap")


def test_whole_call_failure_is_transient():
    import urllib.error
    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        out = _tr().translate([TranslationItem(i=0, text="x", src_lang="ml")])
    ck(out[0].text == "" and out[0].warnings[0].startswith("translation_unresolved:transient"),
       "sidecar down → transient unresolved (retry-worthy), no fabrication")


def test_registered_and_selectable_without_displacing_default():
    ck("indictrans2" in router._TRANSLATORS, "registered in the router")
    ck(router.DEFAULT_TRANSLATION_ROUTES["_default"] == "ollama_qwen", "Qwen stays the DEFAULT route")
    ck(router.DEFAULT_TRANSLATION_ROUTES["en"] == "passthrough", "English stays passthrough")
    # with the candidate-E override, non-English routes to indictrans2 but English is still passthrough
    items = [TranslationItem(i=0, text="hi", src_lang="en"), TranslationItem(i=1, text="ஒன்று", src_lang="ta")]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate",
                           return_value=[router.TranslationOut(i=1, text="one", engine="indictrans2")]):
        out = router.translate_items(items, overrides={"_default": "indictrans2"})
    byi = {o.i: o for o in out}
    ck(byi[0].engine == "passthrough" and byi[0].text == "hi", "English bypassed the model")
    ck(byi[1].engine == "indictrans2" and byi[1].text == "one", "non-English used the selected engine")


def test_quality_gate_applied_to_indictrans2_output():
    # M6: a quality-failing sidecar output (untranslated Malayalam echo) must become unresolved, NOT accepted
    items = [TranslationItem(i=0, text="നമസ്കാരം", src_lang="ml"),
             TranslationItem(i=1, text="ഒന്ന്", src_lang="ml")]
    with _fake_http([{"i": 0, "text": "Hello everyone"}, {"i": 1, "text": "നമസ്കാരം"}]):
        out = _tr().translate(items)
    ck(out[0].text == "Hello everyone" and not out[0].warnings, "clean English accepted")
    ck(out[1].text == "" and out[1].warnings[0].startswith("translation_unresolved:quality"),
       f"non-English echo rejected by the shared gate: {out[1]}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("indictrans2 adapter tests OK")
