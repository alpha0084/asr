"""Regression tests for translation reliability (offline — stubbed Qwen responses, no Ollama).

Covers the diarization-failure data loss: truncated/malformed JSON, missing IDs, duplicate IDs,
partial-batch failure, and total failure — asserting valid translations are preserved, missing ones
are retried smaller/singly, and unresolved segments carry an explicit warning (never fabricated).
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation.base import TranslationItem  # noqa: E402
from backend.engines.translation.ollama_translator import OllamaTranslator, _est_output_tokens  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _ids(prompt):
    return [int(m) for m in re.findall(r"'i':\s*(\d+)", prompt)]


def _translator(policy):
    t = OllamaTranslator()
    t._client = object()                       # skip load()
    t._chat_json = lambda prompt: policy(_ids(prompt))
    return t


def _items(n):
    return [TranslationItem(i=10 + k, text=f"word{k}", src_lang="ml") for k in range(n)]


def _ok(ids, drop=(), empty=(), dup=False):
    items = [{"i": k, "text": f"T{k}"} for k in ids if k not in drop]
    for k in empty:
        if k in ids:
            items.append({"i": k, "text": ""})
    if dup and ids:
        items.append({"i": ids[0], "text": "DUP"})
    return {"items": items}


def test_truncation_retries_down_to_singletons():
    # a too-big batch "truncates" (raises); singletons succeed → everything resolves via split-retry.
    def policy(ids):
        if len(ids) > 1:
            raise ValueError("truncated JSON")
        return _ok(ids)
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(all(out[i].text.startswith("T") for i in (10, 11, 12)), f"all resolved via retry: {out}")
    ck(all(not out[i].warnings for i in (10, 11, 12)), "no warnings when fully resolved")


def test_total_failure_no_fabrication():
    def policy(ids):
        raise ValueError("malformed")
    out = {o.i: o for o in _translator(policy).translate(_items(2))}
    for i in (10, 11):
        ck(out[i].text == "", f"no fabricated translation on total failure: {out[i]}")
        ck(any("translation_unresolved" in w for w in out[i].warnings), f"explicit warning: {out[i]}")


def test_missing_ids_retried():
    # the multi-batch response omits sub id 1; the singleton retry returns it.
    def policy(ids):
        return _ok(ids, drop=() if len(ids) == 1 else (1,))
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[11].text == "T1" and not out[11].warnings, f"missing id recovered by retry: {out[11]}")


def test_duplicate_ids_ignored():
    def policy(ids):
        return _ok(ids, dup=True)
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[10].text == "T0", f"duplicate id → first kept, no crash: {out[10]}")
    ck(all(not out[i].warnings for i in (10, 11, 12)), "no warnings with dup present")


def test_partial_batch_preserved_and_completed():
    # first multi call returns 0 and 2 valid but 1 EMPTY (missing); singleton retry fills 1.
    def policy(ids):
        if len(ids) == 1:
            return _ok(ids)
        return _ok([k for k in ids if k != 1], empty=(1,) if 1 in ids else ())
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[10].text == "T0" and out[12].text == "T2", "valid segments preserved from partial response")
    ck(out[11].text == "T1" and not out[11].warnings, "missing/empty segment retried and completed")


def test_output_token_budget_splits_batches():
    # est output-token budget forces multiple batches even under the window-count cap.
    big = "x " * 2000                          # ~4000 chars → est output tokens well over budget
    subs = [(k, k, 0, big) for k in range(5)]
    batches = list(OllamaTranslator()._batches(subs))
    ck(len(batches) > 1, f"large outputs split into multiple batches: {[len(b) for b in batches]}")
    ck(_est_output_tokens(big) > 0, "output-token estimate is positive")


if __name__ == "__main__":
    for fn in (test_truncation_retries_down_to_singletons, test_total_failure_no_fabrication,
               test_missing_ids_retried, test_duplicate_ids_ignored,
               test_partial_batch_preserved_and_completed, test_output_token_budget_splits_batches):
        fn()
    print("translation reliability regression tests OK")
