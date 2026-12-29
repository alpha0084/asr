"""M6 + M7: shared translation-quality gate. M7 — valid numeric FORMATTING must not be rejected
(thousands separators, Indian grouping, decimals, currency, spoken numbers, dates, phone numbers), while
genuine numeric corruption still fails. M6 — the SAME gate is applied by both Qwen and IndicTrans2."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation.quality import (  # noqa: E402
    translation_quality, _spoken_values, _numbers_preserved, _digit_values, looks_repetitive)


def ck(c, m):
    if not c:
        raise AssertionError(m)


def ok(src, out, why):
    o, r = translation_quality(src, out)
    ck(o, f"should PASS ({why}): {src!r}→{out!r} rejected as {r}")


def bad(src, out, reason, why):
    o, r = translation_quality(src, out)
    ck(not o and r == reason, f"should FAIL as {reason} ({why}): {src!r}→{out!r} got ({o},{r})")


# ---- M7: valid numeric formatting passes ----
def test_thousands_separator():
    ok("bill is 9847 rupees", "The bill is 9,847 rupees.", "comma thousands separator")


def test_indian_digit_grouping():
    ok("amount 123456", "The amount is 1,23,456.", "Indian lakh grouping")


def test_decimals_and_currency():
    ok("pay 1500.50", "Please pay ₹1,500.50.", "currency symbol + decimal grouping")
    ok("rate 3.14 percent", "The rate is 3.14 percent.", "decimal unchanged")


def test_spoken_numbers():
    ok("deposit 50000", "Deposit fifty thousand.", "50000 spelled out")
    ok("call 25 times", "Call twenty-five times.", "25 spelled hyphenated")
    ok("balance 9847", "balance of nine thousand eight hundred forty-seven", "full spelled form")


def test_dates_and_phone():
    ok("meet on 12 05 2026", "Meet on 12/05/2026.", "date fields kept (12, 05, 2026 as tokens)")
    ok("number 9876543210", "Call 9876543210 now.", "phone digits preserved intact")
    # NOTE: regrouping a contiguous phone across a space ('9876543210' → '98765 43210') is a DOCUMENTED
    # unsupported case under token-aware matching (two tokens vs one); not an N4 defect.


def test_unchanged_latin_source_passes():
    ok("OK sir", "OK sir", "already-English source, unchanged is correct (not an echo failure)")
    ok("Ravi called", "Ravi called", "English passthrough")


# ---- N4: token-aware — equivalent formatting passes, numerical CHANGE fails ----
def test_time_representations_equivalent():
    ok("meeting at 9.30", "Meeting at 9:30.", "9.30 ≡ 9:30 (time punctuation)")


def test_range_representations_equivalent():
    ok("5-10 people", "5 to 10 people.", "5-10 ≡ '5 to 10' (range)")


def test_month_name_date_equivalent():
    ok("on 12/05/2026", "on 12 May 2026", "05 ⇄ May (bounded month-name equivalence)")


def test_script_digits():
    ok("१५ रुपये", "15 rupees", "Devanagari 15 ⇄ ascii 15")


def test_numerical_change_rejected_token_aware():
    bad("pay 5 now", "Pay 15 now.", "numeric_mismatch", "5→15: 5 is a token, not a substring of 15")
    bad("count 50", "Count 500.", "numeric_mismatch", "50→500")
    bad("it is 10.5", "It is 105.", "numeric_mismatch", "10.5→105")


# ---- N3: repetition rejected for both engines ----
def test_token_run_repetition_rejected():
    bad("ഹലോ", "no " * 30, "repetition", "'no no no…' token loop")


def test_phrase_repetition_rejected():
    bad("ബിൽ", ("the bill is ready " * 40).strip(), "repetition", "'the bill is ready' ×40 phrase loop")


def test_legitimate_repeats_pass():
    ck(not looks_repetitive("yes yes I agree, pay the bill and call back later today please"),
       "a couple of legitimate repeats must not trip the detector")
    ok("ശരി", "Okay okay, I will pay the bill tomorrow morning for sure.", "mild repeats are fine")


# ---- genuine corruption still fails (don't weaken) ----
def test_dropped_number_fails():
    bad("transfer 9847 now", "Transfer the money now.", "numeric_mismatch", "number dropped")


def test_wrong_number_fails():
    bad("pay 9847", "Pay 9834.", "numeric_mismatch", "digits corrupted")


def test_wrong_script_still_fails():
    bad(" നമസ്കാരം", "നമസ്കാരം ok", "mixed_script", "Malayalam letters in English output")


def test_nonlatin_echo_still_fails():
    # a non-Latin source returned verbatim is a real echo failure (caught as 'unchanged' since it IS an echo)
    bad("നമസ്കാരം", "നമസ്കാരം", "unchanged", "untranslated non-Latin echo")


def test_empty_fails():
    bad("ഹലോ", "", "empty", "no output")


def test_spoken_values_parser():
    ck(_spoken_values("fifty thousand") == {50000}, "fifty thousand")
    ck(50 in _spoken_values("he paid fifty rupees and left"), "fifty in a sentence")
    ck(_spoken_values("one lakh twenty three thousand four hundred fifty six") == {123456}, "lakh grouping")
    ck(_numbers_preserved("a 100 b 200", "a hundred b two hundred"), "two separate spelled numbers")


# ---- M6: both engines share the gate ----
def test_both_engines_use_shared_gate():
    import backend.engines.translation.ollama_translator as oll
    import backend.engines.translation.indictrans2 as it2
    from backend.engines.translation import quality
    # Qwen imports the shared function (aliased); IndicTrans2 calls it inside translate()
    ck(oll._translation_quality is quality.translation_quality, "Qwen uses the shared gate")
    ck("translation_quality" in Path(it2.__file__).read_text(), "IndicTrans2 invokes the shared gate")
    ck("ne" in it2.FLORES and "sa" in it2.FLORES, "ne/sa added to FLORES (M6)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("translation-quality (M6/M7) tests OK")
