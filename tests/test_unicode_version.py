"""Each syntax uses the Unicode version of the engine it imitates
(``unicode_data.UNICODE_VERSIONS``): re2 (google-re2 1.1) has Unicode 15.1,
the Oniguruma of Hugging Face tokenizers 0.23 has 16.0.  The expected
results were checked with both libraries.
"""

from __future__ import annotations

import unicodedata

import pytest

from emx_regex_cgen import PatternError, generate
from emx_regex_cgen import unicode_data as ud
from tests._support import build_matcher, run_matcher

GARAY_A = chr(0x10D50)  # Garay (U+10D40..U+10D8F) is new in Unicode 16.0.
AHOM_RA = chr(0x1171E)  # Mn in Unicode 15.1, Mc in 16.0.
TJE, TJE_SMALL = chr(0x1C89), chr(0x1C8A)  # Cyrillic TJE, new in 16.0.

# (pattern, subject, re2 result, oniguruma result)
CASES = [
    (r"\p{L}", GARAY_A, False, True),
    (r"\p{Mn}", AHOM_RA, True, False),
    (r"\p{Mc}", AHOM_RA, False, True),
    (r"(?i)\x{1c89}", TJE_SMALL, False, True),
    (r"(?i)[\x{1c8a}]", TJE, False, True),
]


@pytest.mark.parametrize("syntax", ["re2", "oniguruma"])
@pytest.mark.parametrize(("pattern", "subject", "re2", "onig"), CASES)
def test_version_per_syntax(pattern, subject, re2, onig, syntax, tmp_path) -> None:
    exe = build_matcher(pattern, tmp_path, syntax=syntax)
    assert run_matcher(exe, subject, tmp_path) is (onig if syntax == "oniguruma" else re2)


# Oniguruma's LC is Lu | Ll | Lt (re2 has no LC).
@pytest.mark.parametrize(("subject", "expected"), [("a", True), ("ǅ", True), ("ª", False)])
def test_cased_letter(subject: str, expected: bool, tmp_path) -> None:
    exe = build_matcher(r"\p{LC}", tmp_path, syntax="oniguruma")
    assert run_matcher(exe, subject, tmp_path) is expected


def test_new_script_names() -> None:
    generate(r"\p{Garay}", syntax="oniguruma")
    with pytest.raises(PatternError, match="Garay"):
        generate(r"\p{Garay}")


def test_unknown_version() -> None:
    with pytest.raises(ValueError, match="no Unicode data for version '15.0.0'"):
        ud.resolve_property("L", "15.0.0")


@pytest.mark.parametrize("version", sorted(set(ud.UNICODE_VERSIONS.values())))
def test_tables_match_unicodedata(version: str) -> None:
    """The embedded general categories and simple folds agree with the
    Python ``unicodedata`` of the same Unicode version."""
    if unicodedata.unidata_version != version:
        pytest.skip(f"Python has Unicode {unicodedata.unidata_version}")
    for cat in ("Lu", "Ll", "Lt", "Mn", "Mc", "Nd", "Cn", "Co"):
        ours = {cp for lo, hi in ud.resolve_property(cat, version) for cp in range(lo, hi + 1)}
        theirs = {cp for cp in range(0x110000) if unicodedata.category(chr(cp)) == cat}
        assert ours == theirs, cat
    folds = ud.simple_folds(version)
    for cp in range(0x110000):
        full = chr(cp).casefold()
        if len(full) == 1:
            assert folds.get(cp, cp) == ord(full), hex(cp)
