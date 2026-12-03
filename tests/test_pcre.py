"""Tests for ``syntax="pcre"``: patterns read as PCRE2 reads them in UTF
mode.

The expected results were recorded with PCRE2 10.46 (``libpcre2-8``, a
full match: ``PCRE2_ANCHORED | PCRE2_ENDANCHORED``).
"""

from __future__ import annotations

import pytest

from emx_regex_cgen import PatternError, generate
from tests._support import build_matcher, run_matcher

LS = chr(0x2028)  # LINE SEPARATOR
IDEO_SPACE = chr(0x3000)

CASES = [
    # $ (not multi-line): the end of the input, or before a final "\n".
    ("a$", "", "a", True),
    ("a$\\n", "", "a\n", True),
    ("a$\\n", "", "a\nb", False),
    ("a$\\n$", "", "a\n", True),
    ("a$\\n\\n", "", "a\n\n", False),
    ("(?m)a$\\n\\n", "", "a\n\n", True),
    # ^ (multi-line): not after a "\n" that ends the input.
    ("a\\n^", "m", "a\n", False),
    ("a\\n^b", "m", "a\nb", True),
    ("^", "m", "", True),
    ("a\\n^\\n", "m", "a\n\n", True),
    # \s includes VT; \h is horizontal, \v vertical white space.
    ("\\s", "", "\x0b", True),
    ("[\\s]", "", "\x0b", True),
    ("\\S", "", "\x0b", False),
    ("[^\\S]", "", "\x0b", True),
    ("\\v", "", "\x0b", True),
    ("\\v", "", "\x85", True),
    ("\\v", "", "v", False),
    ("[\\v]", "", LS, True),
    ("\\V", "", "\n", False),
    ("\\V", "", "a", True),
    ("\\h", "", "\xa0", True),
    ("\\h", "", IDEO_SPACE, True),
    ("\\h", "", "\n", False),
    ("[\\H]", "", "\t", False),
    ("[\\Ha]", "", "b", True),
    # Quantifiers: {,n} is {0,n}; blanks around the numbers.
    ("a{,2}", "", "aa", True),
    ("a{,2}", "", "aaa", False),
    ("a{ 1 , 2 }", "", "aa", True),
    ("a{\t2}", "", "aa", True),
    ("a{,}", "", "a{,}", True),
    ("a{ , }", "", "a{ , }", True),
    ("a{,2}?b", "", "b", True),
    # Flag x is extended mode: Pattern_White_Space and "#" comments up to
    # "\n" are skipped (not in a class); "+?" may be split by a blank.
    (" a b # c\n d", "x", "abd", True),
    ("a\x0bb" + LS + "c", "x", "abc", True),
    ("a#c\x85b", "x", "a", True),
    ("[a b]", "x", " ", True),
    ("a\\ b", "x", "a b", True),
    ("a +?b", "x", "aab", True),
    ("(?x) a", "", "a", True),
    ("(?-x: a)", "x", " a", True),
]


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(("pattern", "flags", "subject", "expected"), CASES)
def test_full_match(
    pattern: str, flags: str, subject: str, expected: bool, engine: str, tmp_path
) -> None:
    exe = build_matcher(pattern, tmp_path, engine=engine, flags=flags, syntax="pcre")
    assert run_matcher(exe, subject, tmp_path) is expected


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("a++", "possessive quantifier is not supported"),
        ("(?x)a+ +", "possessive quantifier is not supported"),
        ("a{1,2}+", "possessive quantifier is not supported"),
        (r"\p{Greek}", r"script property \\p\{Greek\} is not supported with syntax 'pcre'"),
    ],
)
def test_pattern_errors(pattern: str, message: str) -> None:
    with pytest.raises(PatternError, match=message):
        generate(pattern, syntax="pcre")


def test_option_errors() -> None:
    with pytest.raises(ValueError, match="syntax 'pcre' requires encoding='utf8'"):
        generate("a", syntax="pcre", encoding="bytes")


@pytest.mark.parametrize(
    ("pattern", "flags", "subject"), [("a{,2}", "", "a{,2}"), (" a", "x", " a")]
)
def test_re2_unchanged(pattern: str, flags: str, subject: str, tmp_path) -> None:
    """The PCRE readings do not leak into the default syntax: there
    "{,2}" is literal text and flag x is ignored."""
    exe = build_matcher(pattern, tmp_path, flags=flags)
    assert run_matcher(exe, subject, tmp_path)
    with pytest.raises(PatternError):
        generate(r"\h")
