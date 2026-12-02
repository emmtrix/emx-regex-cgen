from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from emx_regex_cgen import PatternError, generate
from tests._support import build_matcher, run_matcher


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(
    "pattern,flags,input_data,expected",
    [
        ("a(?<ONE>b)c(?<TWO>d)e", "", "abcde", True),
        ("a(?<ONE>b)c(?<TWO>d)e", "", "abxde", False),
        ("a(?i)b", "", "ab", True),
        ("a(?i)b", "", "aB", True),
        ("a(?i)b", "", "AB", False),
        ("((?-i)[[:lower:]])[[:lower:]]", "i", "aB", True),
        ("((?-i)[[:lower:]])[[:lower:]]", "i", "Ab", False),
        ("(a.b(?s)c.d|x.y)p.q", "", "a+bc\ndp+q", True),
        ("(a.b(?s)c.d|x.y)p.q", "", "a\nbc\ndp+q", False),
        (r"a\Q\Eb", "", "ab", True),
        (r"\Q\E", "", "", True),
        (r"ab\Cde", "", b"abXde", True),
        (r"ab\Cde", "", b"ab\x80de", True),
        (r"a\x{d800}b", "", b"a\xed\xa0\x80b", False),
        (r"\777", "", "\u01ff", True),
        (r"(?i:A{1,}\6666666666)", "", "A\u01b66666666", True),
        # An inline flag lasts until the end of its group, including the
        # alternatives after it, and never leaks out of a group or repeat.
        ("a(?i)b|c", "", "C", True),
        ("x|(?i)y|z", "", "Z", True),
        ("(?i)a(?-i)b|c", "", "C", False),
        ("(?:a(?i))b", "", "aB", False),
        ("(?:a(?i)b){2}", "", "aBAB", False),
        ("(?:a(?i)b){2}", "", "aBaB", True),
        ("(?:a(?i)b)*c", "", "abC", False),
        ("(?:(?i)a|b)c", "", "BC", False),
        ("(?:(?i)a|b)c", "", "Bc", True),
        # Anchors inside the pattern are real assertions, not no-ops; (?m)
        # makes ^ and $ also match around a newline.
        ("a$b", "", "ab", False),
        ("a^b", "", "ab", False),
        (r"a\Ab", "", "ab", False),
        (r"a\zb", "", "ab", False),
        ("(a|$)b", "", "b", False),
        ("x*$y*", "", "xy", False),
        ("x*$y*", "", "xx", True),
        ("a$\n", "", "a\n", False),
        ("(?m)a$\n", "", "a\n", True),
        ("(?m)a$\n^b", "", "a\nb", True),
        ("a$\n^b", "m", "a\nb", True),
        ("(?m)a$\n^b", "", "a\nxb", False),
        ("(?m)(?:^a\n)*", "", "a\na\n", True),
        ("(?:^a)*", "", "aa", False),
        ("a?^b", "", "b", True),
        ("a?^b", "", "ab", False),
        (r"\ba$", "", "a", True),
        # POSIX classes exist only inside a bracket expression.
        ("[:alpha:]", "", "a", True),
        ("x[:digit:]", "", "x:", True),
        ("x[:digit:]", "", "x5", False),
        ("[^[:alpha:]]", "", "5", True),
        ("[[:^alpha:]x]", "", "x", True),
        # Escapes and ranges that stay valid.
        (r"[\d-z]", "", "-", True),
        (r"(?-U)a", "", "a", True),
        (r"\177", "", "\x7f", True),
        (r"[\012]", "", "\n", True),
        (r"a{,2}", "", "a{,2}", True),
        # A quantifier after \Q...\E repeats its last character only.
        (r"a\Qbc\E*", "", "abccc", True),
        (r"a\Qbc\E*", "", "abcbc", False),
        (r"\Qab\E{2}", "", "abb", True),
        (r"a\Q\E{2}", "", "aa", True),
        # Free-spacing mode: blanks and comments may precede a quantifier.
        ("(?x)a *", "", "aaa", True),
        ("(?x)a {2}", "", "aa", True),
        ("(?x)a {2}", "", "a{2}", False),
        ("(?x)a #c\n *", "", "aa", True),
        # "(?)" is an empty flag group; Unicode letters make a group name.
        ("(?)a", "", "a", True),
        ("(?P<\u00e9>a)", "", "a", True),
        # "*/" and "/*" in the pattern must not break the comment in the C file.
        ("a*/b", "", "aa/b", True),
        ("a/*b*/", "", "a//bb/", True),
    ],
)
def test_re2_compat_features(
    pattern: str,
    flags: str,
    input_data: str | bytes,
    expected: bool,
    engine: str,
    tmp_path: Path,
) -> None:
    exe = build_matcher(pattern, tmp_path, flags=flags, engine=engine)
    assert run_matcher(exe, input_data, tmp_path) is expected


def test_comment_escapes_invisible_controls(tmp_path: Path) -> None:
    """Bidirectional controls, C1 controls and line separators in the
    pattern are escaped in the comment: gcc rejects the first with
    -Werror=bidi-chars, and all of them garble the comment in an editor."""
    pattern = "a\u202eb\u2066c\u2069\x85\u2028d"
    code = generate(pattern).render()
    assert r'"a\u202eb\u2066c\u2069\x85\u2028d"' in code
    assert not any(ch in code for ch in pattern if ch not in "abcd")
    src = tmp_path / "bidi.c"
    src.write_text(code, encoding="utf-8")
    subprocess.run(
        ["gcc", "-c", "-Wall", "-Werror", "-Werror=bidi-chars=any", "-o", str(tmp_path / "bidi.o"),
         str(src)],
        check=True,
    )


def test_pcaret_unicode_property_compiles() -> None:
    generate(r"\p{^Lu}", flags="i")


@pytest.mark.parametrize(
    "pattern,message",
    [
        (r"[\z]", "bad escape"),
        (r"[\Z]", "bad escape"),
        (r"(?<=a)b", "look-behind is not supported"),
        (r"(?<!a)b", "look-behind is not supported"),
        (r"a(?=\bb)", "start anchor or word boundary inside look-ahead is not supported"),
        (r"a(?!b(?=^c))", "start anchor or word boundary inside look-ahead is not supported"),
        (r"(?i)*", "nothing to repeat"),
        (r"a(?i){2}", "nothing to repeat"),
        (r"[[:foo:]]", "unknown POSIX class"),
        # Unknown letter/digit escapes are errors, not the letter itself.
        (r"\h", r"bad escape \\h"),
        (r"[\R]", r"bad escape \\R"),
        (r"\Z", r"bad escape \\Z"),
        (r"[\b]", r"bad escape \\b"),
        (r"[\1]", r"bad escape \\1"),
        ("\\é", "bad escape"),
        (r"\x-a", "bad escape"),
        (r"\x{ 41}", "bad escape"),
        # Repetition and range errors re2 reports.
        (r"a{2,1}", "min greater than max"),
        (r"a*{2}", "bad repetition operator"),
        (r"a{2}{3}", "bad repetition operator"),
        ("(?x)a* *", "bad repetition operator"),
        (r"(?P<>a)", "bad capture group name"),
        (r"(?<a-b>a)", "bad capture group name"),
        (r"a**", "bad repetition operator"),
        (r"a{2}*", "bad repetition operator"),
        (r"\Q\E*", "nothing to repeat"),
        (r"a{99999999999}", "repetition number is too large"),
        (r"[z-a]", "bad character class range"),
        (r"[a-\d]", "bad character class range"),
        (r"(?i-)a", "nothing after -"),
        (r"[a-[:digit:]]", "bad character class range"),
    ],
)
def test_rejected_patterns(pattern: str, message: str) -> None:
    with pytest.raises(PatternError, match=message) as info:
        generate(pattern)
    assert isinstance(info.value, re.error)


# The parser-only verbose flag follows the same scoping as (?i); re2 has no
# (?x), so expected values come from the ``regex`` module.
@pytest.mark.parametrize(
    "pattern,input_data,expected",
    [
        ("a(?x) b c|d e", "abc", True),
        ("a(?x) b c|d e", "de", True),
        ("a(?x) b c|d e", "d e", False),
        ("(?:a(?x) b)c d", "abc d", True),
        ("(?:a(?x) b)c d", "abcd", False),
    ],
)
def test_verbose_flag_scoping(
    pattern: str, input_data: str, expected: bool, tmp_path: Path
) -> None:
    exe = build_matcher(pattern, tmp_path)
    assert run_matcher(exe, input_data, tmp_path) is expected


# Character classes whose UTF-8 automaton must exclude or fold non-ASCII
# code points: negated classes over 3- and 4-byte UTF-8 (astral planes),
# negated items inside negated classes, and case folding of ranges and
# properties.  Expected values were taken from re2.
@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(
    "pattern,flags,input_data,expected",
    [
        (r"[^\p{S}]", "", "\U0001F642", False),
        (r"[^\p{S}]", "", "a", True),
        (r"\P{S}", "", "\U0001F642", False),
        (r"\P{L}", "", "\U0001D400", False),
        (r"\P{L}", "", "\U0001F642", True),
        (r"[a\P{L}]", "", "\U00010400", False),
        (r"[^\p{N}]", "", "\U0001D7D9", False),
        (r"[^一-龥]", "", "中", False),
        (r"[^一-龥]", "", "a", True),
        (r"[^\x{800}-\x{FFFF}]", "", "ु", False),
        (r"[^\x{800}-\x{FFFF}]", "", "߿", True),
        (r"[^\x{1F600}-\x{1F64F}]", "", "\U0001F642", False),
        (r"[^\x{1F600}-\x{1F64F}]", "", "\U0001F680", True),
        ("[^\U0001F642]", "", "\U0001F642", False),
        ("[^\U0001F642]", "", "\U0001F680", True),
        (r"[^\x{10000}-\x{10FFFF}]", "", "\U00010000", False),
        (r"[^\x{10000}-\x{10FFFF}]", "", "￿", True),
        (r"[^\P{L}]", "", "é", True),
        (r"[^\P{L}]", "", " ", False),
        (r"[^\S]", "", "é", False),
        (r"[^\S]", "", "\t", True),
        (r"[^\D]", "", "٣", False),
        (r"[^\W]", "", "ä", False),
        (r"[^\x{10400}]", "i", "\U00010428", False),
        (r"[^\x{10400}]", "i", "a", True),
        (r"\p{Lu}", "i", "a", True),
        (r"\P{Lu}", "i", "a", False),
        (r"[^\p{Lu}]", "i", "a", False),
        (r"[Ⰰ-Ⱞ]", "i", "ⰰ", True),
        (r"[^Ⰰ-Ⱞ]", "i", "ⰰ", False),
        (r"[^k]", "i", "K", False),
        (r"\W", "i", "ſ", False),
        # Alternatives of the DeepSeek-V3 and cl100k pre-tokenizer regexes.
        (r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+", "", "\U0001F642we", False),
        (r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+", "", " we", True),
        (r"[^\r\n\p{L}\p{N}]?\p{L}+", "", "\U0001D400bc", True),
        (r"[^\r\n\p{L}\p{N}]?\p{L}+", "", "\U0001F642bc", True),
    ],
)
def test_utf8_class_complement_and_folding(
    pattern: str,
    flags: str,
    input_data: str,
    expected: bool,
    engine: str,
    tmp_path: Path,
) -> None:
    try:
        exe = build_matcher(pattern, tmp_path, flags=flags, engine=engine)
    except ValueError as exc:
        if engine == "bitnfa" and "positions (limit:" in str(exc):
            pytest.skip(str(exc))
        raise
    assert run_matcher(exe, input_data, tmp_path) is expected
