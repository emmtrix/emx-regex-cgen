"""Tests for scan mode (``generate(..., scan=True)``): ``<prefix>_find``.

The generated ``main()`` prints every match the way Oniguruma's iterator
finds them; the tests turn the matches into the pieces of Hugging Face's
``Split(pattern, behavior="isolated")`` and compare them with pieces
recorded from the ``tokenizers`` library.  The regexes of real
``tokenizer.json`` files are not tested here: ``tools/support_status.py``
reports them in ``data/support_status.md``.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from emx_regex_cgen import DFAStateLimitExceeded, generate
from emx_regex_cgen.cli import main as cli_main
from emx_regex_cgen.scan import compile_scan

# (pattern, subject, pieces in characters) from tokenizers 0.23.3; the
# patterns are compiled with syntax "oniguruma".
HF_CASES = [
    # Leftmost-first: the first alternative that matches, not the longest.
    ("a|ab", "abab", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("ab|a", "aba", [(0, 2), (2, 3)]),
    # Empty matches split the text but are no pieces.
    ("a*", "baab", [(0, 1), (1, 3), (3, 4)]),
    ("b|", "abc", [(0, 1), (1, 2), (2, 3)]),
    ("|a", "aa", [(0, 1), (1, 2)]),
    ("x?", "ab", [(0, 1), (1, 2)]),
    # Lazy quantifiers.
    ("a??", "aa", [(0, 1), (1, 2)]),
    ("a*?b", "aab", [(0, 3)]),
    ("a{2,3}?", "aaaaa", [(0, 2), (2, 4), (4, 5)]),
    ("(?:a|b)*?c", "abac", [(0, 4)]),
    # Look-ahead: a match is confirmed after it ended.
    (r"\s+(?!\S)|\s+", "a   b  ", [(0, 1), (1, 3), (3, 4), (4, 5), (5, 7)]),
    ("(?=b)", "abab", [(0, 1), (1, 3), (3, 4)]),
    ("a(?=bc)|ab", "abcabd", [(0, 1), (1, 3), (3, 5), (5, 6)]),
    ("a+(?!b)", "aaab aa", [(0, 2), (2, 5), (5, 7)]),
    # Look-aheads decided only far after the match: evaluated where they
    # are entered (check states).
    ("a(?=b*c)|b", "abbcab abbbb",
     [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6), (6, 8), (8, 9), (9, 10), (10, 11), (11, 12)]),
    (r"\d{1,3}(?=(?:\d{3})*(?!\d))", "1234567 12 12345",
     [(0, 1), (1, 4), (4, 7), (7, 8), (8, 10), (10, 11), (11, 13), (13, 16)]),
    (r"\A\d{1,2}(?=(?:\d{3})+\z)|\d+", "12345", [(0, 2), (2, 5)]),
    (r"\A\d{1,2}(?=(?:\d{3})+\z)|\d+", "123456", [(0, 6)]),
    ("x(?!y*z)", "xyyz xyy x", [(0, 5), (5, 6), (6, 9), (9, 10)]),
    # Word boundaries between Unicode word characters (\w, with "²") and
    # others, also in a look-ahead and at the start of the search.
    ("\\b\\w+\\b", "x \u00e9t\u2014a\u00b2 _",
     [(0, 1), (1, 2), (2, 4), (4, 5), (5, 7), (7, 8), (8, 9)]),
    (r"\d{1,3}(?=(?:\d{3})*\b)", "1234567 12a 12345",
     [(0, 1), (1, 4), (4, 7), (7, 12), (12, 14), (14, 17)]),
    ("(?i:\\bl|qu)'", "l'a \u00e9l'b Qu'x", [(0, 2), (2, 9), (9, 12), (12, 13)]),
    ("\\B.", "ab \u00e9\u00e9 \u2014\u2014",
     [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 8)]),
    # Look-behinds of one character or anchor, also at the start of the
    # search after a multi-byte character and under (?i).
    ("(?<=\\w)'(?=\\w)", "l'a \u00b2'b \u00e9'x 'y z'",
     [(0, 1), (1, 2), (2, 5), (5, 6), (6, 9), (9, 10), (10, 17)]),
    (r"(?<![\d.,])\d+", "a12 3.45 ,6 \u00e97",
     [(0, 1), (1, 3), (3, 4), (4, 5), (5, 13), (13, 14)]),
    ("(?=.)|(?<!^)$", "ab\n\ncd\n", [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (6, 7)]),
    (r"(?<!\n)^.", "ab\ncd", [(0, 1), (1, 5)]),
    ("(?<=\u00e9)x+|y", "\u00e9xx axx \u00e9x y",
     [(0, 1), (1, 3), (3, 9), (9, 10), (10, 11), (11, 12)]),
    ("(?i)(?<=k)a", "Ka ka \u212aa ba",
     [(0, 1), (1, 2), (2, 4), (4, 5), (5, 7), (7, 8), (8, 11)]),
    # Three classes (\w, "\u00b2", "\u2014") in the mask of the character before.
    ("(?<=\u00b2)\\Ba|(?<=\u2014)\\B.", "\u00b2a \u2014\u2014 a\u2014x \u00e9\u00b2a",
     [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (6, 12), (12, 13)]),
    # \G: where the search started (after an empty match: one character on).
    (r"\A\p{Nd}{3}|\G\p{Nd}{3}", "1234\u066167a89012 345", [(0, 3), (3, 6), (6, 17)]),
    (r"\G(?:a|)", "aab \u00e9a", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
    (r"(?<!\G)a|b", "aab ba", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
    # (?>X) of matches of one length (ERNIE's digit groups, with 3 for 510).
    (r"\p{Nd}{1,3}(?=(?>\p{Nd}{3})*(?:\P{Nd}|$))|\G\p{Nd}{3}", "1234567 89\u0661\u0662 x12",
     [(0, 1), (1, 4), (4, 7), (7, 8), (8, 9), (9, 12), (12, 14), (14, 16)]),
    # \n of a group of one character (Nemotron-Parse: runs of one punctuation).
    (r"""[\(\)\[\]\{\}]|([!"\#\$%\&'\*\+,\-\./:;<=>\?\\\^_`\|\~])\1*""",
     "a!!?..-(x)--- ~~\u00e9**",
     [(0, 1), (1, 3), (3, 4), (4, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 13), (13, 14),
      (14, 16), (16, 17), (17, 19)]),
    # An iteration that matched the empty string leaves the loop.
    ("(?:b?|a)+", "ba", [(0, 1), (1, 2)]),
    ("(?:b*|a)+", "bba", [(0, 2), (2, 3)]),
    ("(?:b?|a)+?c", "bac", [(0, 3)]),
    # Anchors see the whole input, not just the text after the start.
    ("^a", "a\na", [(0, 1), (1, 2), (2, 3)]),
    (r"\Aa", "a\na", [(0, 1), (1, 3)]),
    (r"a\z", "a\na", [(0, 2), (2, 3)]),
    (r"\s+$", "a \nb \n", [(0, 1), (1, 2), (2, 4), (4, 6)]),
    # Multi-byte characters.
    ("é|中+", "aé中中b", [(0, 1), (1, 2), (2, 4), (4, 5)]),
    (".", "中é", [(0, 1), (1, 2)]),
]


def _build(pattern: str, tmp_path: Path, name: str = "scan", **kwargs) -> Path:
    src = tmp_path / f"{name}.c"
    exe = tmp_path / name
    src.write_text(generate(pattern, scan=True, emit_main=True, **kwargs).render())
    comp = subprocess.run(
        ["gcc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(src)],
        capture_output=True,
    )
    assert comp.returncode == 0, comp.stderr.decode(errors="replace")
    return exe


def _matches(exe: Path, data: bytes) -> list[tuple[int, int]]:
    out = subprocess.run([str(exe), data], capture_output=True, check=True).stdout
    pairs = (line.split() for line in out.decode().splitlines())
    return [(int(start), int(end)) for start, end in pairs]


def _pieces(matches: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    """HF ``isolated`` split: matches and the gaps between them, none empty."""
    out = []
    prev = 0
    for start, end in matches:
        out += [(prev, start), (start, end)]
        prev = end
    out.append((prev, length))
    return [p for p in out if p[0] != p[1]]


def _char_offsets(text: str, pieces):
    pos = {len(text[:i].encode()): i for i in range(len(text) + 1)}
    return [(pos[a], pos[e]) for a, e in pieces]


UNITS = pytest.mark.parametrize("unit", ["byte", "codepoint"])


@UNITS
@pytest.mark.parametrize(("pattern", "subject", "expected"), HF_CASES)
def test_hf_split(pattern: str, subject: str, expected, unit: str, tmp_path: Path) -> None:
    exe = _build(pattern, tmp_path, syntax="oniguruma", unit=unit)
    data = subject.encode()
    assert _char_offsets(subject, _pieces(_matches(exe, data), len(data))) == expected


# (pattern, subject, matches) from the regex module: Oniguruma has no (?U).
@pytest.mark.parametrize(
    ("pattern", "subject", "expected"),
    [
        ("(?U)a+", "aaa", [(0, 1), (1, 2), (2, 3)]),
        ("(?U)a+?", "aaa", [(0, 3)]),
        ("(?U)(?:ab|a)(?-U:b*)c?", "abbbc", [(0, 4)]),
        ("(?U:a{1,3})a{1,3}", "aaaaa", [(0, 4)]),
    ],
)
@UNITS
def test_ungreedy_flag(pattern: str, subject: str, expected, unit: str, tmp_path: Path) -> None:
    exe = _build(pattern, tmp_path, unit=unit)
    assert _matches(exe, subject.encode()) == expected


def test_bytes_encoding(tmp_path: Path) -> None:
    # Without UTF-8, matches may start inside a multi-byte character.
    exe = _build(r"[\x80-\xbf]", tmp_path, encoding="bytes")
    assert _matches(exe, "aé".encode()) == [(2, 3)]
    exe = _build(r"[\x80-\xbf]|.", tmp_path, name="utf8")
    assert _matches(exe, "aé".encode()) == [(0, 1), (1, 3)]


def test_find_from_and_options(tmp_path: Path) -> None:
    """Call <prefix>_find directly, with alphabet compression and row dedup."""
    code = generate(
        r"\bab|a(?!c)",
        scan=True,
        prefix="tok",
        alphabet_compression="yes",
        row_dedup="yes",
    ).render()
    harness = tmp_path / "harness.c"
    harness.write_text(
        code
        + r"""
#include <stdio.h>
int main(void) {
    const char *s = "xab ac ab";
    size_t start = 99, end = 99;
    for (size_t from = 0; from <= 10; from++) {
        bool found = tok_find(s, 9, from, &start, &end);
        printf("%d %zu %zu\n", found, found ? start : 0, found ? end : 0);
    }
    return 0;
}
"""
    )
    exe = tmp_path / "harness"
    subprocess.run(
        ["gcc", "-std=c99", "-Wall", "-Werror", "-o", str(exe), str(harness)], check=True
    )
    lines = subprocess.run([str(exe)], capture_output=True, check=True).stdout.decode().split("\n")
    # "xab": no word boundary before "a", so a(?!c) matches "a" at 1.
    assert lines[:11] == [
        "1 1 2", "1 1 2", "1 7 9", "1 7 9", "1 7 9", "1 7 9", "1 7 9", "1 7 9",
        "0 0 0", "0 0 0", "0 0 0",
    ]


def test_find_search_start(tmp_path: Path) -> None:
    """\\G holds at the first position <prefix>_find tries: *from*, or the
    next character boundary after it."""
    code = generate(r"\Ga", scan=True, syntax="oniguruma").render()
    harness = tmp_path / "harness.c"
    harness.write_text(
        code
        + r"""
#include <stdio.h>
int main(void) {
    const char *s = "aab\xc3\xa9" "a";
    size_t start = 99, end = 99;
    for (size_t from = 0; from <= 6; from++) {
        bool found = regex_find(s, 6, from, &start, &end);
        printf("%d %zu %zu\n", found, found ? start : 0, found ? end : 0);
    }
    return 0;
}
"""
    )
    exe = tmp_path / "harness"
    subprocess.run(
        ["gcc", "-std=c99", "-Wall", "-Werror", "-o", str(exe), str(harness)], check=True
    )
    lines = subprocess.run([str(exe)], capture_output=True, check=True).stdout.decode().split()
    assert [tuple(lines[i : i + 3]) for i in range(0, len(lines), 3)] == [
        ("1", "0", "1"), ("1", "1", "2"), ("0", "0", "0"), ("0", "0", "0"),
        ("1", "5", "6"), ("1", "5", "6"), ("0", "0", "0"),
    ]


def test_dfa_labels() -> None:
    dfa = compile_scan("a|ab")
    assert dfa["match_back"][0] == dfa["eoi_back"][0] == 0
    assert len(dfa["initial"]) == 257 and len(set(dfa["initial"])) == 1
    # After "a" and one more byte the match is final: a terminal state.
    assert dfa["first_terminal"] == dfa["num_states"] - 1
    assert not any(s == dfa["first_terminal"] for s, _ in dfa["transitions"])
    # A state that only matches at the end of the input is not terminal.
    dfa = compile_scan(r"a\z")
    assert dfa["first_terminal"] == dfa["num_states"]


def test_metadata_and_api() -> None:
    code = generate("a+", scan=True).render()
    assert re.search(r"\* scan: +leftmost-first\n", code)
    assert "bool regex_find(const char *input, size_t len, size_t from," in code
    assert "regex_match(" not in code


def test_errors() -> None:
    with pytest.raises(ValueError, match="scan requires engine 'dfa' or 'auto'"):
        generate("a", scan=True, engine="bitnfa")
    with pytest.raises(ValueError, match="early_exit does not apply to scan"):
        generate("a", scan=True, early_exit=True)
    # No bitnfa fallback in scan mode.
    with pytest.raises(DFAStateLimitExceeded):
        generate("(a|b)*a(a|b)(a|b)(a|b)", scan=True, max_dfa_states=8)
    # More look-aheads at one position than a check state evaluates.
    many = "|".join(f"(?=x*{c})" for c in "abcdefg")
    with pytest.raises(ValueError, match="more than 6 look-aheads to check at one position"):
        compile_scan(f"(?:{many})x")
    # More look-behind classes than the mask of the character before holds.
    many = "|".join(f"(?<={c})x" for c in "abcdefg")
    with pytest.raises(ValueError, match="more than 6 different look-behind classes"):
        compile_scan(many, syntax="oniguruma")
    # A look-behind that is never built.
    assert compile_scan("(?:(?<=a)b){0}c", syntax="oniguruma")["num_states"] > 1


def test_check_states() -> None:
    # Decided within a byte: a tentative match, no check state.
    dfa = compile_scan(r"\s+(?!\S)|\s+")
    assert dfa["checks"] == {} and dfa["lookaheads"] == []
    # Decided only at the "c": the look-ahead is checked where it is
    # entered, by check states 1 .. len(checks), which read no byte.
    dfa = compile_scan("a(?=b*c)|b")
    assert len(dfa["lookaheads"]) == 1 and dfa["checks"]
    assert sorted(dfa["checks"]) == list(range(1, len(dfa["checks"]) + 1))
    for s, (las, targets) in dfa["checks"].items():
        assert las == (0,) and len(targets) == 2
        assert not any(src == s for src, _ in dfa["transitions"])


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main(["a|ab", "--scan"])
    assert "bool regex_find(" in capsys.readouterr().out
    with pytest.raises(SystemExit) as info:
        cli_main(["a", "--scan", "--engine", "bitnfa"])
    assert info.value.code == 1
    assert "scan requires engine" in capsys.readouterr().err
