"""Tests for ``syntax="oniguruma"``: patterns read as Hugging Face
tokenizers' Oniguruma (Ruby syntax) reads them.

The scan cases were recorded with ``tokenizers`` 0.23.3:
``Split(Regex(pattern), "isolated")`` pieces in characters.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from emx_regex_cgen import PatternError, generate
from emx_regex_cgen.cli import main as cli_main
from tests._support import build_matcher, run_matcher
from tests.test_scan import _build, _char_offsets, _matches, _pieces

HF_CASES = [
    # ^ and $ match at lines; no line starts after a final "\n".
    ("^a", "a\na\n", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("\\n^", "a\n\nb\n", [(0, 1), (1, 2), (2, 3), (3, 5)]),
    ("^\\s*$", "a\n \n\n", [(0, 2), (2, 5)]),
    ("a$", "aa\na", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    # \Z: at the end or before a final "\n".
    ("a\\Z", "a\na\n", [(0, 2), (2, 3), (3, 4)]),
    ("\\Z", "ab\n", [(0, 2), (2, 3)]),
    ("a\\Z", "a\n\n", [(0, 3)]),
    # \h is a hex digit, \N any character but "\n", \O any character;
    # (?m) is dot-all.
    ("\\h+", "x0aF g", [(0, 1), (1, 4), (4, 6)]),
    ("\\H+", "x0aF g", [(0, 1), (1, 4), (4, 6)]),
    ("\\N+", "ab\ncd", [(0, 2), (2, 3), (3, 5)]),
    ("\\O", "a\nb", [(0, 1), (1, 2), (2, 3)]),
    ("(?m).", "a\nb", [(0, 1), (1, 2), (2, 3)]),
    # Quantifiers: x{n}? is an optional x{n}, x{n}+ repeats x{n},
    # {,n} is {0,n}, and a quantifier may follow another.
    ("a{2}?", "baaab", [(0, 1), (1, 3), (3, 4), (4, 5)]),
    ("a{2}??b", "aab", [(0, 3)]),
    ("a{,2}", "baaab", [(0, 1), (1, 3), (3, 4), (4, 5)]),
    ("a{2}+", "aaaaab", [(0, 4), (4, 6)]),
    ("a{1,2}?", "aaa", [(0, 1), (1, 2), (2, 3)]),
    ("a{,}", "a{,}", [(0, 4)]),
    ("a**", "baab", [(0, 1), (1, 3), (3, 4)]),
    ("a{1}{2}", "baaab", [(0, 1), (1, 3), (3, 5)]),
    # Groups and comments.
    ("(?'n'a)b|(?<m>c)", "abc", [(0, 2), (2, 3)]),
    ("a(?#comment)+", "baab", [(0, 1), (1, 3), (3, 4)]),
    ("(?#a\\)b)c", "acb", [(0, 1), (1, 2), (2, 3)]),
    ("(?x) a b # c", "abab", [(0, 2), (2, 4)]),
    # Character escapes.
    ("\\e|\\cA|\\C-b|\\c?", "a\x1b\x01\x02\x7f", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
    ("\\o{141}|\\x4|\\101", "aA\x04b", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    # \uHHHH; unbraced \xHH and octal escapes are bytes of the UTF-8
    # pattern: a sequence of them is one character, a byte that starts
    # none adds nothing to a class (and ends a range of bytes at 0x7F).
    ("\\u00e9+|\\u4e00", "aééb一", [(0, 1), (1, 3), (3, 4), (4, 5)]),
    ("\\xc3\\xa9|\\344\\270\\200", "aé一b", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("[\\xc3\\xa9-\\xc3\\xbf]+", "aéÿb", [(0, 1), (1, 3), (3, 4)]),
    ("[a\\x80]+", "a\x80ab", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("[\\x7f-\\x9f]+", "\x7f\x80\x9fa", [(0, 1), (1, 4)]),
    ("[^\\x80-\\x9f]+", "a\x80\x9fb", [(0, 4)]),
    ("[\\x80-\\u00ff]+", "a\x80ÿĀ", [(0, 1), (1, 3), (3, 4)]),
    # Bytes 0xF5 to 0xFF and byte sequences that are no character (overlong,
    # a surrogate) never match, in a class or not.
    ("\\xff|\\377|\\xc0\\x80|\\xed\\xa0\\x80|a", "ba\xffÿ", [(0, 1), (1, 2), (2, 4)]),
    ("[\\xf5-\\xff\\xc0\\x80b]+", "ab\xffb", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    # Property names: case, spaces, "_" and "-" do not count.
    ("\\p{lowercase letter}+", "aBcd", [(0, 1), (1, 2), (2, 4)]),
    ("\\p{^L}+", "ab12 c", [(0, 2), (2, 5), (5, 6)]),
    ("\\P{^N}+", "ab12 c", [(0, 2), (2, 4), (4, 6)]),
    ("\\p{Greek}+", "aαβb", [(0, 1), (1, 3), (3, 4)]),
    # Character classes.
    ("[\\h-]+", "a-f-g", [(0, 4), (4, 5)]),
    ("[^\\h]+", "a-f-g", [(0, 1), (1, 2), (2, 3), (3, 5)]),
    ("[]a]+", "b]a]c", [(0, 1), (1, 4), (4, 5)]),
    # (?i) with multi-character folds; a bracket class tries itself first,
    # then the folds of its members.
    ("(?i)ss", "sßsss", [(0, 1), (1, 2), (2, 4), (4, 5)]),
    ("(?i)[sß]", "xssx", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("(?i)[\\x{fb00}-\\x{fb06}]", "xffix", [(0, 1), (1, 3), (3, 5)]),
    ("(?i)ss|s", "ßss", [(0, 1), (1, 3)]),
    ("(?i)ß+", "ßssSS ſs", [(0, 5), (5, 6), (6, 8)]),
    ("(?i)st|s", "ﬆﬅst", [(0, 1), (1, 2), (2, 4)]),
    ("(?i)ﬃ|ff", "ffiﬀi", [(0, 3), (3, 4), (4, 5)]),
    # ?+, *+ and ++ are possessive: no backtracking into the repeat
    # ("{n,m}+" is a repeat of a repeat).
    ("a*+b|a", "aaa", [(0, 1), (1, 2), (2, 3)]),
    ("\\s++$|\\s", " \n x", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("x?+y|x", "xy x", [(0, 2), (2, 3), (3, 4)]),
    ("[ab]++|a", "abab", [(0, 4)]),
    ("(\\s)++|\\s", "  a", [(0, 2), (2, 3)]),
    # \w is Unicode; a bare \w also takes "²" and "½", the \w of a class not.
    ("\\w+|[^\\w\\s]+", "a²b ½é·ç_Ⓐ!", [(0, 3), (3, 4), (4, 6), (6, 7), (7, 10), (10, 11)]),
    ("[\\w]+", "a²b ½é·ç_Ⓐ!", [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6), (6, 7), (7, 10), (10, 11)]),
    ("(\\W)url(\\W)", " url!xurl ", [(0, 5), (5, 10)]),
    # Look-aheads may nest and contain end anchors, also \Z (itself a
    # look-ahead) and possessive quantifiers.
    ("a(?=b(?!c))", "abcab", [(0, 3), (3, 4), (4, 5)]),
    ("a(?!(?=b)[bc])", "abacad", [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
    ("a(?=b\\z)|b", "abab", [(0, 1), (1, 2), (2, 3), (3, 4)]),
    ("a(?=b\\Z)", "ab\nab", [(0, 3), (3, 4), (4, 5)]),
    ("a(?=b$)", "abcab\n", [(0, 3), (3, 4), (4, 6)]),
    ("a(?=a?+b)", "aaba", [(0, 1), (1, 2), (2, 4)]),
    # The check is open from its start: R matches only at the end.
    ("a(?!\\z)", "aa\na", [(0, 1), (1, 2), (2, 4)]),
    ("a(?=$)", "aa\na", [(0, 1), (1, 2), (2, 3), (3, 4)]),
]

# Full matches under (?i), from tokenizers: "ss" matches "ß"; a run of
# literals is cut into folds from the left ("sss" is "ß" + "s"), and not
# across a capture, a repeat or a flag change; a bracket class matches the
# folds of its members; a bare \p{..} is not folded.
FOLD_CASES = [
    ("(?i)ss", {"ß": True, "ẞ": True, "SS": True, "ſs": True, "s": False}),
    ("(?i)sss", {"ßs": True, "sß": False, "sss": True}),
    ("(?i)ssss", {"ßß": True, "sßs": False}),
    ("(?i)ffi", {"ﬃ": True, "ﬀi": False, "fﬁ": False, "FFI": True}),
    ("(?i)fffi", {"ﬀﬁ": True, "ﬀfi": True, "ffﬁ": True, "fﬃ": False, "fﬀi": False}),
    ("(?i)ssst", {"ssﬆ": True, "ssﬅ": True, "sßt": False}),
    ("(?i)ß", {"ss": True, "SS": True, "ſſ": True, "ẞ": True, "s": False}),
    ("(?i)ẞS", {"ßs": True, "sss": True}),
    ("(?i)sß", {"ßs": False, "sss": True}),
    ("(?i)fﬁ", {"ﬃ": False, "ffi": True}),
    ("(?i)ﬃ", {"ﬀi": False, "ffi": True}),
    ("(?i)İ", {"i\u0307": True, "i": False}),
    ("(?i)ᾳ", {"αι": True, "ΑΙ": True, "ᾼ": True}),
    ("(?i)(s)s", {"ß": False, "ss": True}),
    ("(?i)(?:s)s", {"ß": True}),
    ("(?i)s(?i)s", {"ß": False, "ss": True}),
    ("(?i)s{2}", {"ß": False, "ss": True}),
    ("(?i)(?=ss)ß", {"ß": True}),
    ("(?i)(?=ß)ss", {"ss": True}),
    ("(?i)[ß]", {"ss": True, "ẞ": True}),
    ("(?i)[s]s", {"ß": False, "ss": True}),
    ("(?i)[^a]", {"ss": False, "ß": True}),
    ("(?i)[ﬅ]", {"ﬆ": True, "st": True}),
    ("(?i)[^ﬅ]", {"ﬆ": False, "a": True}),
    ("(?i)[\\x{fb00}-\\x{fb06}]", {"ffi": True, "st": True, "ff": True}),
    ("[ß]", {"ss": False, "ß": True}),
    ("ß", {"ss": False}),
    ("(?i)\\p{Lu}", {"s": False, "S": True}),
    ("(?i)[\\p{Lu}]", {"s": True}),
    ("(?i)[\\P{Lu}]", {"S": True}),
    ("(?i)\\P{Lu}", {"S": False, "s": True}),
    ("(?i)[^\\P{Lu}]", {"S": False, "s": False}),
    # The whole class is folded once, after nested classes and "&&".
    ("(?i)[a[^x]]", {"X": True, "ss": True}),
    ("(?i)[a-z&&[^a]]", {"A": False, "E": True}),
    ("(?i)[^a-z&&[^b]]", {"B": True, "A": False}),
    ("(?i)[ß&&[^a]]", {"ss": True}),
]


@pytest.mark.parametrize(("pattern", "subject", "expected"), HF_CASES)
def test_hf_split(pattern: str, subject: str, expected, tmp_path: Path) -> None:
    exe = _build(pattern, tmp_path, syntax="oniguruma")
    data = subject.encode()
    assert _char_offsets(subject, _pieces(_matches(exe, data), len(data))) == expected


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(
    ("pattern", "subject", "expected"),
    [
        ("a\\n^b", "a\nb", True),
        ("a\\n^", "a\n", False),  # no line start after a final "\n"
        ("a$\\n", "a\n", True),
        ("a\\Z\\n", "a\n", True),
        ("a\\Z\\n\\n", "a\n\n", False),
        ("a{2}?", "", True),
        ("a{2}?", "a", False),
        ("a{2}?", "aa", True),
        ("(?i:\\h)+", "aF0", True),
        ("(?m:.)", "\n", True),
        # A capture of an anchor may be repeated, unlike "(?:\Z)+".
        ("a(\\Z)+", "a", True),
        ("(^)*a", "a", True),
        ("\\N", "\n", False),
        # A nested class is a union, "&&" an intersection; "[^" negates all.
        ("[a[xy]]", "y", True),
        ("[^a[xy]]", "x", False),
        ("[^a[xy]]", "b", True),
        ("[a-z&&[^aeiou]]", "b", True),
        ("[a-z&&[^aeiou]]", "e", False),
        ("[a-z&&b-y&&[^x]]", "x", False),
        ("[a-z&&b-y&&[^x]]", "y", True),
        ("[^a-z&&[^x]]", "x", True),
        ("[^a-z&&[^x]]", "b", False),
        ("[a&&]", "a", False),  # an empty operand is the empty set
        ("[[a]-z]", "-", True),  # "-" after a nested class is a literal
        ("[a-z&&[^b]-]", "-", False),
        ("[a-&&b]", "-", False),
        ("a*+a", "aa", False),
        ("a?+a", "a", False),
        ("a?+a", "aa", True),
        ("[ab]++", "abba", True),
        ("(?i)ß++", "ssß", True),
        ("\\w", "\u24b6", True),  # circled letters are Other_Alphabetic
        ("\\w", "\u0660", True),
        ("\\w", "\u00b2", True),
        ("[\\w]", "\u00b2", False),
        ("\\W", "\u00bd", False),
        ("[\\W]", "\u00bd", True),
        # Nested look-aheads and end anchors in a look-ahead.
        ("[0-9]{1,3}(?=(?:[0-9]{3})*(?![0-9]))[0-9]*", "1234", True),
        ("[0-9]{2}(?=(?:[0-9]{3})*(?![0-9]))[0-9]*", "1234", False),
        ("a(?=b\\z)b", "ab", True),
        ("a(?=b\\z)b+", "abb", False),
        ("a(?!b\\Z)b\\n", "ab\n", False),
        ("a(?!b\\Z)b\\n\\n", "ab\n\n", True),
        ("a(?=(?!b)|b$)b?", "ab", True),
        # Word boundaries: Unicode word characters (\w, with "²").
        ("a\\b", "a", True),
        ("a\\b.", "a\u2014", True),
        ("a\\b.", "a\u00e9", False),
        ("a\\B.", "a\u00e9", True),
        (".\\b", "\u00b2", True),
        ("\\b.", "\u2014", False),
        ("x(?=\\b)\u00e9", "x\u00e9", False),
        # Look-behinds of one character (none before the input) or anchor.
        ("a(?<=a)b", "ab", True),
        ("a(?<!a)b", "ab", False),
        ("(?<!x)a", "a", True),
        ("(?<=a)a", "a", False),
        (".(?<=\u00e9)", "\u00e9", True),
        (".(?<=\u00e9)", "\u00c9", False),
        ("(?i).(?<=\u00e9)", "\u00c9", True),
        (".(?<!\\w)", "\u00b2", False),
        (".(?<![\\w])", "\u00b2", True),
        ("a(?<!^)$", "a", True),
        ("a\\n(?<!^)", "a\n", True),  # no line start after a final "\n"
        ("a\\n(?<!^)b", "a\nb", False),
        ("a(?<!\\b).", "ab", True),
        ("a(?<!\\b).", "a-", False),
        ("a(?=.(?<=b))b", "ab", True),
        ("a(?=.(?<!b))b", "ab", False),
        # \G: where the search started, the start of a whole match.
        ("\\Ga", "a", True),
        ("a\\G", "a", False),
        ("a|\\Gb", "b", True),
        ("(?<!\\G)a", "a", False),
        ("(?<=\\G)a", "a", True),
        ("a*\\G", "", True),
        ("a*\\G", "a", False),
        # (?>X): matches of one length, or a repeat of one character that
        # takes all it can (a lazy one: as few as it can).
        ("(?>a|b)c", "bc", True),
        ("(?>a\u00e9|bc)d", "a\u00e9d", True),
        ("(?>)a", "a", True),
        ("(?>a*)a", "aa", False),
        ("(?>a?)a", "a", False),
        ("(?>[ab]{2,})b", "abb", False),
        ("(?>a{1,3})a", "aaaa", True),
        ("(?>a{1,3})a", "aaa", False),
        ("(?>(?:ab){1,2}?)ab", "abab", True),
        ("(?>(?:ab){1,2}?)", "abab", False),
        ("(?>(?:a|bc)*?)a", "a", True),
        # \n: a group of one character of a list, then the same character.
        ("(a)\\1", "aa", True),
        ("(a|b)\\1", "ba", False),
        ("(a|b)\\1", "bb", True),
        ("(a)\\1", "aA", False),
        ("(a)(?:\\1)*", "aaa", True),
        ("(a)\\1+", "aaa", True),
        ("((a)\\2)", "aa", True),
        ("(a)(?=\\1)a", "aa", True),
        ("([a-c])(b)\\1\\2", "cbcb", True),
        ("(a)\\10", "a\x08", True),  # octal: there is no group 10
        ("(a)\\1\u0663", "aa\u0663", True),
    ],
)
def test_full_match(pattern: str, subject: str, expected: bool, engine: str, tmp_path) -> None:
    if engine == "bitnfa" and any(x in pattern for x in ("\\w", "\\W", "\\b", "\\B")):
        pytest.skip("Unicode \\w (also of \\b) exceeds the bitnfa position limit, as \\p{L} does")
    exe = build_matcher(pattern, tmp_path, engine=engine, syntax="oniguruma")
    assert run_matcher(exe, subject, tmp_path) is expected


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(("pattern", "subjects"), FOLD_CASES)
def test_case_folding(pattern: str, subjects: dict, engine: str, tmp_path) -> None:
    if engine == "bitnfa" and pattern in (r"(?i)[\P{Lu}]", "(?i)[a[^x]]"):
        pytest.skip("the folds of ~100 class members exceed the bitnfa position limit")
    exe = build_matcher(pattern, tmp_path, engine=engine, syntax="oniguruma")
    assert {s: run_matcher(exe, s, tmp_path) for s in subjects} == subjects


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("[[:alpha:]]", "not supported with syntax 'oniguruma'"),
        (r"\pL", r"bad escape \\p \(use \\p\{...\}\)"),
        (r"\Q", r"bad escape \\Q"),
        (r"\C", r"bad escape \\C"),
        (r"\y", r"bad escape \\y"),
        (r"\K", r"bad escape \\K"),
        (r"\R", r"bad escape \\R"),
        (r"\p{IsLatin}", "unknown Unicode property name"),
        ("(?:ab)*+", "possessive quantifier is only supported on one character or class"),
        ("(?s)a", "unknown extension"),
        ("(?U)a", "unknown extension"),
        ("(?P<n>a)", "unknown extension"),
        ("(?#c)*", "nothing to repeat"),
        ("[a-[x]]", "bad character class range"),
        ("[a[]", "unterminated character set"),
        (r"[\d-z]", "bad character class range"),
        ("(?=^a)", "start anchor or word boundary inside look-ahead is not supported"),
        ("^*", "target of repeat operator is invalid"),
        (r"(?:\Z)+", "target of repeat operator is invalid"),
        ("(?=a)*", "target of repeat operator is invalid"),
        ("(?<=a)*", "target of repeat operator is invalid"),
        ("(?<=ab)", "look-behind is only supported of one character or anchor"),
        ("(?<!a|bc)", "look-behind is only supported of one character or anchor"),
        (r"(?<!\Z)", "look-behind is only supported of one character or anchor"),
        ("(?<=)", "look-behind is only supported of one character or anchor"),
        ("(?=(?<!^))", "start anchor or word boundary inside look-ahead is not supported"),
        (r"(?=\Ga)", "start anchor or word boundary inside look-ahead is not supported"),
        ("(?>a|ab)", "atomic group is only supported of matches of one length"),
        ("(?>(?:ab)*)", "atomic group is only supported of matches of one length"),
        ("(?i)(?>ss)", "atomic group is only supported of matches of one length"),
        ("\\1", "invalid backref number/name"),
        ("(a)\\2", "invalid backref number/name"),
        ("(?<n>a)\\1", "numbered backref/call is not allowed"),
        ("\\1(a)", "back-reference is only supported after its group of one character"),
        ("(a\\1)", "back-reference is only supported after its group of one character"),
        ("(?:(a)|b)\\1", "back-reference is only supported after its group of one character"),
        ("(\\w)\\1", "back-reference is only supported after its group of one character"),
        ("(?i)(a)\\1", "back-reference is only supported after its group of one character"),
        ("([\\x{100}-\\x{13f}])" * 3 + "\\1\\2\\3",
         "back-references expand to more than 4096 alternatives"),
        # A continuation byte outside a class, a lead byte without its
        # continuation bytes, a lead byte followed by no continuation byte.
        (r"\x80", r"bad escape \\x80: invalid code point value"),
        (r"\x9f", r"invalid code point value \(a byte >= 0x80"),
        (r"\xc0", r"bad escape \\xc0: too short multibyte code string"),
        (r"\400", r"bad escape \\400: octal value above 0377"),
        (r"\xc3", r"bad escape \\xc3: too short multibyte code string"),
        (r"[\xc3\x41]", r"bad escape \\xc3\\x41: invalid code point value"),
        (r"\u12", r"bad escape \\u12: invalid code point value"),
        (r"\u{41}", r"bad escape \\u\{41\}: invalid code point value"),
    ],
)
def test_pattern_errors(pattern: str, message: str) -> None:
    with pytest.raises(PatternError, match=message):
        generate(pattern, syntax="oniguruma")


def test_option_errors() -> None:
    with pytest.raises(ValueError, match="flag 'm' is not supported with syntax 'oniguruma'"):
        generate("a", "m", syntax="oniguruma")
    with pytest.raises(ValueError, match="syntax 'oniguruma' requires encoding='utf8'"):
        generate("a", syntax="oniguruma", encoding="bytes")
    with pytest.raises(ValueError, match="syntax must be one of 're2', 'oniguruma', 'pcre'"):
        generate("a", syntax="perl")


def test_re2_unchanged() -> None:
    """The Oniguruma readings do not leak into the default syntax."""
    for pattern in [r"\h", "(?'n'a)", "a**", r"\e", r"\u0041"]:
        with pytest.raises(PatternError):
            generate(pattern)
    generate(r"(?s)\w\C(?P<n>a)")


@pytest.mark.parametrize(
    ("pattern", "subject", "expected"),
    [("(?i)ss", "ß", False), ("(?i)\\p{Lu}", "s", True), ("(?i)[\\P{Lu}]", "S", False)],
)
def test_re2_case_folding(pattern: str, subject: str, expected: bool, tmp_path) -> None:
    """re2 folds simply, and folds before it negates."""
    exe = build_matcher(pattern, tmp_path)
    assert run_matcher(exe, subject, tmp_path) is expected


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
def test_metadata(engine: str) -> None:
    code = generate(r"\s", engine=engine, syntax="oniguruma").render()
    assert re.search(r'\* regex: +"\\s"\n \* syntax: +oniguruma\n', code)
    assert re.search(r"\* unicode-classes: +yes\n", code)
    assert "syntax" not in generate(r"\s", engine=engine).render()


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main([r"a{2}?", "--syntax", "oniguruma", "--scan"])
    assert re.search(r"syntax: +oniguruma", capsys.readouterr().out)
    with pytest.raises(SystemExit) as info:
        cli_main(["a", "--syntax", "oniguruma", "--flags", "m"])
    assert info.value.code == 1
    assert "flag 'm' is not supported" in capsys.readouterr().err
