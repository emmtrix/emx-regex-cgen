"""Tests for look-ahead ``(?=R)`` / ``(?!R)``.

Expected results are those of the ``regex`` module's ``fullmatch`` (the
oracle of the tokenizer suite): the look-ahead only sees the input, so at
its end a pending ``(?!R)`` holds and a pending ``(?=R)`` fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from emx_regex_cgen import DFAStateLimitExceeded, PatternError, SizeLimitExceeded, generate
from emx_regex_cgen.compiler import compile_nfa, compile_regex
from tests._support import build_matcher, run_matcher

# (pattern, flags, unicode_classes, [(subject, expected), ...])
CASES = [
    # Hugging Face tokenizers: whitespace not followed by non-whitespace.
    (r"\s+(?!\S)", "", True, [("  ", True), ("　 ", True), (" a", False), ("", False)]),
    (r" ?\S+|\s+(?!\S)|\s+", "", True, [("  ", True), (" ab", True), ("a b", False)]),
    # Look-ahead followed by more pattern.
    (r"a(?=b)\w", "", False, [("ab", True), ("ac", False), ("a", False)]),
    (r"a(?!b)\w", "", False, [("ab", False), ("ac", True), ("a", False)]),
    (r"[a-z]+(?!ing)\w*", "", False, [("sing", True), ("ing", True), ("going", True), ("a", True)]),
    (r"(?:(?!ab)\w)+", "", False, [("aab", False), ("aba", False), ("aaa", True), ("ba", True)]),
    (r"(?=\w*\d)\w+", "", False, [("abc1", True), ("abc", False), ("1", True)]),
    # At the end of the input.
    (r"a(?=b)", "", False, [("a", False), ("ab", False)]),
    (r"a(?!b)", "", False, [("a", True), ("ab", False)]),
    (r"a(?=b|)", "", False, [("a", True)]),
    (r"a(?!b|)", "", False, [("a", False)]),
    (r"a(?=[^\s\S])", "", True, [("a", False)]),
    (r"a(?![^\s\S])", "", True, [("a", True)]),
    # Multi-byte characters and flags inside the look-ahead.
    (r"(?!é)..", "", False, [("éa", False), ("aé", True), ("中é", True)]),
    (r"(?i)(?!É).", "", False, [("é", False), ("e", True)]),
    (r"(?=(?i)A)\w", "", False, [("a", True), ("b", False)]),
    (r"(?s)(?=.\n).+", "", False, [("a\nb", True), ("ab\n", False)]),
    # Several pending checks at once, and repetition of a look-ahead.
    (r"(?=a)(?!ab)(?=\w\w)\w+", "", False, [("ac", True), ("ab", False), ("a", False)]),
    (r"(?:(?=a)\w)*b", "", False, [("aab", True), ("acb", False), ("b", True)]),
    # Combined with assertions outside the look-ahead.
    (r"\bfoo(?!bar)\w*\b", "", False, [("foobaz", True), ("foobar", False), ("foo", True)]),
    (r"(?m)a(?=\n)\n^b", "", False, [("a\nb", True)]),
    # Nested look-aheads and end anchors inside a look-ahead.
    (r"a(?!b\z)\w*", "", False, [("ab", False), ("abc", True), ("a", True)]),
    (r"a(?!(?=b))\w*", "", False, [("ab", False), ("ac", True), ("a", True)]),
    (r"a(?=b(?!c))\w*", "", False, [("ab", True), ("abc", False), ("abd", True)]),
    (r"[0-9]{1,3}(?=(?:[0-9]{3})*(?![0-9]))[0-9]*", "", False, [("1234", True)]),
    (r"[0-9]{2}(?=(?:[0-9]{3})*(?![0-9]))[0-9]*", "", False, [("1234", False), ("12345", True)]),
    (r"(?m)a(?=$)\n?", "", False, [("a\n", True), ("a", True)]),
]


def _dfa_match(dfa: dict, data: bytes) -> bool:
    state = dfa["initial"]
    for b in data:
        state = dfa["transitions"].get((state, b), 0)
    return state in dfa["accept"]


def _nfa_match(nfa: dict, data: bytes) -> bool:
    active = nfa["initial"]
    for b in data:
        nxt = 0
        bits = active
        while bits:
            pos = (bits & -bits).bit_length() - 1
            bits &= bits - 1
            nxt |= nfa["trans_masks"][pos].get(b, 0)
        active = nxt
    return bool(active & nfa["accept"])


@pytest.mark.parametrize(("pattern", "flags", "unicode_classes", "subjects"), CASES)
def test_automata(pattern: str, flags: str, unicode_classes: bool, subjects) -> None:
    dfa = compile_regex(pattern, flags, unicode_classes=unicode_classes)
    nfa = compile_nfa(pattern, flags, unicode_classes=unicode_classes)
    for subject, expected in subjects:
        data = subject.encode()
        assert _dfa_match(dfa, data) is expected, ("dfa", subject)
        assert _nfa_match(nfa, data) is expected, ("bitnfa", subject)


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
def test_generated_c(engine: str, tmp_path: Path) -> None:
    exe = build_matcher(r" ?\S+|\s+(?!\S)", tmp_path, engine=engine, unicode_classes=True)
    for subject, expected in [(" ab", True), ("　 ", True), ("a ", False), (" a b", False)]:
        assert run_matcher(exe, subject.encode(), tmp_path) is expected, subject


@pytest.mark.parametrize(
    "pattern",
    [r"a(?=^b)", r"a(?=\b)", r"a(?!(?=\Bb))", r"a(?=(?:b|\Ac)*)"],
)
def test_start_anchor_inside_rejected(pattern: str) -> None:
    with pytest.raises(PatternError, match="inside look-ahead is not supported"):
        compile_regex(pattern)


def test_lookbehind_still_rejected() -> None:
    with pytest.raises(PatternError, match="look-behind is not supported"):
        compile_regex(r"(?<=a)b")


_BIG = r"(?=(a|b)*a(a|b){10})\w+"  # look-ahead body needs > 2000 DFA states


@pytest.mark.parametrize("engine", ["auto", "dfa", "bitnfa"])
def test_lookahead_dfa_limit(engine: str) -> None:
    with pytest.raises(ValueError, match="look-ahead needs more than 1000 DFA states") as info:
        generate(_BIG, engine=engine, max_dfa_states=1000)
    # A size limit, but no bitnfa fallback attempt: bitnfa needs this DFA too.
    assert isinstance(info.value, SizeLimitExceeded)
    assert not isinstance(info.value, DFAStateLimitExceeded)
    if engine != "bitnfa":  # the product exceeds 256 bitnfa positions
        generate(_BIG, engine=engine, max_dfa_states=5000)
