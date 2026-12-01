"""Tests for ``unicode_classes`` (Unicode \\d and \\s) and ``max_dfa_states``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from emx_regex_cgen import PatternError, generate
from emx_regex_cgen.cli import main as cli_main
from emx_regex_cgen.compiler import (
    MAX_DFA_STATES,
    DFAStateLimitExceeded,
    compile_nfa,
    compile_regex,
)
from tests._support import build_matcher, run_matcher

# Unicode White_Space, the \s of Oniguruma (Hugging Face tokenizers).
WHITE_SPACE = (
    "\t\n\x0b\x0c\r \x85\xa0 "
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "    　"
)
# Look-alikes that are not White_Space: separators, ZWSP, BOM, letters.
NOT_WHITE_SPACE = "\x1c\x1d\x1e\x1f᠎​⁠﻿a_1"


def _dfa_match(dfa: dict, text: str) -> bool:
    state = dfa["initial"]
    for b in text.encode():
        state = dfa["transitions"].get((state, b), 0)
    return state in dfa["accept"]


def _nfa_match(nfa: dict, text: str) -> bool:
    active = nfa["initial"]
    for b in text.encode():
        nxt = 0
        bits = active
        while bits:
            pos = (bits & -bits).bit_length() - 1
            bits &= bits - 1
            nxt |= nfa["trans_masks"][pos].get(b, 0)
        active = nxt
    return bool(active & nfa["accept"])


def _matchers(pattern: str):
    dfa = compile_regex(pattern, unicode_classes=True)
    nfa = compile_nfa(pattern, unicode_classes=True)
    return lambda s: (_dfa_match(dfa, s), _nfa_match(nfa, s))


@pytest.mark.parametrize("pattern", [r"\s", r"[\s]", r"[x\s]", r"(?i)\s"])
def test_space_is_white_space(pattern: str) -> None:
    match = _matchers(pattern)
    for ch in WHITE_SPACE:
        assert match(ch) == (True, True), repr(ch)
    for ch in NOT_WHITE_SPACE.replace("x", ""):
        assert match(ch) == (False, False), repr(ch)


@pytest.mark.parametrize("pattern", [r"\S", r"[^\s]", r"[\S]"])
def test_not_space_is_complement(pattern: str) -> None:
    match = _matchers(pattern)
    for ch in WHITE_SPACE:
        assert match(ch) == (False, False), repr(ch)
    for ch in NOT_WHITE_SPACE + "é中🙂":
        assert match(ch) == (True, True), repr(ch)


def test_digit_is_nd() -> None:
    digit = _matchers(r"\d+")
    not_digit = _matchers(r"\D")
    for s in ("0123456789", "١٢٣", "०१२", "𝟙𝟚𝟛"):
        assert digit(s) == (True, True), s
    for ch in "²①Ⅻ½a":
        assert digit(ch) == (False, False), ch
        assert not_digit(ch) == (True, True), ch
    assert not_digit("١") == (False, False)


def test_default_stays_ascii() -> None:
    dfa = compile_regex(r"\s\d")
    assert _dfa_match(dfa, " 1")
    assert not _dfa_match(dfa, "\xa01")
    assert not _dfa_match(dfa, " ١")


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        (r"\w", r"\\w is not supported with unicode_classes at position 0"),
        (r"a\W", r"\\W is not supported with unicode_classes at position 1"),
        (r"[a\w]", r"\\w is not supported with unicode_classes at position 2"),
        (r"\b", r"\\b is not supported with unicode_classes at position 0"),
        (r"x\B", r"\\B is not supported with unicode_classes at position 1"),
        (r"[[:space:]]", r"\[:space:\] is not supported with unicode_classes at position 1"),
    ],
)
def test_ascii_only_constructs_rejected(pattern: str, message: str) -> None:
    with pytest.raises(PatternError, match=message):
        compile_regex(pattern, unicode_classes=True)
    # Without the option they stay valid.
    compile_regex(pattern)


def test_bytes_encoding_rejected() -> None:
    for call in (
        lambda: compile_regex(r"\s", encoding="bytes", unicode_classes=True),
        lambda: compile_nfa(r"\s", encoding="bytes", unicode_classes=True),
        lambda: generate(r"\s", encoding="bytes", unicode_classes=True),
    ):
        with pytest.raises(ValueError, match="requires encoding='utf8'"):
            call()


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
def test_generated_c(engine: str, tmp_path: Path) -> None:
    exe = build_matcher(r" ?\S+\s*", tmp_path, engine=engine, unicode_classes=True)
    assert run_matcher(exe, "a　 ".encode(), tmp_path)
    assert run_matcher(exe, " x​".encode(), tmp_path)
    assert not run_matcher(exe, "a　b".encode(), tmp_path)


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
def test_metadata_line(engine: str) -> None:
    code = generate(r"\s", engine=engine, unicode_classes=True).render()
    assert re.search(r"\* unicode-classes: +yes\n", code)
    assert "unicode-classes" not in generate(r"\s", engine=engine).render()


# 2**n DFA states for the n-th symbol from the end (here: 257 before minimising).
_BLOWUP = "(a|b)*a" + "(a|b)" * 7


def test_max_dfa_states() -> None:
    assert MAX_DFA_STATES == 10_000
    with pytest.raises(DFAStateLimitExceeded, match=r"DFA state limit exceeded \(100\)"):
        compile_regex(_BLOWUP, max_dfa_states=100)
    assert compile_regex(_BLOWUP, max_dfa_states=1000)["num_states"] > 100


def test_max_dfa_states_engine_choice() -> None:
    with pytest.raises(DFAStateLimitExceeded):
        generate(_BLOWUP, engine="dfa", max_dfa_states=100)
    assert re.search(r"engine: +bitnfa", generate(_BLOWUP, max_dfa_states=100).render())
    assert "transitions" in generate(_BLOWUP, max_dfa_states=1000).render()


@pytest.mark.parametrize(
    ("value", "exc"), [(0, ValueError), (-5, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_max_dfa_states_validated(value, exc) -> None:
    with pytest.raises(exc, match="max_dfa_states"):
        compile_regex("a", max_dfa_states=value)
    # Checked up front, also when the DFA backend is not used.
    with pytest.raises(exc, match="max_dfa_states"):
        generate("a", engine="bitnfa", max_dfa_states=value)


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    cli_main([r"\s+", "--unicode-classes", "--max-dfa-states", "50"])
    assert re.search(r"unicode-classes: +yes", capsys.readouterr().out)

    with pytest.raises(SystemExit) as info:
        cli_main([r"\w", "--unicode-classes"])
    assert info.value.code == 1
    assert "not supported with unicode_classes" in capsys.readouterr().err

    with pytest.raises(SystemExit) as info:
        cli_main(["a", "--max-dfa-states", "0"])
    assert info.value.code == 2
    assert "--max-dfa-states: must be at least 1" in capsys.readouterr().err

    with pytest.raises(SystemExit) as info:
        cli_main([_BLOWUP, "--engine", "dfa", "--max-dfa-states", "100"])
    assert info.value.code == 1
    assert "DFA state limit exceeded (100)" in capsys.readouterr().err
