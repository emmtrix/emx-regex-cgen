"""``unit="codepoint"``: a DFA over code-point classes (``codepoint.py``).

``tools/support_status.py`` runs the full-match corpora with it; here: ill-formed
UTF-8, a differential fuzz against the byte unit (and the construction over
code-point classes, which the unit takes past a size limit), the class map,
the options.
"""

from __future__ import annotations

import random
import struct
import subprocess
from pathlib import Path

import pytest

from emx_regex_cgen import DFAStateLimitExceeded, SizeLimitExceeded, generate
from emx_regex_cgen.codegen_codepoint import generate_codepoint_c_code
from emx_regex_cgen.codegen_scan import generate_scan_c_code
from emx_regex_cgen.codepoint import (
    MAX_CP,
    atoms_bitnfa,
    atoms_codepoint_dfa,
    atoms_codepoint_scan_dfa,
    class_map,
    codepoint_dfa,
    codepoint_scan_dfa,
)
from emx_regex_cgen.compiler import compile_regex
from emx_regex_cgen.scan import compile_scan
from tests._support import build_matcher, run_matcher

ILL_FORMED = [
    b"\x80",  # stray continuation byte
    b"\xbf",
    b"\xc0\x80",  # overlong "\0"
    b"\xc1\xbf",  # overlong "\x7f"
    b"\xe0\x80\x80",  # overlong
    b"\xe0\x9f\xbf",  # overlong U+07FF
    b"\xed\xa0\x80",  # surrogate U+D800
    b"\xed\xbf\xbf",  # surrogate U+DFFF
    b"\xf0\x8f\xbf\xbf",  # overlong U+FFFF
    b"\xf4\x90\x80\x80",  # U+110000
    b"\xf5\x80\x80\x80",
    b"\xff",
    b"\xc3",  # truncated
    b"\xe2\x82",
    b"\xf0\x9f\x98",
    b"\xe2\x28\xa1",  # bad continuation
    b"\xc3\xa9\xc3",  # truncated after a valid character
]
WELL_FORMED = ["", "a", "\x7f", "\x80", "é", "߿", "ࠀ", "€", "퟿", "",
               "￿", "\U00010000", "😀", "\U0010ffff", "aé€😀"]


@pytest.mark.parametrize("data", ILL_FORMED, ids=lambda b: b.hex())
def test_ill_formed_utf8_does_not_match(data: bytes, tmp_path: Path) -> None:
    exe = build_matcher(r"(?s).*", tmp_path, unit="codepoint")
    assert run_matcher(exe, data, tmp_path) is False


@pytest.mark.parametrize("text", WELL_FORMED, ids=lambda s: s.encode().hex() or "empty")
def test_well_formed_utf8_matches(text: str, tmp_path: Path) -> None:
    exe = build_matcher(r"(?s).*", tmp_path, unit="codepoint")
    assert run_matcher(exe, text, tmp_path) is True


# ---------------------------------------------------------------------------
# Differential fuzz: byte unit vs code-point unit on random (also ill-formed)
# inputs, in one program.
# ---------------------------------------------------------------------------

FUZZ_HARNESS = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
bool byte_match(const char *input, size_t len);
bool cp_match(const char *input, size_t len);
bool cls_match(const char *input, size_t len);
int main(int argc, char *argv[]) {
    FILE *fp = fopen(argv[1], "rb");
    uint32_t len;
    char *buf = malloc(1 << 16);
    while (fread(&len, 4, 1, fp) == 1) {
        if (fread(buf, 1, len, fp) != len) return 2;
        putchar('0' + byte_match(buf, len));
        putchar('0' + cp_match(buf, len));
        putchar('0' + cls_match(buf, len));
    }
    return 0;
}
"""

FUZZ_PATTERNS = [
    (r"(?i)straße|ǅ+", {}),
    (r"[^a-zé]+\b\w*", {}),
    (r"\p{L}+\d*$|\p{Greek}?.", {}),
    (r"(?m)^[\x{80}-\x{10ffff}]{2,3}$", {}),
    (r"[a-zä]+(?!ing)\S", {}),
    (r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", {"syntax": "oniguruma"}),
    (r"\x{1F600}|\x{FFFF}\x{10000}|\x{7FF}\x{800}", {}),
]
_PIECES = ["a", "z", "é", "ä", "ß", "ſ", "ǅ", "Σ", "σ", "1", " ", "\n", "\x7f", "\x80",
           "߿", "ࠀ", "퟿", "", "￿", "\U00010000", "😀",
           "\U0010ffff", "ing"]
_BAD = [b"\x80", b"\xc0", b"\xc3", b"\xe0\x80", b"\xed\xa0\x80", b"\xf4\x90", b"\xff"]


def _random_input(rng: random.Random) -> bytes:
    out = b"".join(rng.choice(_PIECES).encode() for _ in range(rng.randrange(6)))
    if rng.random() < 0.3:
        pos = rng.randrange(len(out) + 1)
        out = out[:pos] + rng.choice(_BAD) + out[pos:]
    return out


@pytest.mark.parametrize(
    ("early_exit", "row_dedup"), [(False, "auto"), (True, "auto"), (False, "yes")]
)
@pytest.mark.parametrize(("pattern", "options"), FUZZ_PATTERNS)
def test_fuzz_byte_vs_codepoint(pattern, options, early_exit, row_dedup, tmp_path: Path) -> None:
    for prefix, unit in (("byte", "byte"), ("cp", "codepoint")):
        code = generate(
            pattern, prefix=prefix, unit=unit, early_exit=early_exit, row_dedup=row_dedup,
            **options,
        )
        (tmp_path / f"{prefix}.c").write_text(code.render(), encoding="utf-8")
    # The construction over code-point classes (past a size limit).
    cdfa = atoms_codepoint_dfa(compile_regex(pattern, codepoint=True, **options))
    code = generate_codepoint_c_code(
        cdfa, class_map(cdfa), prefix="cls", early_exit=early_exit, row_dedup=row_dedup
    )
    (tmp_path / "cls.c").write_text(code.render(), encoding="utf-8")
    (tmp_path / "main.c").write_text(FUZZ_HARNESS, encoding="utf-8")
    exe = tmp_path / "fuzz"
    subprocess.run(
        ["gcc", "-O1", "-Wall", "-Werror", "-o", str(exe),
         *(str(tmp_path / f) for f in ("byte.c", "cp.c", "cls.c", "main.c"))],
        check=True,
    )
    rng = random.Random(pattern)
    inputs = [_random_input(rng) for _ in range(3000)] + [s.encode() for s in WELL_FORMED]
    data = tmp_path / "inputs.bin"
    data.write_bytes(b"".join(struct.pack("<I", len(i)) + i for i in inputs))
    out = subprocess.run([str(exe), str(data)], capture_output=True, check=True).stdout
    results = [out[i:i + 3] for i in range(0, len(out), 3)]
    assert len(results) == len(inputs)
    diffs = [(i, r) for i, r in zip(inputs, results) if len(set(r)) > 1]
    assert not diffs, diffs[:5]
    assert any(r == b"111" for r in results)  # the fuzz reaches matches


# ---------------------------------------------------------------------------
# Scan: byte unit vs code-point unit, <prefix>_find from every start, on
# random (also ill-formed) inputs.
# ---------------------------------------------------------------------------

SCAN_HARNESS = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
bool byte_find(const char *input, size_t len, size_t from, size_t *start, size_t *end);
bool cp_find(const char *input, size_t len, size_t from, size_t *start, size_t *end);
bool cls_find(const char *input, size_t len, size_t from, size_t *start, size_t *end);
int main(int argc, char *argv[]) {
    FILE *fp = fopen(argv[1], "rb");
    uint32_t len;
    char *buf = malloc(1 << 16);
    while (fread(&len, 4, 1, fp) == 1) {
        if (fread(buf, 1, len, fp) != len) return 2;
        for (size_t from = 0; from <= len; from++) {
            size_t s1 = 0, e1 = 0, s2 = 0, e2 = 0, s3 = 0, e3 = 0;
            bool f1 = byte_find(buf, len, from, &s1, &e1);
            bool f2 = cp_find(buf, len, from, &s2, &e2);
            bool f3 = cls_find(buf, len, from, &s3, &e3);
            printf("%d %zu %zu %d %zu %zu %d %zu %zu\n", f1, s1, e1, f2, s2, e2, f3, s3, e3);
        }
    }
    return 0;
}
"""

SCAN_PATTERNS = [
    (r"(?i)straße|ǅ+|σ", {}),
    (r"a(?!é)|a(?![a-z])|é(?=\x{10000})", {}),
    (r"\b\w+\b|\B.", {}),
    (r"(?m)^.{2}|.$|\s+(?!\S)", {}),
    (r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", {"syntax": "oniguruma"}),
    (r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)",
     {"syntax": "oniguruma"}),
    # Checked look-aheads (over classes they read classes).
    (r"\p{N}{1,3}(?=(?>\p{N}{3})*(?:\P{N}|$))|\G\p{N}{3}|é(?!\w*\z)", {"syntax": "oniguruma"}),
]


@pytest.mark.parametrize("row_dedup", ["auto", "yes"])
@pytest.mark.parametrize(("pattern", "options"), SCAN_PATTERNS)
def test_scan_byte_vs_codepoint(pattern: str, options: dict, row_dedup: str,
                                tmp_path: Path) -> None:
    for prefix, unit in (("byte", "byte"), ("cp", "codepoint")):
        code = generate(
            pattern, scan=True, prefix=prefix, unit=unit, row_dedup=row_dedup, **options
        )
        (tmp_path / f"{prefix}.c").write_text(code.render(), encoding="utf-8")
    # The construction over code-point classes (past a size limit).
    cdfa = atoms_codepoint_scan_dfa(compile_scan(pattern, codepoint=True, **options))
    code = generate_scan_c_code(cdfa, class_map(cdfa), prefix="cls", row_dedup=row_dedup)
    (tmp_path / "cls.c").write_text(code.render(), encoding="utf-8")
    (tmp_path / "main.c").write_text(SCAN_HARNESS, encoding="utf-8")
    exe = tmp_path / "fuzz"
    subprocess.run(
        ["gcc", "-O1", "-Wall", "-Werror", "-o", str(exe),
         *(str(tmp_path / f) for f in ("byte.c", "cp.c", "cls.c", "main.c"))],
        check=True,
    )
    rng = random.Random(pattern)
    inputs = [_random_input(rng) for _ in range(1500)] + [s.encode() for s in WELL_FORMED]
    data = tmp_path / "inputs.bin"
    data.write_bytes(b"".join(struct.pack("<I", len(i)) + i for i in inputs))
    out = subprocess.run([str(exe), str(data)], capture_output=True, check=True).stdout
    lines = out.decode().splitlines()
    assert len(lines) == sum(len(i) + 1 for i in inputs)
    diffs = [line for line in lines
             if not line.split()[:3] == line.split()[3:6] == line.split()[6:]]
    assert not diffs, diffs[:5]
    assert sum(line.startswith("1") for line in lines) > len(lines) // 20


def test_scan_ill_formed_utf8(tmp_path: Path) -> None:
    """An ill-formed character ends a match attempt; the match before it
    (decided by it) stands."""
    code = generate(r"[^x]+", scan=True, unit="codepoint", emit_main=True)
    assert "regex_fail_back" in code.globals
    (tmp_path / "scan.c").write_text(code.render(), encoding="utf-8")
    exe = tmp_path / "scan"
    subprocess.run(["gcc", "-O1", "-Wall", "-Werror", "-o", str(exe), str(tmp_path / "scan.c")],
                   check=True)
    out = subprocess.run([str(exe), b"ab\xffcd\xc3"], capture_output=True, check=True).stdout
    assert out.decode().split("\n") == ["0 2", "3 5", ""]


def test_scan_any_byte_needs_byte_unit() -> None:
    with pytest.raises(ValueError, match="well-formed UTF-8"):
        generate(r"\C\C?|é", scan=True, unit="codepoint")
    assert "unit:" not in generate(r"\C\C?|é", scan=True).match_function
    assert codepoint_scan_dfa(compile_scan(r"a\C")) is None


def test_scan_dfa_mid_character_event() -> None:
    r"""``a(?![a-z])`` is decided by the lead byte of "é": the match event
    of a code-point state counts back from the start of the character."""
    cdfa = codepoint_scan_dfa(compile_scan(r"a(?![a-z])"))
    assert cdfa is not None
    state = cdfa.transitions[cdfa.initial[0]][cdfa.class_of()[ord("a")]]
    state = cdfa.transitions[state][cdfa.class_of()[0xE9]]
    assert cdfa.match_back[state] == 1  # "a" ends where "é" starts
    assert state >= cdfa.first_terminal


# ---------------------------------------------------------------------------
# The class map
# ---------------------------------------------------------------------------


def _lookup(cmap, cp: int) -> int:
    """The class of *cp* the way the generated C reads it."""
    if cp < 128:
        if cmap.ascii_class is not None:
            return cmap.ascii_class
        return (cmap.ascii or cmap.tables[-1])[cp]
    if cp >= cmap.limit:
        return cmap.default
    idx, shift = cp >> sum(cmap.bits), sum(cmap.bits)
    value = cmap.tables[0][idx]
    for table, bits in zip(cmap.tables[1:], cmap.bits):
        shift -= bits
        value = table[(value << bits) | ((cp >> shift) & ((1 << bits) - 1))]
    return value


@pytest.mark.parametrize(
    "pattern",
    [r"hello", r"(?i)straße", r"\p{L}+\p{N}", r"[\x{10000}-\x{10ffff}]x", r".*", r"é+", r"(?s).*"],
)
def test_class_map_lookup(pattern: str) -> None:
    cdfa = codepoint_dfa(compile_regex(pattern))
    assert cdfa is not None
    cmap = class_map(cdfa)
    classes = cdfa.class_of()
    surrogates = range(0xD800, 0xE000)
    assert all(
        _lookup(cmap, cp) == classes[cp] for cp in range(MAX_CP + 1) if cp not in surrogates
    )


def test_more_than_256_classes(tmp_path: Path) -> None:
    """Each branch's first character leads to its own state: 300 classes
    need a uint16_t class table."""
    pairs = [a + b for a in "abcdefghijklmnopqr" for b in "abcdefghijklmnopqr"][:300]
    branches = [f"\\x{{{0x400 + i:x}}}{pair}" for i, pair in enumerate(pairs)]
    pattern = "|".join(branches)
    cdfa = codepoint_dfa(compile_regex(pattern))
    assert cdfa is not None
    assert cdfa.num_classes > 256
    code = generate(pattern, unit="codepoint").render()
    assert "static const uint16_t regex_cp_class" in code
    exe = build_matcher(pattern, tmp_path, unit="codepoint")
    assert run_matcher(exe, chr(0x400 + 299) + pairs[299], tmp_path) is True
    assert run_matcher(exe, chr(0x400 + 299) + pairs[298], tmp_path) is False


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_metadata() -> None:
    assert "unit:              codepoint" in generate("é", unit="codepoint").match_function
    assert "unit:" not in generate("é", unit="byte").match_function
    code = generate("é", unit="codepoint", scan=True).match_function
    assert "unit:              codepoint" in code
    assert "alphabet-compression" not in code
    assert "unit:" not in generate("é", unit="byte", scan=True).match_function


def test_any_byte_needs_byte_unit() -> None:
    r"""``\C`` matches a single byte of a character, so the code-point unit
    cannot express it; ``auto`` falls back to bytes."""
    with pytest.raises(ValueError, match="well-formed UTF-8"):
        generate(r"a\C", unit="codepoint")
    assert "unit:" not in generate(r"a\C").match_function


def test_auto_takes_the_smaller_tables() -> None:
    # \p{L}: one class instead of hundreds of UTF-8 byte states.
    assert "unit:" in generate(r"\p{L}+").match_function
    # (?i)[a-z]: K and s also match U+212A and U+017F; the three-stage class
    # map costs more than the few byte states of the two characters.
    assert "unit:" not in generate(r"[a-z]+", "i").match_function
    # alphabet_compression="yes" is a byte-unit option.
    assert "unit:" not in generate(r"\p{L}+", alphabet_compression="yes").match_function
    # Scan too.
    assert "unit:" in generate(r"\p{L}+", scan=True).match_function
    assert "unit:" not in generate(r"[a-z]+", "i", scan=True).match_function
    assert "unit:" not in generate(r"\p{L}+", scan=True, alphabet_compression="yes").match_function


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"encoding": "bytes"}, "requires encoding='utf8'"),
        ({"unit": "word"}, "unit"),
    ],
)
def test_invalid_options(kwargs: dict, message: str) -> None:
    kwargs = {"unit": "codepoint", **kwargs}
    with pytest.raises(ValueError, match=message):
        generate("a", **kwargs)


def test_scan_codepoint_options() -> None:
    with pytest.raises(ValueError, match="requires encoding='utf8'"):
        generate("a", scan=True, unit="codepoint", encoding="bytes")
    assert "unit:" not in generate("é", scan=True, encoding="bytes").match_function


def test_codepoint_bitnfa() -> None:
    """The code-point unit falls back to bitnfa over code-point classes;
    engine bitnfa takes the unit too."""
    pattern = r"(a|b)*a(a|b)(a|b)(a|b)"
    code = generate(pattern, unit="codepoint", max_dfa_states=8).match_function
    assert "bitnfa (" in code and "codepoint" in code
    with pytest.raises(DFAStateLimitExceeded):
        generate(pattern, engine="dfa", unit="codepoint", max_dfa_states=8)
    code = generate(r"\p{L}+", engine="bitnfa", unit="codepoint").match_function
    assert "bitnfa (" in code and "codepoint" in code
    with pytest.raises(ValueError, match="needs the byte construction"):
        generate(r"a\C", engine="bitnfa", unit="codepoint")
    # auto: over classes where the tables are smaller, else bytes.
    assert "unit:" in generate(r"[α-ωé]+", engine="bitnfa").match_function
    assert "unit:" not in generate(r"[a-z]+", "i", engine="bitnfa").match_function
    assert "unit:" not in generate(r"[α-ωé]+", engine="bitnfa", unit="byte").match_function


BITNFA_PATTERNS = FUZZ_PATTERNS + [
    # 475 positions over UTF-8 bytes.
    (r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
     {"syntax": "oniguruma"}),
]


@pytest.mark.parametrize(("pattern", "options"), BITNFA_PATTERNS)
def test_fuzz_bitnfa_classes(pattern, options, tmp_path: Path) -> None:
    """bitnfa over code-point classes vs the byte DFA and the byte bitnfa
    (the code-point DFA where that exceeds its positions)."""
    from emx_regex_cgen.codegen_bitnfa import generate_bitnfa_c_code
    from emx_regex_cgen.compiler import compile_nfa

    (tmp_path / "byte.c").write_text(
        generate(pattern, prefix="byte", unit="byte", **options).render(), encoding="utf-8"
    )
    try:
        code = generate(pattern, prefix="cp", engine="bitnfa", unit="byte", **options)
    except SizeLimitExceeded:
        code = generate(pattern, prefix="cp", unit="codepoint", **options)
    (tmp_path / "cp.c").write_text(code.render(), encoding="utf-8")
    nfa = atoms_bitnfa(compile_nfa(pattern, codepoint=True, **options))
    code = generate_bitnfa_c_code(nfa, prefix="cls")
    assert "unit:" in code.match_function
    (tmp_path / "cls.c").write_text(code.render(), encoding="utf-8")
    (tmp_path / "main.c").write_text(FUZZ_HARNESS, encoding="utf-8")
    exe = tmp_path / "fuzz"
    subprocess.run(
        ["gcc", "-O1", "-Wall", "-Werror", "-o", str(exe),
         *(str(tmp_path / f) for f in ("byte.c", "cp.c", "cls.c", "main.c"))],
        check=True,
    )
    rng = random.Random(pattern)
    inputs = [_random_input(rng) for _ in range(3000)] + [s.encode() for s in WELL_FORMED]
    data = tmp_path / "inputs.bin"
    data.write_bytes(b"".join(struct.pack("<I", len(i)) + i for i in inputs))
    out = subprocess.run([str(exe), str(data)], capture_output=True, check=True).stdout
    results = [out[i:i + 3] for i in range(0, len(out), 3)]
    assert len(results) == len(inputs)
    diffs = [(i, r) for i, r in zip(inputs, results) if len(set(r)) > 1]
    assert not diffs, diffs[:5]
    assert any(r == b"111" for r in results)  # the fuzz reaches matches


def test_classes_fail_too() -> None:
    """Where the construction over code-point classes fails as well (\\C
    reads bytes), the byte construction's limit stands, with the reason
    as its cause: engine auto falls back to bitnfa, dfa raises."""
    pattern = r"(a|b)*a(a|b){3}\C"
    assert "engine:   bitnfa" in generate(pattern, max_dfa_states=8).render()
    with pytest.raises(DFAStateLimitExceeded) as info:
        generate(pattern, engine="dfa", max_dfa_states=8)
    assert "\\C needs the byte construction" in str(info.value.__cause__)
    with pytest.raises(DFAStateLimitExceeded) as info:
        generate(pattern, scan=True, max_dfa_states=8)
    assert "\\C needs the byte construction" in str(info.value.__cause__)
