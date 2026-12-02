"""Comb compression of the transition rows (``comb_compression``).

Each row keeps only the entries that differ from its default (its most
frequent successor); the rows are overlaid in one array.  Here: the packing
itself, a differential fuzz against the dense table (byte and code-point
unit, fullmatch and scan), the ``auto`` rule and the options.
"""

from __future__ import annotations

import random
import struct
import subprocess
from pathlib import Path

import pytest

from emx_regex_cgen import generate
from emx_regex_cgen.codegen import _comb, generate_c_code
from emx_regex_cgen.codegen_codepoint import generate_codepoint_c_code
from emx_regex_cgen.codegen_scan import generate_scan_c_code
from emx_regex_cgen.codepoint import atoms_codepoint_dfa, atoms_codepoint_scan_dfa, class_map
from emx_regex_cgen.compiler import compile_regex
from emx_regex_cgen.scan import compile_scan
from tests.test_unit_codepoint import (
    FUZZ_HARNESS,
    FUZZ_PATTERNS,
    SCAN_HARNESS,
    SCAN_PATTERNS,
    WELL_FORMED,
    _random_input,
)


@pytest.mark.parametrize("seed", range(20))
def test_comb_packing_reproduces_rows(seed: int) -> None:
    rng = random.Random(seed)
    ncols = rng.choice([3, 16, 256])
    rows = [
        tuple(rng.choice([0, 0, 0, rng.randrange(9)]) for _ in range(ncols))
        for _ in range(rng.randrange(1, 60))
    ]
    base, default, nxt, check = _comb(rows)
    assert len(nxt) == len(check) == max(base) + ncols
    for s, row in enumerate(rows):
        for c, v in enumerate(row):
            i = base[s] + c
            assert (nxt[i] if check[i] == s else default[s]) == v
    # Free slots are marked with len(rows), never a state.
    assert all(0 <= v <= len(rows) for v in check)


_MATCH_PATTERNS = FUZZ_PATTERNS + [
    (r"(foo|bar|bazz|qux)+\d{2,5}|[a-f]{3}x|é{2}ß", {}),
]
# Matches of the long pattern, which random inputs do not reach.
_EXTRA = [b"foobar12", b"quxbazz12345", b"abcx", "ééß".encode(), b"foo1"]


def _differential(tmp_path: Path, harness: str, inputs: list[bytes]) -> list[str]:
    (tmp_path / "main.c").write_text(harness, encoding="utf-8")
    exe = tmp_path / "fuzz"
    subprocess.run(
        ["gcc", "-O1", "-Wall", "-Werror", "-o", str(exe),
         *(str(tmp_path / f) for f in ("byte.c", "cp.c", "cls.c", "main.c"))],
        check=True,
    )
    data = tmp_path / "inputs.bin"
    data.write_bytes(b"".join(struct.pack("<I", len(i)) + i for i in inputs))
    return subprocess.run([str(exe), str(data)], capture_output=True, check=True).stdout.decode()


# The dense table is <byte>_match, the comb ones <cp>_match and, over
# code-point classes, <cls>_match (the harness names).
@pytest.mark.parametrize(
    "options",
    [{"unit": "byte", "alphabet_compression": "no"},
     {"unit": "byte", "alphabet_compression": "yes"},
     {"unit": "codepoint"}],
    ids=["byte", "alphabet", "codepoint"],
)
@pytest.mark.parametrize(("pattern", "pattern_options"), _MATCH_PATTERNS)
def test_fuzz_comb_vs_dense(pattern, pattern_options, options, tmp_path: Path) -> None:
    for prefix, comb in (("byte", "no"), ("cp", "yes")):
        code = generate(
            pattern, prefix=prefix, row_dedup="no", comb_compression=comb,
            **options, **pattern_options,
        )
        assert ("comb-compression:" in code.match_function) == (comb == "yes")
        (tmp_path / f"{prefix}.c").write_text(code.render(), encoding="utf-8")
    cdfa = atoms_codepoint_dfa(compile_regex(pattern, codepoint=True, **pattern_options))
    code = generate_codepoint_c_code(
        cdfa, class_map(cdfa), prefix="cls", row_dedup="no", comb_compression="yes"
    )
    (tmp_path / "cls.c").write_text(code.render(), encoding="utf-8")
    rng = random.Random(pattern)
    inputs = [_random_input(rng) for _ in range(2000)] + [s.encode() for s in WELL_FORMED]
    inputs += _EXTRA
    out = _differential(tmp_path, FUZZ_HARNESS, inputs)
    results = [out[i:i + 3] for i in range(0, len(out), 3)]
    assert len(results) == len(inputs)
    diffs = [(i, r) for i, r in zip(inputs, results) if len(set(r)) > 1]
    assert not diffs, diffs[:5]
    assert any(r == "111" for r in results)  # the fuzz reaches matches


@pytest.mark.parametrize("unit", ["byte", "codepoint"])
@pytest.mark.parametrize(("pattern", "pattern_options"), SCAN_PATTERNS)
def test_scan_comb_vs_dense(pattern, pattern_options, unit, tmp_path: Path) -> None:
    for prefix, comb in (("byte", "no"), ("cp", "yes")):
        code = generate(
            pattern, scan=True, prefix=prefix, unit=unit, row_dedup="no",
            comb_compression=comb, **pattern_options,
        )
        assert ("comb-compression:" in code.match_function) == (comb == "yes")
        (tmp_path / f"{prefix}.c").write_text(code.render(), encoding="utf-8")
    cdfa = atoms_codepoint_scan_dfa(compile_scan(pattern, codepoint=True, **pattern_options))
    code = generate_scan_c_code(
        cdfa, class_map(cdfa), prefix="cls", row_dedup="no", comb_compression="yes"
    )
    (tmp_path / "cls.c").write_text(code.render(), encoding="utf-8")
    rng = random.Random(pattern)
    inputs = [_random_input(rng) for _ in range(1000)] + [s.encode() for s in WELL_FORMED]
    lines = _differential(tmp_path, SCAN_HARNESS, inputs).splitlines()
    assert len(lines) == sum(len(i) + 1 for i in inputs)
    diffs = [line for line in lines
             if not line.split()[:3] == line.split()[3:6] == line.split()[6:]]
    assert not diffs, diffs[:5]
    assert sum(line.startswith("1") for line in lines) > len(lines) // 20


def test_comb_auto_on_large_sparse_tables() -> None:
    """auto packs a large table of sparse rows (a long literal), not a
    small one, nor a table whose rows hardly compress."""
    literal = compile_regex("abcdefghijklmnopqrstuvwxyz0123456789" * 2)
    code = generate_c_code(literal, alphabet_compression="no").render()
    assert "regex_comb_next" in code
    assert "regex_transitions" not in code
    assert "comb-compression:     yes" in code
    # Below the size threshold: the dense table.
    code = generate_c_code(compile_regex("abc"), alphabet_compression="no").render()
    assert "regex_comb_next" not in code
    assert "comb-compression" not in code
    # Every row different in every column: comb saves nothing.
    n = 64
    trans = {(s, b): (s + b) % n for s in range(n) for b in range(256)}
    dfa = {"num_states": n, "initial": 1, "first_accept": n - 1, "transitions": trans}
    code = generate_c_code(dfa, alphabet_compression="no", size_threshold=0).render()
    assert "regex_comb_next" not in code


def test_comb_replaces_row_dedup() -> None:
    literal = compile_regex("abcdefghijklmnopqrstuvwxyz0123456789" * 2)
    code = generate_c_code(literal, alphabet_compression="no", comb_compression="yes").render()
    assert "regex_row_map" not in code
    assert "row-deduplication:    no" in code
    # row_dedup="yes" keeps the row map: auto does not pack then.
    code = generate_c_code(literal, alphabet_compression="no", row_dedup="yes").render()
    assert "regex_row_map" in code
    assert "regex_comb_next" not in code


def test_comb_one_default_is_a_constant() -> None:
    """When every row defaults to the dead state, there is no default table."""
    code = generate_c_code(compile_regex("abc"), comb_compression="yes").render()
    assert "regex_comb_default" not in code
    assert ": 0;" in code


def test_comb_and_row_dedup_both_yes_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot both be 'yes'"):
        generate("a", row_dedup="yes", comb_compression="yes")
    with pytest.raises(ValueError, match="cannot both be 'yes'"):
        generate_c_code(compile_regex("a"), row_dedup="yes", comb_compression="yes")
