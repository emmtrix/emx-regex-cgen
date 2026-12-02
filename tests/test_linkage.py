"""``linkage="static"``: the generated code defines no external symbol.

The entry function of every emitter (DFA over bytes, code points or
code-point classes, bitnfa in one word, in an array or over classes, the
scan) is ``static``; ``main()`` stays external.  Compiled with
``-std=c99 -Wall -Wextra -pedantic -Werror`` by gcc and clang, with a
caller in the same translation unit (an unused static function would warn).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from emx_regex_cgen import generate
from emx_regex_cgen.cli import main

CASES = [
    ("dfa_byte", r"[a-z]+", {"engine": "dfa", "unit": "byte"}),
    ("dfa_codepoint", r"[éa-z]+", {"engine": "dfa", "unit": "codepoint"}),
    ("dfa_classes", r"\p{Nd}{3}",
     {"engine": "dfa", "unicode_classes": True, "max_dfa_states": 6}),
    ("bitnfa_byte", r"[a-z]+", {"engine": "bitnfa", "unit": "byte"}),
    ("bitnfa_array", r"abcdefghijklmnopqrstuvwxyz012345", {"engine": "bitnfa"}),
    ("bitnfa_classes", r" ?\p{L}+| ?\p{N}+", {"engine": "bitnfa", "syntax": "oniguruma"}),
    ("scan_byte", r"[a-z]+", {"scan": True, "unit": "byte"}),
    ("scan_codepoint", r" ?\p{L}+", {"scan": True, "syntax": "oniguruma"}),
]

CALLERS = {
    False: "int use(const char *s, size_t n) { return regex_match(s, n); }\n",
    True: (
        "int use(const char *s, size_t n) {\n"
        "    size_t a, b;\n"
        "    return regex_find(s, n, 0, &a, &b);\n"
        "}\n"
    ),
}

# What each case's metadata shows (the case tests the emitter it is named after).
VARIANTS = {
    "dfa_byte": [],
    "dfa_codepoint": ["unit:              codepoint"],
    "dfa_classes": ["unit:              codepoint"],
    "bitnfa_byte": ["bitnfa (uint8_t)"],
    "bitnfa_array": ["bitnfa (uint32_t[2])"],
    "bitnfa_classes": ["bitnfa (uint8_t)", "codepoint"],
    "scan_byte": ["leftmost-first"],
    "scan_codepoint": ["leftmost-first", "codepoint"],
}

COMPILERS = [cc for cc in ("gcc", "clang") if shutil.which(cc)]


def _external_symbols(tmp_path: Path, cc: str, code: str) -> list[str]:
    src = tmp_path / f"{cc}.c"
    obj = tmp_path / f"{cc}.o"
    src.write_text(code)
    comp = subprocess.run(
        [cc, "-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", "-c",
         "-o", str(obj), str(src)],
        capture_output=True, text=True,
    )
    assert comp.returncode == 0, comp.stderr
    nm = subprocess.run(
        ["nm", "-g", "--defined-only", str(obj)], capture_output=True, text=True, check=True
    )
    return sorted(line.split()[-1] for line in nm.stdout.splitlines())


@pytest.mark.parametrize("cc", COMPILERS)
@pytest.mark.parametrize(("name", "pattern", "options"), CASES, ids=[c[0] for c in CASES])
def test_static_defines_no_external_symbol(
    tmp_path: Path, cc: str, name: str, pattern: str, options: dict
) -> None:
    code = generate(pattern, linkage="static", **options)
    meta = code.match_function
    assert all(marker in meta for marker in VARIANTS[name]), meta
    assert ("unit:" in meta) == ("codepoint" in "".join(VARIANTS[name]))
    entry = "regex_find" if options.get("scan") else "regex_match"
    assert f"static bool {entry}(" in code.match_function
    caller = CALLERS[bool(options.get("scan"))]
    assert _external_symbols(tmp_path, cc, code.render() + caller) == ["use"]

    with_main = generate(pattern, linkage="static", emit_main=True, **options)
    assert _external_symbols(tmp_path, cc, with_main.render()) == ["main"]


def test_static_matches_like_extern(tmp_path: Path) -> None:
    """generate -> compile -> execute: the static matcher behind main()."""
    src = tmp_path / "m.c"
    exe = tmp_path / "m"
    src.write_text(generate(r"[a-z]+", linkage="static", emit_main=True).render())
    subprocess.run(["gcc", "-std=c99", "-Wall", "-Werror", "-o", str(exe), str(src)], check=True)
    assert subprocess.run([str(exe), "abc"]).returncode == 0
    assert subprocess.run([str(exe), "ab1"]).returncode == 1


@pytest.mark.parametrize(("name", "pattern", "options"), CASES, ids=[c[0] for c in CASES])
def test_extern_is_default(name: str, pattern: str, options: dict) -> None:
    assert generate(pattern, linkage="extern", **options).render() == generate(
        pattern, **options
    ).render()


def test_invalid_linkage() -> None:
    with pytest.raises(ValueError, match="linkage"):
        generate("a", linkage="inline")


def test_cli_linkage(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--linkage", "static", "--scan", "a+"])
    assert "static bool regex_find(" in capsys.readouterr().out
