"""Generate ``src/emx_regex_cgen/_unicode_tables.py`` from the Unicode
Character Database.

Each pattern syntax uses the Unicode version of the engine it imitates
(``unicode_data.UNICODE_VERSIONS``), so the generated C code does not
depend on the Python that runs the generator.  Run from the repository root::

    python tools/gen_unicode_tables.py [--cache DIR]

It downloads ``UnicodeData.txt``, ``Scripts.txt``, ``ScriptExtensions.txt``,
``PropertyValueAliases.txt`` and ``CaseFolding.txt`` of each version from
unicode.org (kept in ``--cache`` if given).
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

VERSIONS = ("15.1.0", "16.0.0")
FILES = (
    "UnicodeData.txt", "Scripts.txt", "ScriptExtensions.txt", "PropertyValueAliases.txt",
    "CaseFolding.txt",
)
OUT = Path(__file__).resolve().parent.parent / "src" / "emx_regex_cgen" / "_unicode_tables.py"
WIDTH = 92


def fetch(version: str, name: str, cache: Path | None) -> str:
    if cache is not None:
        path = cache / version / name
        if path.exists():
            return path.read_text(encoding="utf-8")
    url = f"https://www.unicode.org/Public/{version}/ucd/{name}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    if cache is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


def categories(text: str) -> list[tuple[int, str]]:
    """Runs of equal general category over U+0000..U+10FFFF: (start, cat)."""
    cat = ["Cn"] * 0x110000
    first = None
    for line in text.splitlines():
        fields = line.split(";")
        cp, name, gc = int(fields[0], 16), fields[1], fields[2]
        if name.endswith(", First>"):
            first = cp
            continue
        lo = first if name.endswith(", Last>") else cp
        first = None
        for c in range(lo, cp + 1):
            cat[c] = gc
    runs = []
    for cp, gc in enumerate(cat):
        if not runs or runs[-1][1] != gc:
            runs.append((cp, gc))
    return runs


def data_lines(text: str):
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            yield [f.strip() for f in line.split(";")]


def script_aliases(text: str) -> dict[str, str]:
    """Short (and other) script aliases → long script name
    (``PropertyValueAliases.txt``, property ``sc``)."""
    out = {}
    for fields in data_lines(text):
        if fields[0] == "sc":
            for alias in (fields[1], *fields[3:]):
                if alias != fields[2]:
                    out[alias] = fields[2]
    return out


def scripts(text: str, aliases: dict[str, str] | None = None) -> dict[str, list[tuple[int, int]]]:
    """Script → its ranges; with *aliases* the file is
    ``ScriptExtensions.txt``: each line lists several short names."""
    out: dict[str, list[tuple[int, int]]] = {}
    for cps, names in data_lines(text):
        lo, _, hi = cps.partition("..")
        for name in names.split() if aliases is not None else [names]:
            name = aliases.get(name, name) if aliases is not None else name
            out.setdefault(name, []).append((int(lo, 16), int(hi or lo, 16)))
    return merge_ranges(out)


def merge_ranges(out: dict[str, list[tuple[int, int]]]) -> dict[str, list[tuple[int, int]]]:
    merged = {}
    for name, ranges in sorted(out.items()):
        ranges.sort()
        acc: list[tuple[int, int]] = []
        for lo, hi in ranges:
            if acc and lo == acc[-1][1] + 1:
                acc[-1] = (acc[-1][0], hi)
            else:
                acc.append((lo, hi))
        merged[name] = acc
    return merged


def case_folds(text: str) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Simple folds (status C and S) and full folds longer than one
    character (status F)."""
    simple: dict[int, int] = {}
    full: dict[int, list[int]] = {}
    for cp, status, target, *_ in data_lines(text):
        codes = [int(t, 16) for t in target.split()]
        if status in ("C", "S"):
            simple[int(cp, 16)] = codes[0]
        elif status == "F":
            full[int(cp, 16)] = codes
    return simple, full


def wrap(items: list[str], indent: str) -> list[str]:
    """``items`` joined by spaces as implicitly concatenated string literals."""
    lines, cur = [], ""
    for item in items:
        if cur and len(indent) + len(cur) + len(item) + 4 > WIDTH:
            lines.append(f'{indent}"{cur} "')
            cur = ""
        cur += (" " if cur else "") + item
    lines.append(f'{indent}"{cur}"')
    return lines


def emit_string(key: str, items: list[str], indent: str) -> list[str]:
    return [f"{indent}{key}: (", *wrap(items, indent + "    "), f"{indent}),"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, help="directory to keep the downloaded files in")
    args = ap.parse_args()

    out = [
        '"""Unicode Character Database tables, generated by',
        "``tools/gen_unicode_tables.py``; do not edit.",
        "",
        "Per Unicode version:",
        "",
        '* ``"categories"``: runs of equal general category, ``"<start> <cat>"``',
        "  (hex start); each run ends where the next one starts, the last at",
        "  U+10FFFF.",
        '* ``"scripts"``: script name → ``"<lo>-<hi>"`` ranges (``Scripts.txt``).',
        '* ``"simple_folds"``: ``"<cp>:<fold>"``, the simple case folding',
        "  (``CaseFolding.txt`` status C and S).",
        '* ``"full_folds"``: ``"<cp>:<fold>,<fold>..."``, the full case folds of',
        "  more than one character (status F).",
        '* ``"script_extensions"``: script name → the ranges whose',
        "  Script_Extensions list it (``ScriptExtensions.txt``; a code point not",
        "  listed there has its script as its only extension).",
        '* ``"script_aliases"``: ``"<alias>:<script>"``, the other names of a',
        "  script (``PropertyValueAliases.txt``: ``Latn``, ``Qaai``).",
        '"""',
        "",
        "TABLES: dict[str, dict] = {",
    ]
    for version in VERSIONS:
        ucd, scr, scx, pva, cf = (fetch(version, name, args.cache) for name in FILES)
        simple, full = case_folds(cf)
        aliases = script_aliases(pva)
        out.append(f'    "{version}": {{')
        out += emit_string(
            '"categories"', [f"{cp:X} {gc}" for cp, gc in categories(ucd)], "        "
        )
        out.append('        "scripts": {')
        for name, ranges in scripts(scr).items():
            items = [f"{lo:X}" + (f"-{hi:X}" if hi != lo else "") for lo, hi in ranges]
            out += emit_string(f'"{name}"', items, "            ")
        out.append("        },")
        out.append('        "script_extensions": {')
        for name, ranges in scripts(scx, aliases).items():
            items = [f"{lo:X}" + (f"-{hi:X}" if hi != lo else "") for lo, hi in ranges]
            out += emit_string(f'"{name}"', items, "            ")
        out.append("        },")
        out += emit_string(
            '"script_aliases"', [f"{a}:{n}" for a, n in sorted(aliases.items())], "        "
        )
        out += emit_string(
            '"simple_folds"', [f"{cp:X}:{t:X}" for cp, t in sorted(simple.items())], "        "
        )
        out += emit_string(
            '"full_folds"',
            [f"{cp:X}:" + ",".join(f"{t:X}" for t in ts) for cp, ts in sorted(full.items())],
            "        ",
        )
        out.append("    },")
    out.append("}")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
