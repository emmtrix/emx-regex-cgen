"""Generate ``src/emx_regex_cgen/_unicode_tables.py`` from the Unicode
Character Database.

Each pattern syntax uses the Unicode version of the engine it imitates
(``unicode_data.UNICODE_VERSIONS``), so the generated C code does not
depend on the Python that runs the generator.  Run from the repository root::

    python tools/gen_unicode_tables.py [--cache DIR]

It downloads ``UnicodeData.txt``, ``Scripts.txt``, ``ScriptExtensions.txt``,
``PropertyValueAliases.txt`` and ``CaseFolding.txt`` of each version from
unicode.org (kept in ``--cache`` if given), and for the binary properties
and Bidi_Class of the PCRE syntax's version (:data:`PROPERTY_VERSION`)
``PropertyAliases.txt``, ``PropList.txt``, ``DerivedCoreProperties.txt``,
``emoji/emoji-data.txt``, ``BidiMirroring.txt``,
``extracted/DerivedBidiClass.txt`` and ``auxiliary/GraphemeBreakProperty.txt``.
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
# Binary properties and Bidi_Class: PCRE2 10.46 (Unicode 16.0) only.
PROPERTY_VERSION = "16.0.0"
PROPERTY_FILES = (
    "PropList.txt", "DerivedCoreProperties.txt", "emoji/emoji-data.txt",
)
# The binary properties PCRE2 10.46 knows (all of PropertyAliases.txt but
# the Other_* contributory ones, Hyphen, the composition/normalization ones
# and the kEH_* ones); Bidi_Mirrored is PCRE2's: the code points that
# BidiMirroring.txt pairs with a mirror glyph.
BINARY = (
    "ASCII_Hex_Digit", "Alphabetic", "Bidi_Control", "Bidi_Mirrored", "Case_Ignorable",
    "Cased", "Changes_When_Casefolded", "Changes_When_Casemapped", "Changes_When_Lowercased",
    "Changes_When_Titlecased", "Changes_When_Uppercased", "Dash",
    "Default_Ignorable_Code_Point", "Deprecated", "Diacritic", "Emoji", "Emoji_Component",
    "Emoji_Modifier", "Emoji_Modifier_Base", "Emoji_Presentation", "Extended_Pictographic",
    "Extender", "Grapheme_Base", "Grapheme_Extend", "Grapheme_Link", "Hex_Digit",
    "IDS_Binary_Operator", "IDS_Trinary_Operator", "IDS_Unary_Operator",
    "ID_Compat_Math_Continue", "ID_Compat_Math_Start", "ID_Continue", "ID_Start",
    "Ideographic", "Join_Control", "Logical_Order_Exception", "Lowercase", "Math",
    "Modifier_Combining_Mark", "Noncharacter_Code_Point", "Pattern_Syntax",
    "Pattern_White_Space", "Prepended_Concatenation_Mark", "Quotation_Mark", "Radical",
    "Regional_Indicator", "Sentence_Terminal", "Soft_Dotted", "Terminal_Punctuation",
    "Unified_Ideograph", "Uppercase", "Variation_Selector", "White_Space", "XID_Continue",
    "XID_Start",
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
        if name.endswith(", Last>"):
            assert first is not None  # the range's "First>" line came before
            lo = first
        else:
            lo = cp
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


def binary_properties(texts: list[str], mirroring: str) -> dict[str, list[tuple[int, int]]]:
    """The ranges of each property of :data:`BINARY` (``<range>; <name>``
    lines of *texts*; Bidi_Mirrored from ``BidiMirroring.txt``)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for text in texts:
        for fields in data_lines(text):
            if len(fields) == 2 and fields[1] in BINARY and fields[1] != "Bidi_Mirrored":
                lo, _, hi = fields[0].partition("..")
                out.setdefault(fields[1], []).append((int(lo, 16), int(hi or lo, 16)))
    out["Bidi_Mirrored"] = [(int(f[0], 16), int(f[0], 16)) for f in data_lines(mirroring)]
    assert set(out) == set(BINARY), set(BINARY) - set(out)
    return merge_ranges(out)


def binary_aliases(text: str) -> dict[str, str]:
    """Other names → long name of the properties of :data:`BINARY`
    (``PropertyAliases.txt``: ``AHex``, ``space``)."""
    out = {}
    for fields in data_lines(text):
        if fields[1] in BINARY:
            for alias in (fields[0], *fields[2:]):
                if alias != fields[1]:
                    out[alias] = fields[1]
    return out


def bidi_classes(text: str, aliases: dict[str, str]) -> dict[str, list[tuple[int, int]]]:
    """Bidi_Class short value → its ranges over U+0000..U+10FFFF
    (``DerivedBidiClass.txt``, unlisted code points by its ``@missing``
    lines; *aliases*: long → short value)."""
    bc = [""] * 0x110000
    lines = text.splitlines()
    missing = [ln[len("# @missing:"):] for ln in lines if ln.startswith("# @missing:")]
    for line in [*missing, *lines]:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        cps, value = (f.strip() for f in line.split(";"))
        lo, _, hi = cps.partition("..")
        value = aliases.get(value, value)
        for cp in range(int(lo, 16), int(hi or lo, 16) + 1):
            bc[cp] = value
    assert "" not in bc, f"no Bidi_Class for U+{bc.index(''):04X}"
    out: dict[str, list[tuple[int, int]]] = {}
    for cp, value in enumerate(bc):
        out.setdefault(value, []).append((cp, cp))
    return merge_ranges(out)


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


def ranges_text(ranges: list[tuple[int, int]]) -> list[str]:
    return [f"{lo:X}" + (f"-{hi:X}" if hi != lo else "") for lo, hi in ranges]


def property_tables(version: str, pva: str, cache: Path | None) -> list[str]:
    """The ``binary``, ``binary_aliases`` and ``bidi_classes`` entries."""
    texts = [fetch(version, name, cache) for name in PROPERTY_FILES]
    props = binary_properties(texts, fetch(version, "BidiMirroring.txt", cache))
    out = ['        "binary": {']
    for name, ranges in props.items():
        out += emit_string(f'"{name}"', ranges_text(ranges), "            ")
    out.append("        },")
    aliases = binary_aliases(fetch(version, "PropertyAliases.txt", cache))
    out += emit_string(
        '"binary_aliases"', [f"{a}:{n}" for a, n in sorted(aliases.items())], "        "
    )
    long_short = {f[2]: f[1] for f in data_lines(pva) if f[0] == "bc"}
    out.append('        "bidi_classes": {')
    text = fetch(version, "extracted/DerivedBidiClass.txt", cache)
    for value, ranges in bidi_classes(text, long_short).items():
        out += emit_string(f'"{value}"', ranges_text(ranges), "            ")
    out.append("        },")
    out.append('        "grapheme_breaks": {')
    text = fetch(version, "auxiliary/GraphemeBreakProperty.txt", cache)
    for value, ranges in grapheme_breaks(text).items():
        out += emit_string(f'"{value}"', ranges_text(ranges), "            ")
    out.append("        },")
    return out


def grapheme_breaks(text: str) -> dict[str, list[tuple[int, int]]]:
    """Grapheme_Cluster_Break value → ranges (``GraphemeBreakProperty.txt``;
    code points not listed are ``Other``, which is left out)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for rng, value, *_ in data_lines(text):
        lo, _, hi = rng.partition("..")
        out.setdefault(value, []).append((int(lo, 16), int(hi or lo, 16)))
    return merge_ranges(out)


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
        "",
        f"Only for {PROPERTY_VERSION} (PCRE2's version):",
        "",
        '* ``"binary"``: binary property (long name) → ranges, as PCRE2 10.46',
        "  has them (``Bidi_Mirrored``: the code points of ``BidiMirroring.txt``).",
        '* ``"binary_aliases"``: ``"<alias>:<name>"`` (``PropertyAliases.txt``).',
        '* ``"bidi_classes"``: Bidi_Class short value → ranges',
        "  (``extracted/DerivedBidiClass.txt``, with its defaults).",
        '* ``"grapheme_breaks"``: Grapheme_Cluster_Break value → ranges',
        "  (``auxiliary/GraphemeBreakProperty.txt``; ``Other`` left out).",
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
        if version == PROPERTY_VERSION:
            out += property_tables(version, pva, args.cache)
        out.append("    },")
    out.append("}")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
