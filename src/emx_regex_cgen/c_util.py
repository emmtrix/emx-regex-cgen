"""Helpers shared by the C code emitters."""

from __future__ import annotations

import re

_C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def check_prefix(prefix: str) -> None:
    """Raise :class:`ValueError` unless *prefix* is a C identifier.

    It starts every generated name (``<prefix>_match``), so anything else
    would produce C that does not compile.
    """
    if not isinstance(prefix, str) or not _C_IDENTIFIER.fullmatch(prefix):
        raise ValueError(f"prefix must be a C identifier, got {prefix!r}")


# Invisible characters that change the layout or the display order of the
# text: the bidirectional controls (ALM, LRM, RLM, LRE..RLO, LRI..PDI) and
# the line and paragraph separators.  A fixed list, so the output does not
# depend on the Unicode version of the Python running the generator.
_FORMAT_CONTROLS = frozenset(
    chr(c) for c in (0x061C, 0x200E, 0x200F, *range(0x2028, 0x202F), *range(0x2066, 0x206A))
)


def comment_text(text: str) -> str:
    r"""Make *text* safe to embed inside a C block comment.

    ``*/`` would end the comment early and ``/*`` triggers ``-Wcomment``;
    both are broken up with a backslash.  Line breaks and other control
    characters are written as escapes so the comment keeps its layout;
    so are the C1 controls, the line/paragraph separators and the
    bidirectional controls (gcc's ``-Wbidi-chars`` warns about these in
    a comment, and they would reorder the text in an editor).
    """
    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F:
            out.append(f"\\x{ord(ch):02x}")
        elif ch in _FORMAT_CONTROLS:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out).replace("*/", "*\\/").replace("/*", "/\\*")


def uint_type(max_val: int) -> tuple[str, int]:
    """Return the narrowest unsigned C type (and its width) holding *max_val*."""
    if max_val <= 0xFF:
        return "uint8_t", 8
    if max_val <= 0xFFFF:
        return "uint16_t", 16
    return "uint32_t", 32


def byte_literal(b: int) -> str:
    """Return byte *b* as a C character literal when printable, else as a number."""
    if 32 <= b <= 126:
        c = chr(b)
        if c in "'\\":
            return f"'\\{c}'"
        return f"'{c}'"
    return str(b)


def byte_designator(b: int) -> str:
    """Return a C array designator (``['a']`` / ``[10]``) for byte *b*."""
    return f"[{byte_literal(b)}]"


LINKAGES = ("extern", "static")


def storage(linkage: str) -> str:
    """The storage-class specifier that starts the definition of an
    emitted entry function: ``""`` for *linkage* ``"extern"``,
    ``"static "`` for ``"static"`` (helper functions are always static)."""
    if linkage not in LINKAGES:
        allowed = ", ".join(repr(v) for v in LINKAGES)
        raise ValueError(f"linkage must be one of {allowed}, got {linkage!r}")
    return "static " if linkage == "static" else ""


def includes(emit_main: bool) -> list[str]:
    """Headers the generated code needs."""
    out = ["stddef.h", "stdbool.h", "stdint.h"]
    if emit_main:
        out.extend(["string.h", "stdio.h"])
    return out


def main_function(func_name: str) -> str:
    """A ``main()`` that matches ``argv[1]`` (exit 0 = match, 1 = no match, 2 = usage)."""
    return "\n".join([
        "int main(int argc, char *argv[]) {",
        "    if (argc != 2) {",
        '        fprintf(stderr, "Usage: %s <input>\\n", argv[0]);',
        "        return 2;",
        "    }",
        f"    return {func_name}(argv[1], strlen(argv[1])) ? 0 : 1;",
        "}",
    ])


def pattern_fields(
    pattern: str,
    flags: str,
    encoding: str,
    unicode_classes: bool,
    syntax: str = "re2",
    pcre_options: tuple[str, ...] = (),
) -> list[tuple[str, str]]:
    """Metadata fields that describe the compiled pattern and its options.

    ``syntax``, ``pcre-options`` and ``unicode-classes`` appear only when
    not the default, so output for the default options is unchanged.
    """
    fields = [("regex", f'"{comment_text(pattern)}"')]
    if syntax != "re2":
        fields.append(("syntax", syntax))
    if pcre_options:
        fields.append(("pcre-options", ", ".join(pcre_options)))
    fields += [
        ("flags", f'"{comment_text(flags)}"'),
        ("encoding", encoding),
    ]
    if unicode_classes:
        fields.append(("unicode-classes", "yes"))
    return fields


def metadata_comment(fields: list[tuple[str, str]]) -> list[str]:
    """Format ``key: value`` lines as a C block comment with aligned values."""
    if len(fields) == 1:
        key, value = fields[0]
        return [f"/* {key}: {value} */"]
    width = max(len(key) for key, _ in fields) + 1
    lines = [
        f"{'/*' if i == 0 else ' *'} {key + ':':<{width}} {value}"
        for i, (key, value) in enumerate(fields)
    ]
    lines.append(" */")
    return lines
