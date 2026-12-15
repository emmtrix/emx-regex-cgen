"""Code-point DFA → C code emission (``unit="codepoint"``)."""

from __future__ import annotations

from .c_util import (
    byte_literal,
    check_prefix,
    includes,
    main_function,
    metadata_comment,
    pattern_fields,
    storage,
    uint_type,
)
from .codegen import _Tables, _transition_tables
from .codepoint import (
    MAX_CP,
    SURROGATES,
    ClassMap,
    ClassRuns,
    CodepointDFA,
    CodepointScanDFA,
)
from .result import GeneratedCode


def _cp_text(cp: int) -> str:
    return byte_literal(cp) if cp < 0x7F else f"U+{cp:04X}"


def _class_legend(cdfa: CodepointDFA | CodepointScanDFA | ClassRuns) -> list[str]:
    """A comment naming the code points of each class (at most four ranges;
    surrogates are left out, they never match)."""
    ranges: list[list[tuple[int, int]]] = [[] for _ in range(cdfa.num_classes)]
    ends = [start - 1 for start, _ in cdfa.runs[1:]] + [MAX_CP]
    lo_s, hi_s = SURROGATES
    for (start, cls), end in zip(cdfa.runs, ends):
        for lo, hi in ((start, min(end, lo_s - 1)), (max(start, hi_s + 1), end)):
            if lo > hi:
                continue
            ranges[cls].append((lo, hi))
    lines = ["/* code point classes:"]
    for c, rs in enumerate(ranges):
        text = ", ".join(
            _cp_text(lo) if lo == hi else f"{_cp_text(lo)}-{_cp_text(hi)}" for lo, hi in rs[:4]
        )
        lines.append(f" * {c:>3}: {text}{', ...' if len(rs) > 4 else ''}")
    return lines + [" */"]


def _array(c_type: str, name: str, values: list[int]) -> list[str]:
    lines = [f"static const {c_type} {name}[{len(values)}] = {{"]
    for i in range(0, len(values), 16):
        row = ", ".join(str(v) for v in values[i:i + 16])
        lines.append(f"    {row}{',' if i + 16 < len(values) else ''}")
    return lines + ["};"]


def class_map_lines(cmap: ClassMap, num_classes: int, prefix: str) -> list[str]:
    """The C arrays of *cmap*: ``<prefix>_cp_stage1``, ``_cp_stage2`` (the
    upper stages, if any), ``<prefix>_cp_class`` and ``<prefix>_ascii_class``
    (if the leaf blocks are shorter than ASCII)."""
    class_t = uint_type(num_classes - 1)[0]
    lines: list[str] = []
    if cmap.ascii is not None:
        lines += _array(class_t, f"{prefix}_ascii_class", cmap.ascii) + [""]
    for i, table in enumerate(cmap.tables):
        if i == len(cmap.tables) - 1:
            lines += _array(class_t, f"{prefix}_cp_class", table) + [""]
        else:
            c_type = uint_type(max(table))[0]
            lines += _array(c_type, f"{prefix}_cp_stage{i + 1}", table) + [""]
    return lines


def ascii_class_expr(cmap: ClassMap, prefix: str, cp: str) -> str:
    """C expression for the class of ASCII code point *cp*."""
    if cmap.ascii_class is not None:
        return str(cmap.ascii_class)
    table = "ascii_class" if cmap.ascii is not None else "cp_class"
    return f"{prefix}_{table}[{cp}]"


def class_expr(cmap: ClassMap, prefix: str, cp: str) -> str:
    """C expression for the class of non-ASCII code point *cp* (a variable
    name)."""
    if cmap.limit == 128:
        return str(cmap.default)
    names = [f"{prefix}_cp_stage{i + 1}" for i in range(len(cmap.tables) - 1)]
    names.append(f"{prefix}_cp_class")
    # Index into the top stage, then into each lower stage's block.
    shift = sum(cmap.bits)
    expr = f"{names[0]}[{cp} >> {shift}]" if shift else f"{names[0]}[{cp}]"
    for name, bits in zip(names[1:], cmap.bits):
        shift -= bits
        low = f"({cp} >> {shift})" if shift else cp
        expr = f"{name}[({expr} << {bits}) | ({low} & {(1 << bits) - 1})]"
    return f"{cp} < {cmap.limit} ? {expr} : {cmap.default}"


def decode_lines(indent: str, ptr: str, end: str, fail: str) -> list[str]:
    """C statements that decode the rest of a multi-byte character whose
    lead byte is in ``uint32_t cp`` and *ptr* points behind, into ``cp``,
    and advance *ptr*.  Ill-formed UTF-8 (a stray continuation byte, an
    overlong form, a surrogate, more than U+10FFFF, a truncated sequence)
    executes *fail*."""
    return [f"{indent}{line}" for line in [
        "if (cp < 0xC2 || cp > 0xF4)",
        f"    {fail}",
        "int n = cp >= 0xF0 ? 3 : cp >= 0xE0 ? 2 : 1;",
        f"if ({end} - {ptr} < n)",
        f"    {fail}",
        "cp &= 0x3Fu >> n;",
        "for (int k = 0; k < n; k++) {",
        f"    if (({ptr}[k] & 0xC0) != 0x80)",
        f"        {fail}",
        f"    cp = (cp << 6) | ({ptr}[k] & 0x3F);",
        "}",
        f"{ptr} += n;",
        "if (n > 1 && (cp < (n == 2 ? 0x800u : 0x10000u) || cp > 0x10FFFF",
        "              || (cp >= 0xD800 && cp <= 0xDFFF)))",
        f"    {fail}",
    ]]


def codepoint_tables(
    cdfa: CodepointDFA | CodepointScanDFA,
    cmap: ClassMap,
    *,
    prefix: str,
    row_dedup: str,
    comb_compression: str,
    size_threshold: int,
) -> _Tables:
    """The transition table of *cdfa*; its ``nbytes`` include *cmap*."""
    trans = {
        (s, c): t
        for s, row in enumerate(cdfa.transitions)
        for c, t in enumerate(row)
        if t
    }
    return _transition_tables(
        cdfa.num_states,
        trans,
        prefix=prefix,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        alphabet_compression="no",
        size_threshold=size_threshold,
        num_symbols=cdfa.num_classes,
        map_bytes=cmap.nbytes,
    )


def generate_codepoint_c_code(
    cdfa: CodepointDFA,
    cmap: ClassMap,
    *,
    prefix: str = "regex",
    emit_main: bool = False,
    row_dedup: str = "auto",
    comb_compression: str = "auto",
    size_threshold: int = 8192,
    pattern: str | None = None,
    flags: str = "",
    encoding: str = "utf8",
    early_exit: bool = False,
    unicode_classes: bool = False,
    syntax: str = "re2",
    pcre_options: tuple[str, ...] = (),
    linkage: str = "extern",
) -> GeneratedCode:
    """Emit C code for a table-driven matcher over code-point classes."""
    check_prefix(prefix)
    spec = storage(linkage)
    tables = codepoint_tables(
        cdfa,
        cmap,
        prefix=prefix,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        size_threshold=size_threshold,
    )
    global_lines = _class_legend(cdfa)
    global_lines += class_map_lines(cmap, cdfa.num_classes, prefix)
    global_lines += tables.lines

    fields: list[tuple[str, str]] = []
    if pattern is not None:
        fields += pattern_fields(
            pattern, flags, encoding, unicode_classes, syntax, pcre_options
        )
    fields += [
        ("unit", "codepoint"),
        ("row-deduplication", "yes" if tables.row_dedup else "no"),
        *tables.comb_field(),
        ("early-exit", "yes" if early_exit else "no"),
    ]
    func_name = f"{prefix}_match"
    lines = metadata_comment(fields)
    lines += [
        f"{spec}bool {func_name}(const char *input, size_t len) {{",
        "    const unsigned char *p = (const unsigned char *)input, *end = p + len;",
        f"    {tables.state_t} state = {cdfa.initial};",
        "    while (p < end) {",
    ]
    lines += [
        "        uint32_t cp = *p++;",
        "        unsigned cls;",
        "        if (cp < 0x80) {",
        f"            cls = {ascii_class_expr(cmap, prefix, 'cp')};",
        "        } else {",
    ]
    lines += decode_lines("            ", "p", "end", "return false;")
    lines += [
        f"            cls = {class_expr(cmap, prefix, 'cp')};",
        "        }",
        f"        state = {tables.next_state(prefix, 'cls')};",
    ]
    if early_exit:
        lines.append("        if (state == 0) break;")
    lines += [
        "    }",
        f"    return state >= {cdfa.first_accept};",
        "}",
    ]
    return GeneratedCode(
        includes=includes(emit_main),
        globals="\n".join(global_lines),
        match_function="\n".join(lines),
        main_function=main_function(func_name) if emit_main else None,
    )
