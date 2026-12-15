"""Generate C source code for a bit-parallel NFA matcher."""

from __future__ import annotations

from .c_util import (
    byte_designator,
    byte_literal,
    check_prefix,
    includes,
    main_function,
    metadata_comment,
    pattern_fields,
    storage,
    uint_type,
)
from .result import GeneratedCode


def _mask_lit(value: int, bits: int) -> str:
    """Format *value* as a C unsigned hex literal of the chosen width."""
    if bits <= 8:
        return f"0x{value & 0xff:02x}u"
    if bits <= 16:
        return f"0x{value & 0xffff:04x}u"
    return f"0x{value & 0xffffffff:08x}u"


def _classify_positions(nfa: dict) -> tuple[list[int], dict[int, tuple[int, int]]]:
    """Return the positions with transitions and those emitted inline.

    A position whose transition map has exactly one non-zero entry is
    emitted as an inline comparison ``(b == c) ? mask : 0u`` instead of a
    256-entry lookup table; it maps to ``(byte, mask)``.
    """
    trans_masks = nfa["trans_masks"]
    active = [p for p in range(nfa["num_positions"]) if trans_masks[p]]
    inline: dict[int, tuple[int, int]] = {}
    for p in active:
        non_zero = [(b, v) for b, v in trans_masks[p].items() if v != 0]
        if len(non_zero) == 1:
            inline[p] = non_zero[0]
    return active, inline


class _Reader:
    """How the matcher reads its symbols: bytes, or with *cmap* the
    code-point classes of a bit-parallel NFA over classes
    (:func:`~.codepoint.atoms_bitnfa`; ill-formed UTF-8 does not match)."""

    def __init__(self, nfa: dict, prefix: str) -> None:
        self.classes = nfa.get("classes")
        self.prefix = prefix
        if self.classes is None:
            self.num_symbols, self.var = 256, "b"
            self.cmap = None
        else:
            self.num_symbols, self.var = self.classes.num_classes, "cls"
            self.cmap = nfa["cmap"]

    def designator(self, sym: int) -> str:
        return byte_designator(sym) if self.cmap is None else f"[{sym}]"

    def literal(self, sym: int) -> str:
        return byte_literal(sym) if self.cmap is None else str(sym)

    def globals(self) -> list[str]:
        """The class map (none for bytes)."""
        if self.classes is None or self.cmap is None:  # both or neither
            return []
        from .codegen_codepoint import _class_legend, class_map_lines

        return _class_legend(self.classes) + class_map_lines(
            self.cmap, self.classes.num_classes, self.prefix
        )

    def loop(self, reads: bool) -> list[str]:
        """The head of the loop over the input; it reads the next symbol
        into :attr:`var` (*reads*: some position uses it)."""
        if self.cmap is None:
            return [
                "    for (size_t i = 0; i < len; i++) {",
                "        unsigned char b = (unsigned char)input[i];"
                if reads  # else -Wunused-variable, -Wunused-parameter
                else "        (void)input;",
            ]
        from .codegen_codepoint import ascii_class_expr, class_expr, decode_lines

        return [
            "    const unsigned char *p = (const unsigned char *)input, *end = p + len;",
            "    while (p < end) {",
            "        uint32_t cp = *p++;",
            "        unsigned cls;",
            "        if (cp < 0x80) {",
            f"            cls = {ascii_class_expr(self.cmap, self.prefix, 'cp')};",
            "        } else {",
            *decode_lines("            ", "p", "end", "return false;"),
            f"            cls = {class_expr(self.cmap, self.prefix, 'cp')};",
            "        }",
            *([] if reads else ["        (void)cls;"]),
        ]

    def fields(self) -> list[tuple[str, str]]:
        return [] if self.cmap is None else [("unit", "codepoint")]


def _metadata(
    pattern: str | None,
    flags: str,
    encoding: str,
    unicode_classes: bool,
    syntax: str,
    pcre_options: tuple[str, ...],
    engine: str,
    reader: _Reader,
) -> list[str]:
    fields = [("engine", engine), *reader.fields()]
    if pattern is None:
        return metadata_comment(fields)
    return metadata_comment(
        pattern_fields(
            pattern, flags, encoding, unicode_classes, syntax, pcre_options
        ) + fields
    )


def _emit_single_word(
    nfa: dict,
    state_t: str,
    bits: int,
    *,
    prefix: str,
    emit_main: bool,
    pattern: str | None,
    flags: str,
    encoding: str,
    unicode_classes: bool,
    syntax: str,
    pcre_options: tuple[str, ...],
    linkage: str,
) -> GeneratedCode:
    initial = nfa["initial"]
    accept = nfa["accept"]
    trans_masks = nfa["trans_masks"]

    active_positions, inline = _classify_positions(nfa)
    reader = _Reader(nfa, prefix)
    n_sym = reader.num_symbols

    global_lines: list[str] = reader.globals()
    for p in active_positions:
        if p in inline:
            continue  # replaced by inline expression; no table needed
        masks = trans_masks[p]
        max_val = max(masks.values(), default=0)
        pos_type, pos_bits = uint_type(max_val)
        non_zero = sorted((b, v) for b, v in masks.items() if v != 0)
        if not non_zero:
            row_str = "{ 0 }"
        else:
            entries = [
                f"{reader.designator(b)} = {_mask_lit(v, pos_bits)}"
                for b, v in non_zero
            ]
            row_str = "{ " + ", ".join(entries) + " }"
        global_lines.append(
            f"static const {pos_type} {prefix}_trans_{p}[{n_sym}] = {row_str};"
        )
    globals_str = "\n".join(global_lines)

    match_lines = _metadata(
        pattern, flags, encoding, unicode_classes, syntax, pcre_options,
        f"bitnfa ({state_t})", reader,
    )

    func_name = f"{prefix}_match"
    match_lines.append(f"{storage(linkage)}bool {func_name}(const char *input, size_t len) {{")
    match_lines.append(f"    {state_t} state = {_mask_lit(initial, bits)};")
    match_lines += reader.loop(bool(active_positions))
    match_lines.append(f"        {state_t} next = 0;")
    for p in active_positions:
        state_check = f"state & {_mask_lit(1 << p, bits)}"
        if p in inline:
            b_val, v = inline[p]
            rhs = f"(({reader.var} == {reader.literal(b_val)}) ? {_mask_lit(v, bits)} : 0u)"
        else:
            rhs = f"{prefix}_trans_{p}[{reader.var}]"
        match_lines.append(f"        if ({state_check}) next |= {rhs};")
    match_lines.append("        state = next;")
    match_lines.append("    }")
    match_lines.append(f"    return (state & {_mask_lit(accept, bits)}) != 0;")
    match_lines.append("}")
    match_str = "\n".join(match_lines)

    return GeneratedCode(
        includes=includes(emit_main),
        globals=globals_str,
        match_function=match_str,
        main_function=main_function(func_name) if emit_main else None,
    )


def _emit_array_variant(
    nfa: dict,
    num_words: int,
    *,
    prefix: str,
    emit_main: bool,
    pattern: str | None,
    flags: str,
    encoding: str,
    unicode_classes: bool,
    syntax: str,
    pcre_options: tuple[str, ...],
    linkage: str,
) -> GeneratedCode:
    initial = nfa["initial"]
    accept = nfa["accept"]
    trans_masks = nfa["trans_masks"]

    def to_words(v: int) -> list[int]:
        return [(v >> (w * 32)) & 0xFFFFFFFF for w in range(num_words)]

    init_words = to_words(initial)
    accept_words = to_words(accept)
    active_positions, inline = _classify_positions(nfa)
    reader = _Reader(nfa, prefix)
    n_sym = reader.num_symbols

    global_lines: list[str] = reader.globals()
    for p in active_positions:
        if p in inline:
            continue  # replaced by inline expression; no table needed
        masks = trans_masks[p]
        non_zero = sorted((b, v) for b, v in masks.items() if v != 0)
        if not non_zero:
            global_lines.append(
                f"static const uint32_t {prefix}_trans_{p}[{n_sym}][{num_words}] = {{ 0 }};"
            )
            continue

        entries = []
        for b, v in non_zero:
            words = to_words(v)
            word_str = ", ".join(f"0x{w:08x}u" for w in words)
            entries.append(f"{reader.designator(b)} = {{ {word_str} }}")
        row_str = "{ " + ", ".join(entries) + " }"
        global_lines.append(
            f"static const uint32_t {prefix}_trans_{p}[{n_sym}][{num_words}] = {row_str};"
        )
    globals_str = "\n".join(global_lines)

    match_lines = _metadata(
        pattern, flags, encoding, unicode_classes, syntax, pcre_options,
        f"bitnfa (uint32_t[{num_words}])", reader,
    )

    func_name = f"{prefix}_match"
    match_lines.append(f"{storage(linkage)}bool {func_name}(const char *input, size_t len) {{")
    for w in range(num_words):
        match_lines.append(f"    uint32_t s{w} = 0x{init_words[w]:08x}u;")
    match_lines += reader.loop(bool(active_positions))
    for w in range(num_words):
        match_lines.append(f"        uint32_t n{w} = 0;")
    for p in active_positions:
        word_idx = p // 32
        bit_idx = p % 32
        bit_mask = f"0x{1 << bit_idx:08x}u"
        if p in inline:
            b_val, v = inline[p]
            words = to_words(v)
            assigns = " ".join(
                f"n{w} |= (({reader.var} == {reader.literal(b_val)}) ? 0x{words[w]:08x}u : 0u);"
                for w in range(num_words)
                if words[w] != 0
            )
        else:
            assigns = " ".join(
                f"n{w} |= {prefix}_trans_{p}[{reader.var}][{w}];" for w in range(num_words)
            )
        match_lines.append(f"        if (s{word_idx} & {bit_mask}) {{ {assigns} }}")
    for w in range(num_words):
        match_lines.append(f"        s{w} = n{w};")
    match_lines.append("    }")

    accept_parts = []
    for w in range(num_words):
        if accept_words[w]:
            accept_parts.append(f"(s{w} & 0x{accept_words[w]:08x}u)")
    match_lines.append(
        f"    return ({' || '.join(accept_parts)}) != 0;" if accept_parts else "    return false;"
    )
    match_lines.append("}")
    match_str = "\n".join(match_lines)

    return GeneratedCode(
        includes=includes(emit_main),
        globals=globals_str,
        match_function=match_str,
        main_function=main_function(func_name) if emit_main else None,
    )


def table_bytes(nfa: dict) -> int:
    """The bytes of the transition tables (and class map) the matcher of
    *nfa* emits."""
    reader = _Reader(nfa, "regex")
    active, inline = _classify_positions(nfa)
    num_pos = nfa["num_positions"]
    nbytes = 0 if reader.cmap is None else reader.cmap.nbytes
    for p in active:
        if p in inline:
            continue
        if num_pos > 32:
            nbytes += reader.num_symbols * 4 * ((num_pos + 31) // 32)
        else:
            width = uint_type(max(nfa["trans_masks"][p].values(), default=0))[1]
            nbytes += reader.num_symbols * width // 8
    return nbytes


def generate_bitnfa_c_code(
    nfa: dict,
    *,
    prefix: str = "regex",
    emit_main: bool = False,
    pattern: str | None = None,
    flags: str = "",
    encoding: str = "utf8",
    unicode_classes: bool = False,
    syntax: str = "re2",
    pcre_options: tuple[str, ...] = (),
    linkage: str = "extern",
) -> GeneratedCode:
    """Emit C code for a bit-parallel NFA matcher; over code-point classes
    for an NFA of :func:`~.codepoint.atoms_bitnfa`."""
    check_prefix(prefix)
    storage(linkage)
    num_pos = nfa["num_positions"]

    if num_pos <= 8:
        state_t, bits = "uint8_t", 8
    elif num_pos <= 16:
        state_t, bits = "uint16_t", 16
    elif num_pos <= 32:
        state_t, bits = "uint32_t", 32
    else:
        return _emit_array_variant(
            nfa,
            (num_pos + 31) // 32,
            prefix=prefix,
            emit_main=emit_main,
            pattern=pattern,
            flags=flags,
            encoding=encoding,
            unicode_classes=unicode_classes,
            syntax=syntax,
            pcre_options=pcre_options,
            linkage=linkage,
        )

    return _emit_single_word(
        nfa,
        state_t,
        bits,
        prefix=prefix,
        emit_main=emit_main,
        pattern=pattern,
        flags=flags,
        encoding=encoding,
        unicode_classes=unicode_classes,
        syntax=syntax,
        pcre_options=pcre_options,
        linkage=linkage,
    )
