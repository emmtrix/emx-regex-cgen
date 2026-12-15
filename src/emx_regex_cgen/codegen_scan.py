"""Generate a C search function (``<prefix>_find``) from a scan DFA."""

from __future__ import annotations

from typing import Any

from .c_util import (
    check_prefix,
    includes,
    metadata_comment,
    pattern_fields,
    storage,
    uint_type,
)
from .codegen import _Tables, _transition_tables
from .codepoint import ClassMap, CodepointScanDFA
from .result import GeneratedCode


def _array(lines: list[str], decl: str, values: list[int]) -> None:
    """Append a ``static const`` array, 16 values per line."""
    lines.append(f"{decl} = {{")
    for i in range(0, len(values), 16):
        chunk = ", ".join(str(v) for v in values[i : i + 16])
        lines.append(f"    {chunk}{',' if i + 16 < len(values) else ''}")
    lines.append("};")


def _lookahead_function(
    name: str, title: str, la, sizes: dict, classes: tuple[str, int] | None = None
) -> tuple[list[str], int]:
    """``<name>(s, len, pos)``: whether look-ahead *la* holds at *pos*, and
    the bytes of its tables.  It runs the DFA of R·Σ* from *pos* until the
    check is decided, or to the end of the input.  With *classes*
    ``(prefix, num_classes)`` the DFA reads the classes that
    ``<prefix>_next_class`` returns instead of bytes."""
    n = 1 + max(max(s, t) for (s, _), t in la.transitions.items())
    if classes is None:
        tables = _transition_tables(n, la.transitions, prefix=name, **sizes)
        step = [f"        state = {tables.next_state(name, 's[pos]')};", "        pos++;"]
    else:
        la_sizes: dict[str, Any] = {**sizes, "alphabet_compression": "no"}
        tables = _transition_tables(
            n, la.transitions, prefix=name, **la_sizes, num_symbols=classes[1] + 1
        )
        step = [
            f"        unsigned cls = {classes[0]}_next_class(s, len, &pos);",
            f"        state = {tables.next_state(name, 'cls')};",
        ]
    verdict = []
    for st in range(n):
        res = la.decided(st)
        verdict.append(int(la.at_end(st)) if not isinstance(res, bool) else 3 - res)
    lines = ["", f"/* {title} */", *tables.lines]
    lines.append("/* 0: undecided, fails at the end of the input; 1: undecided, holds there;")
    lines.append(" * 2: holds; 3: fails. */")
    _array(lines, f"static const uint8_t {name}_verdict[{n}]", verdict)
    lines += [
        "",
        f"static bool {name}(const unsigned char *s, size_t len, size_t pos) {{",
        f"    {tables.state_t} state = {la.initial};",
        "    for (;;) {",
        f"        unsigned v = {name}_verdict[state];",
        "        if (v >= 2) return v == 2;",
        "        if (pos == len) return v == 1;",
        *step,
        "    }",
        "}",
    ]
    return lines, tables.nbytes + n


def _lookahead_lines(
    checks: dict, lookaheads: list, prefix: str, sizes: dict,
    cmap: ClassMap | None = None, num_classes: int | None = None,
) -> tuple[list[str], int]:
    """The C functions ``<prefix>_la<k>`` that evaluate the look-aheads the
    check states name, and the bytes of their tables.  With *cmap* they
    read the classes of *cmap* (``num_classes``: an ill-formed character),
    which ``<prefix>_next_class`` looks up."""
    lines: list[str] = []
    nbytes = 0
    classes = None
    if cmap is not None:
        assert num_classes is not None
        lines += _next_class_lines(cmap, num_classes, prefix)
        classes = (prefix, num_classes)
    for k in sorted({idx for las, _ in checks.values() for idx in las}):
        la = lookaheads[k]
        title = f"Look-ahead {k}: {'(?!' if la.negate else '(?='}...)"
        more, size = _lookahead_function(f"{prefix}_la{k}", title, la, sizes, classes)
        lines += more
        nbytes += size
    return lines, nbytes


def _next_class_lines(cmap: ClassMap, num_classes: int, prefix: str) -> list[str]:
    """``<prefix>_next_class(s, len, &pos)``: the class of the character
    at *pos* (*num_classes* if it is ill-formed), *pos* moved past it."""
    from .codegen_codepoint import ascii_class_expr, class_expr, decode_lines

    fail = f"{{ *pos += 1; return {num_classes}; }}"
    return [
        "",
        f"/* The class of the character at *pos ({num_classes}: ill-formed); *pos moves",
        " * past it. */",
        f"static unsigned {prefix}_next_class(const unsigned char *s, size_t len, size_t *pos) {{",
        "    const unsigned char *p = s + *pos, *e = s + len;",
        "    uint32_t cp = *p++;",
        "    unsigned cls;",
        "    if (cp < 0x80) {",
        f"        cls = {ascii_class_expr(cmap, prefix, 'cp')};",
        "    } else {",
        *decode_lines("        ", "p", "e", fail),
        f"        cls = {class_expr(cmap, prefix, 'cp')};",
        "    }",
        "    *pos = (size_t)(p - s);",
        "    return cls;",
        "}",
    ]


def _start_tables(
    initial: list[int], search_start: bool = False
) -> tuple[list[tuple[list[int], list[int], list[int]]], list[int]]:
    """Per block of ``initial`` (see :func:`~.scan.compile_scan`; with
    *search_start* a second one for where the search started): the start
    states by the byte before the start (256: none), by the class mask of
    a non-ASCII character before it, and the bits of that mask that change
    the start state.  Also all those bits."""
    blocks = [initial[: len(initial) // 2], initial[len(initial) // 2 :]] if search_start \
        else [initial]
    parts = []
    for block in blocks:
        by_prev, by_mask = block[:257], block[257:]
        bits = [
            i for i in range(len(by_mask).bit_length() - 1)
            if any(by_mask[m] != by_mask[m ^ 1 << i] for m in range(len(by_mask)))
        ]
        parts.append((by_prev, by_mask, bits))
    return parts, sorted({i for *_, bits in parts for i in bits})


def _prev_mask_lines(
    prev_classes: list, bits: list[int], prefix: str, sizes: dict
) -> tuple[list[str], int]:
    """``<prefix>_prev_mask(s, pos)``: the class mask of the character that
    ends at *pos* (> 0), as far as *bits* go, and the bytes of the tables."""
    lines: list[str] = []
    nbytes = 0
    for i in bits:
        more, size = _lookahead_function(
            f"{prefix}_pc{i}", f"Look-ahead (?=C) of class {i} of the character before the start.",
            prev_classes[i], sizes,
        )
        lines += more
        nbytes += size
    mask = " | ".join(f"(unsigned){prefix}_pc{i}(s, pos, i) << {i}" if i
                      else f"(unsigned){prefix}_pc{i}(s, pos, i)" for i in bits)
    lines += [
        "",
        "/* The class mask of the character that ends at pos (> 0): bit i when",
        " * look-ahead pc<i> holds at its first byte. */",
        f"static unsigned {prefix}_prev_mask(const unsigned char *s, size_t pos) {{",
        "    size_t i = pos - 1;",
        "    while (i > 0 && pos - i < 4 && (s[i] & 0xC0) == 0x80) i--;",
        f"    return {mask};",
        "}",
    ]
    return lines, nbytes


def _resolve_lines(checks: dict, state_t: str, prefix: str) -> list[str]:
    """``<prefix>_resolve``: the successor of a check state for the results
    of its look-aheads at *pos*."""
    lines = [
        "",
        "/* The successor of check state `state` for the look-aheads at pos. */",
        f"static {state_t} {prefix}_resolve(const unsigned char *s, size_t len, size_t pos,",
        f"{' ' * len(f'static {state_t} {prefix}_resolve(')}{state_t} state) {{",
        "    switch (state) {",
    ]
    for st, (las, targets) in checks.items():
        calls = [f"{prefix}_la{k}(s, len, pos)" for k in las]
        if len(las) == 1:
            lines.append(f"    case {st}: return {calls[0]} ? {targets[1]} : {targets[0]};")
            continue
        mask = " | ".join(f"(unsigned){c} << {j}" if j else f"(unsigned){c}"
                          for j, c in enumerate(calls))
        lines += [
            f"    case {st}: {{",
            f"        static const {state_t} next[{len(targets)}] = {{"
            f"{', '.join(map(str, targets))}}};",
            f"        return next[{mask}];",
            "    }",
        ]
    lines += ["    default: return state;", "    }", "}"]
    return lines


def scan_tables(
    dfa: dict | CodepointScanDFA,
    cmap: ClassMap | None,
    *,
    prefix: str,
    row_dedup: str,
    comb_compression: str,
    alphabet_compression: str,
    size_threshold: int,
) -> tuple[_Tables, int]:
    """The transition tables of scan DFA *dfa* (a byte DFA, or with its
    class map *cmap* a code-point DFA) and the bytes of all its tables."""
    d = dfa if isinstance(dfa, dict) else dfa._asdict()
    if cmap is None:
        tables = _transition_tables(
            d["num_states"],
            d["transitions"],
            prefix=prefix,
            row_dedup=row_dedup,
            comb_compression=comb_compression,
            alphabet_compression=alphabet_compression,
            size_threshold=size_threshold,
        )
        match_back, eoi_back, initial = d["match_back"], d["eoi_back"], d["initial"]
    else:
        from .codegen_codepoint import codepoint_tables

        assert isinstance(dfa, CodepointScanDFA)

        tables = codepoint_tables(
            dfa,
            cmap,
            prefix=prefix,
            row_dedup=row_dedup,
            comb_compression=comb_compression,
            size_threshold=size_threshold,
        )
        match_back, eoi_back, initial = dfa.match_back, dfa.eoi_back, dfa.initial
        if any(dfa.fail_back):
            eoi_back = eoi_back + dfa.fail_back
    back_bits = uint_type(max(match_back + eoi_back))[1]
    nbytes = tables.nbytes + (len(match_back) + len(eoi_back)) * back_bits // 8
    checks = d.get("checks") or {}
    if checks:
        sizes = dict(row_dedup=row_dedup, comb_compression=comb_compression,
                     alphabet_compression=alphabet_compression, size_threshold=size_threshold)
        class_la = cmap is not None and d["class_lookaheads"]
        nbytes += _lookahead_lines(
            checks, d["lookaheads"], prefix, sizes,
            *((cmap, d["num_classes"]) if class_la else ()),
        )[1]
        # The next[] arrays of <prefix>_resolve (one look-ahead: a ternary).
        state_bits = uint_type(len(match_back) - 1)[1]
        nbytes += sum(len(t) for las, t in checks.values() if len(las) > 1) * state_bits // 8
    search_start = d.get("search_start", False)
    parts, all_bits = _start_tables(initial, search_start)
    state_bits = uint_type(len(match_back) - 1)[1]
    if all_bits:
        sizes = dict(row_dedup=row_dedup, comb_compression=comb_compression,
                     alphabet_compression=alphabet_compression, size_threshold=size_threshold)
        nbytes += _prev_mask_lines(d["prev_classes"], all_bits, prefix, sizes)[1]
    for by_prev, by_mask, bits in parts:
        if bits:
            nbytes += len(by_mask) * state_bits // 8
        if len(set(by_prev)) > 1:
            nbytes += 257 * state_bits // 8
    return tables, nbytes


def generate_scan_c_code(
    dfa: dict | CodepointScanDFA,
    cmap: ClassMap | None = None,
    *,
    prefix: str = "regex",
    emit_main: bool = False,
    row_dedup: str = "auto",
    comb_compression: str = "auto",
    alphabet_compression: str = "auto",
    size_threshold: int = 8192,
    pattern: str | None = None,
    flags: str = "",
    encoding: str = "utf8",
    unicode_classes: bool = False,
    syntax: str = "re2",
    pcre_options: tuple[str, ...] = (),
    linkage: str = "extern",
) -> GeneratedCode:
    """Emit ``bool <prefix>_find(input, len, from, *start, *end)``.

    It reports the leftmost match at or after *from* and, of the matches
    starting there, the one a backtracking engine finds first (see
    :mod:`.scan`).  In UTF-8 mode matches start on character boundaries.
    Oniguruma's ``\\G`` holds at the first position tried, *from*.

    With *cmap*, *dfa* is a code-point scan DFA (``unit="codepoint"``):
    the search decodes UTF-8 and stops a match attempt at the first
    ill-formed character.
    """
    check_prefix(prefix)
    spec = storage(linkage)
    tables, _ = scan_tables(
        dfa,
        cmap,
        prefix=prefix,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        alphabet_compression=alphabet_compression,
        size_threshold=size_threshold,
    )
    class_la = None
    if cmap is not None:
        from .codegen_codepoint import _class_legend, class_map_lines

        assert isinstance(dfa, CodepointScanDFA)
        lines = _class_legend(dfa) + class_map_lines(cmap, dfa.num_classes, prefix)
        if dfa.class_lookaheads:
            class_la = (cmap, dfa.num_classes)
    else:
        lines = []
    dfa = dfa if isinstance(dfa, dict) else dfa._asdict()
    n = dfa["num_states"]
    state_t = tables.state_t
    lines += tables.lines

    lines.append("")
    if cmap is None:
        lines.append(
            "/* A match ends match_back[s] bytes before the position after the byte that"
        )
        lines.append(" * led to state s (0: none); at the end of the input, eoi_back[s] - 1 bytes")
        lines.append(" * before the end (0: none).  The last match reported is the best one. */")
    else:
        lines.append(
            "/* A match ends match_back[s] - 1 bytes before the start of the character"
        )
        lines.append(" * that led to state s (0: none); at the end of the input, eoi_back[s] - 1")
        lines.append(" * bytes before the end (0: none).  The last match reported is the best")
        lines.append(" * one. */")
    fail_back = dfa.get("fail_back") if any(dfa.get("fail_back", ())) else None
    back_t, _ = uint_type(max(dfa["match_back"] + dfa["eoi_back"] + (fail_back or [])))
    _array(lines, f"static const {back_t} {prefix}_match_back[{n}]", dfa["match_back"])
    lines.append("")
    _array(lines, f"static const {back_t} {prefix}_eoi_back[{n}]", dfa["eoi_back"])
    if fail_back:
        lines.append("")
        lines.append(
            "/* An ill-formed character in state s reads as byte 0xFF, which no character"
        )
        lines.append(" * contains: it ends the match attempt, and a match ends fail_back[s] - 1")
        lines.append(" * bytes before its start (0: none). */")
        _array(lines, f"static const {back_t} {prefix}_fail_back[{n}]", fail_back)

    # Start state by the byte before the start position (256: none).
    search_start = dfa.get("search_start", False)
    parts, all_bits = _start_tables(dfa["initial"], search_start)
    # Oniguruma's look-behinds and \b: after a non-ASCII byte the start
    # state depends on the classes of the character it ends.
    if all_bits:
        sizes = dict(row_dedup=row_dedup, comb_compression=comb_compression,
                     alphabet_compression=alphabet_compression, size_threshold=size_threshold)
        lines += _prev_mask_lines(dfa["prev_classes"], all_bits, prefix, sizes)[0]
    exprs = []
    for (by_prev, by_mask, bits), (sfx, where) in zip(
        parts, [("", ""), ("_g", " where the search started (\\G)")]
    ):
        if len(set(by_prev)) > 1:
            lines.append("")
            lines.append(
                f"/* Start state{where} by the byte before the start (256: start of input). */"
            )
            _array(lines, f"static const {state_t} {prefix}_initial{sfx}[257]", by_prev)
            expr = f"{prefix}_initial{sfx}[pos == 0 ? 256 : s[pos - 1]]"
        else:
            expr = str(by_prev[0])
        if bits:
            lines.append("")
            lines.append(
                f"/* Start state{where} by the class mask of a non-ASCII character before it. */"
            )
            _array(lines, f"static const {state_t} {prefix}_by_mask{sfx}[{len(by_mask)}]",
                   by_mask)
            expr = (
                f"pos > 0 && s[pos - 1] >= 0x80 ? {prefix}_by_mask{sfx}[{prefix}_prev_mask(s, pos)]"
                f" : {expr}"
            )
        exprs.append(expr)
    init_expr = f"g ? ({exprs[1]}) : ({exprs[0]})" if search_start else exprs[0]

    checks = dfa.get("checks") or {}
    if checks:
        sizes = dict(row_dedup=row_dedup, comb_compression=comb_compression,
                     alphabet_compression=alphabet_compression, size_threshold=size_threshold)
        lines += _lookahead_lines(checks, dfa["lookaheads"], prefix, sizes, *(class_la or ()))[0]
        lines += _resolve_lines(checks, state_t, prefix)

    fields: list[tuple[str, str]] = []
    if pattern is not None:
        fields += pattern_fields(
            pattern, flags, encoding, unicode_classes, syntax, pcre_options
        )
    fields.append(("scan", "leftmost-first"))
    if cmap is not None:
        fields.append(("unit", "codepoint"))
    else:
        fields.append(("alphabet-compression", "yes" if tables.alphabet else "no"))
    fields.append(("row-deduplication", "yes" if tables.row_dedup else "no"))
    fields += tables.comb_field()
    func = metadata_comment(fields)
    first_terminal = dfa["first_terminal"]
    # From a terminal state only the dead state follows: the match is final.
    stop = [f"        if (state >= {first_terminal}) return found;"] if first_terminal < n else []
    # Check states (1 .. len(checks)) read no byte: the look-aheads at the
    # current position decide where the search goes on.
    def resolve(indent: str, at: str) -> list[str]:
        if not checks:
            return []
        cond = "state == 1" if len(checks) == 1 else f"state - 1u < {len(checks)}u"
        return [f"{indent}if ({cond}) state = {prefix}_resolve(s, len, {at}, state);"]

    func += [
        f"static bool {prefix}_match_at(const unsigned char *s, size_t len, size_t pos,",
        f"{' ' * len(f'static bool {prefix}_match_at(')}"
        f"{'bool g, ' if search_start else ''}size_t *end) {{",
        f"    {state_t} state = {init_expr};",
        "    bool found = false;",
    ]
    if cmap is None:
        func += [
            "    size_t i = pos;",
            "    while (i < len) {",
            *resolve("        ", "i"),
            f"        state = {tables.next_state(prefix, 's[i]')};",
            "        i++;",
        ]
        here = "i"
    else:
        from .codegen_codepoint import ascii_class_expr, class_expr, decode_lines

        fail = "goto ill_formed;" if fail_back else "return found;"
        func += [
            "    const unsigned char *p = s + pos, *e = s + len;",
            "    size_t q;  /* the start of the character */",
            "    while (p < e) {",
            "        q = (size_t)(p - s);",
            *resolve("        ", "q"),
            "        uint32_t cp = *p++;",
            "        unsigned cls;",
            "        if (cp < 0x80) {",
            f"            cls = {ascii_class_expr(cmap, prefix, 'cp')};",
            "        } else {",
            *decode_lines("            ", "p", "e", fail),
            f"            cls = {class_expr(cmap, prefix, 'cp')};",
            "        }",
            f"        state = {tables.next_state(prefix, 'cls')};",
        ]
        here = "q + 1"
    func += [
        "        if (state == 0) return found;",
        f"        if ({prefix}_match_back[state]) {{",
        f"            *end = {here} - {prefix}_match_back[state];",
        "            found = true;",
        "        }",
        *stop,
        "    }",
        *resolve("    ", "len"),
        f"    if ({prefix}_eoi_back[state]) {{",
        f"        *end = len + 1 - {prefix}_eoi_back[state];",
        "        found = true;",
        "    }",
        "    return found;",
    ]
    if cmap is not None and fail_back:
        func += [
            "ill_formed:",
            f"    if ({prefix}_fail_back[state]) {{",
            f"        *end = q + 1 - {prefix}_fail_back[state];",
            "        found = true;",
            "    }",
            "    return found;",
        ]
    func += [
        "}",
        "",
        "/* Find the leftmost match in input[from, len) (anchors and look-arounds see",
        " * the whole input): the one a backtracking engine reports, e.g. the first",
        " * alternative that matches.  Returns false when there is none. */",
        f"{spec}bool {prefix}_find(const char *input, size_t len, size_t from,",
        f"{' ' * len(f'{spec}bool {prefix}_find(')}size_t *start, size_t *end) {{",
        "    const unsigned char *s = (const unsigned char *)input;",
    ]
    if search_start:
        func.append("    bool g = true; /* \\G holds at the first position tried */")
    func += [
        "    for (size_t pos = from; pos <= len; pos++) {",
    ]
    if encoding == "utf8":
        func += [
            "        /* Matches start on UTF-8 character boundaries (valid UTF-8 input). */",
            "        if (pos < len && (s[pos] & 0xC0) == 0x80) continue;",
        ]
    func += [
        f"        if ({prefix}_match_at(s, len, pos, {'g, ' if search_start else ''}end)) {{",
        "            *start = pos;",
        "            return true;",
        "        }",
        *(["        g = false;"] if search_start else []),
        "    }",
        "    return false;",
        "}",
    ]

    return GeneratedCode(
        includes=includes(emit_main),
        globals="\n".join(lines),
        match_function="\n".join(func),
        main_function=_main_function(prefix) if emit_main else None,
    )


def _main_function(prefix: str) -> str:
    """A ``main()`` that prints every match of ``argv[1]`` as ``start end``.

    Successive matches are found as Oniguruma's iterator (used by Hugging
    Face tokenizers) does: the search resumes at the end of the previous
    match, and an empty match right at that end is skipped by moving on
    one character.
    """
    return "\n".join([
        "int main(int argc, char *argv[]) {",
        "    if (argc != 2) {",
        '        fprintf(stderr, "Usage: %s <input>\\n", argv[0]);',
        "        return 2;",
        "    }",
        "    const char *input = argv[1];",
        "    size_t len = strlen(input);",
        "    size_t from = 0, start = 0, end = 0;",
        "    bool have_last = false;",
        "    size_t last_end = 0;",
        f"    while (from <= len && {prefix}_find(input, len, from, &start, &end)) {{",
        "        if (start == end && have_last && end == last_end) {",
        "            from = start + 1; /* the next start skips UTF-8 continuation bytes */",
        "            continue;",
        "        }",
        '        printf("%zu %zu\\n", start, end);',
        "        from = end;",
        "        have_last = true;",
        "        last_end = end;",
        "    }",
        "    return 0;",
        "}",
    ])

