"""Generate a C search function (``<prefix>_find``) from a scan DFA."""

from __future__ import annotations

from .c_util import (
    check_prefix,
    includes,
    metadata_comment,
    pattern_fields,
    uint_type,
)
from .codegen import _Tables, _transition_tables
from .codepoint import ClassMap, CodepointScanDFA
from .compiler import _CTX_EDGE, _byte_ctx
from .result import GeneratedCode


def _array(lines: list[str], decl: str, values: list[int]) -> None:
    """Append a ``static const`` array, 16 values per line."""
    lines.append(f"{decl} = {{")
    for i in range(0, len(values), 16):
        chunk = ", ".join(str(v) for v in values[i : i + 16])
        lines.append(f"    {chunk}{',' if i + 16 < len(values) else ''}")
    lines.append("};")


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
    if cmap is None:
        tables = _transition_tables(
            dfa["num_states"],
            dfa["transitions"],
            prefix=prefix,
            row_dedup=row_dedup,
            comb_compression=comb_compression,
            alphabet_compression=alphabet_compression,
            size_threshold=size_threshold,
        )
        match_back, eoi_back, initial = dfa["match_back"], dfa["eoi_back"], dfa["initial"]
    else:
        from .codegen_codepoint import codepoint_tables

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
    if len(set(initial)) > 1:
        nbytes += 257 * uint_type(len(match_back) - 1)[1] // 8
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
) -> GeneratedCode:
    """Emit ``bool <prefix>_find(input, len, from, *start, *end)``.

    It reports the leftmost match at or after *from* and, of the matches
    starting there, the one a backtracking engine finds first (see
    :mod:`.scan`).  In UTF-8 mode matches start on character boundaries.

    With *cmap*, *dfa* is a code-point scan DFA (``unit="codepoint"``):
    the search decodes UTF-8 and stops a match attempt at the first
    ill-formed character.
    """
    check_prefix(prefix)
    tables, _ = scan_tables(
        dfa,
        cmap,
        prefix=prefix,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        alphabet_compression=alphabet_compression,
        size_threshold=size_threshold,
    )
    if cmap is not None:
        from .codegen_codepoint import _class_legend, class_map_lines

        lines = _class_legend(dfa) + class_map_lines(cmap, dfa.num_classes, prefix)
        dfa = dfa._asdict()
    else:
        lines = []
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

    initial = dfa["initial"]
    # Start state by the byte before the start position (256: none).
    by_prev = [initial[_byte_ctx(b)] for b in range(256)] + [initial[_CTX_EDGE]]
    if len(set(by_prev)) > 1:
        lines.append("")
        lines.append("/* Start state by the byte before the start (256: start of input). */")
        _array(lines, f"static const {state_t} {prefix}_initial[257]", by_prev)
        init_expr = f"{prefix}_initial[pos == 0 ? 256 : s[pos - 1]]"
    else:
        init_expr = str(by_prev[0])

    fields: list[tuple[str, str]] = []
    if pattern is not None:
        fields += pattern_fields(pattern, flags, encoding, unicode_classes, syntax)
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
    func += [
        f"static bool {prefix}_match_at(const unsigned char *s, size_t len, size_t pos,",
        f"{' ' * len(f'static bool {prefix}_match_at(')}size_t *end) {{",
        f"    {state_t} state = {init_expr};",
        "    bool found = false;",
    ]
    if cmap is None:
        func += [
            "    size_t i = pos;",
            "    while (i < len) {",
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
        f"bool {prefix}_find(const char *input, size_t len, size_t from,",
        f"{' ' * len(f'bool {prefix}_find(')}size_t *start, size_t *end) {{",
        "    const unsigned char *s = (const unsigned char *)input;",
        "    for (size_t pos = from; pos <= len; pos++) {",
    ]
    if encoding == "utf8":
        func += [
            "        /* Matches start on UTF-8 character boundaries (valid UTF-8 input). */",
            "        if (pos < len && (s[pos] & 0xC0) == 0x80) continue;",
        ]
    func += [
        f"        if ({prefix}_match_at(s, len, pos, end)) {{",
        "            *start = pos;",
        "            return true;",
        "        }",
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

