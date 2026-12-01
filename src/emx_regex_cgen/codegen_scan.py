"""Generate a C search function (``<prefix>_find``) from a scan DFA."""

from __future__ import annotations

from .c_util import (
    check_prefix,
    includes,
    metadata_comment,
    pattern_fields,
    uint_type,
)
from .codegen import _transition_tables
from .compiler import _CTX_EDGE, _byte_ctx
from .result import GeneratedCode


def _array(lines: list[str], decl: str, values: list[int]) -> None:
    """Append a ``static const`` array, 16 values per line."""
    lines.append(f"{decl} = {{")
    for i in range(0, len(values), 16):
        chunk = ", ".join(str(v) for v in values[i : i + 16])
        lines.append(f"    {chunk}{',' if i + 16 < len(values) else ''}")
    lines.append("};")


def generate_scan_c_code(
    dfa: dict,
    *,
    prefix: str = "regex",
    emit_main: bool = False,
    row_dedup: str = "auto",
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
    """
    check_prefix(prefix)
    n = dfa["num_states"]
    tables = _transition_tables(
        n,
        dfa["transitions"],
        prefix=prefix,
        row_dedup=row_dedup,
        alphabet_compression=alphabet_compression,
        size_threshold=size_threshold,
    )
    state_t = tables.state_t
    lines = list(tables.lines)

    lines.append("")
    lines.append(
        "/* A match ends match_back[s] bytes before the position after the byte that"
    )
    lines.append(" * led to state s (0: none); at the end of the input, eoi_back[s] - 1 bytes")
    lines.append(" * before the end (0: none).  The last match reported is the best one. */")
    back_t, _ = uint_type(max(dfa["match_back"] + dfa["eoi_back"]))
    _array(lines, f"static const {back_t} {prefix}_match_back[{n}]", dfa["match_back"])
    lines.append("")
    _array(lines, f"static const {back_t} {prefix}_eoi_back[{n}]", dfa["eoi_back"])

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
    fields += [
        ("scan", "leftmost-first"),
        ("alphabet-compression", "yes" if tables.alphabet else "no"),
        ("row-deduplication", "yes" if tables.row_dedup else "no"),
    ]
    func = metadata_comment(fields)
    next_state = tables.next_state(prefix, "s[i]")
    first_terminal = dfa["first_terminal"]
    # From a terminal state only the dead state follows: the match is final.
    stop = [f"        if (state >= {first_terminal}) return found;"] if first_terminal < n else []
    func += [
        f"static bool {prefix}_match_at(const unsigned char *s, size_t len, size_t pos,",
        f"{' ' * len(f'static bool {prefix}_match_at(')}size_t *end) {{",
        f"    {state_t} state = {init_expr};",
        "    bool found = false;",
        "    size_t i = pos;",
        "    while (i < len) {",
        f"        state = {next_state};",
        "        i++;",
        "        if (state == 0) return found;",
        f"        if ({prefix}_match_back[state]) {{",
        f"            *end = i - {prefix}_match_back[state];",
        "            found = true;",
        "        }",
        *stop,
        "    }",
        f"    if ({prefix}_eoi_back[state]) {{",
        f"        *end = len + 1 - {prefix}_eoi_back[state];",
        "        found = true;",
        "    }",
        "    return found;",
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
        "    size_t from = 0, start, end;",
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

