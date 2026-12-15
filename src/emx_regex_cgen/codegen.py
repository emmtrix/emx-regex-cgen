"""Generate C source code from a compiled DFA or bit-parallel NFA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any, NamedTuple

from .c_util import (
    LINKAGES,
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
from .compiler import (
    ENCODINGS,
    MAX_DFA_STATES,
    SYNTAXES,
    DFAStateLimitExceeded,
    SizeLimitExceeded,
    check_choice,
    check_max_dfa_states,
    check_pcre_options,
    compile_nfa,
    compile_regex,
)
from .result import GeneratedCode

# Accepted values of the string options of :func:`generate` (also the CLI
# choices; ENCODINGS comes from the compiler).
ENGINES = ("auto", "dfa", "bitnfa")
MODES = ("auto", "yes", "no")
UNITS = ("auto", "byte", "codepoint")


def _should_apply(mode: str, table_size: int, threshold: int) -> bool:
    """Resolve an ``"auto"``/``"yes"``/``"no"`` mode flag."""
    if mode == "yes":
        return True
    if mode == "no":
        return False
    # auto - apply only when the uncompressed table exceeds the threshold
    return table_size > threshold


def _compute_alphabet_classes(
    n: int, trans: dict
) -> tuple[list[int], int, list[int]]:
    """Compute byte equivalence classes for alphabet compression."""
    sig_to_class: dict[tuple[int, ...], int] = {}
    class_map: list[int] = [0] * 256
    class_reps: list[int] = []

    for b in range(256):
        sig = tuple(trans.get((s, b), 0) for s in range(n))
        if sig not in sig_to_class:
            sig_to_class[sig] = len(class_reps)
            class_reps.append(b)
        class_map[b] = sig_to_class[sig]

    return class_map, len(class_reps), class_reps


def _class_legend(class_map: list[int], num_classes: int) -> list[str]:
    """A comment naming the bytes of each class (at most four ranges)."""
    ranges: list[list[tuple[int, int]]] = [[] for _ in range(num_classes)]
    for b, c in enumerate(class_map):
        if ranges[c] and ranges[c][-1][1] == b - 1:
            ranges[c][-1] = (ranges[c][-1][0], b)
        else:
            ranges[c].append((b, b))
    lines = ["/* byte classes:"]
    for c, rs in enumerate(ranges):
        text = ", ".join(
            byte_literal(lo) if lo == hi else f"{byte_literal(lo)}-{byte_literal(hi)}"
            for lo, hi in rs[:4]
        )
        lines.append(f" * {c:>3}: {text}{', ...' if len(rs) > 4 else ''}")
    return lines + [" */"]


class _Tables(NamedTuple):
    """The transition table of a DFA as C definitions."""

    lines: list[str]
    state_t: str
    alphabet: bool
    row_dedup: bool
    row_map: bool
    nbytes: int  # size of the tables (alphabet or class map, transitions and row map or comb)
    # Comb compression: None, or the default state of every row if they
    # all have the same (else -1: the comb_default table).
    comb_default: int | None = None

    @property
    def comb(self) -> bool:
        return self.comb_default is not None

    def comb_field(self) -> list[tuple[str, str]]:
        """The metadata field of comb compression (only when applied)."""
        return [("comb-compression", "yes")] if self.comb else []

    def next_state(self, prefix: str, byte: str) -> str:
        """C expression for the successor of ``state`` on *byte*."""
        col = f"{prefix}_alphabet[{byte}]" if self.alphabet else byte
        if self.comb_default is not None:  # self.comb
            idx = f"{prefix}_comb_base[state] + {col}"
            default = (
                f"{prefix}_comb_default[state]" if self.comb_default < 0 else str(self.comb_default)
            )
            return f"{prefix}_comb_check[{idx}] == state ? {prefix}_comb_next[{idx}] : {default}"
        row = f"{prefix}_row_map[state]" if self.row_map else "state"
        return f"{prefix}_transitions[{row}][{col}]"


def _comb(rows: list[tuple[int, ...]]) -> tuple[list[int], list[int], list[int], list[int]]:
    """Comb compression (row displacement) of the transition rows.

    Each row keeps only the entries that differ from its default (its most
    frequent successor); the rows are overlaid in one array ``next`` so
    that row *s* starts at ``base[s]`` and none of its entries hits another
    row's entry; ``check`` records the row that owns a slot (``len(rows)``:
    free).  Returns ``base``, ``default``, ``next`` and ``check``; every
    ``base[s] + column`` is inside the arrays.
    """
    default = [Counter(row).most_common(1)[0][0] for row in rows]
    entries = [[c for c, v in enumerate(row) if v != d] for row, d in zip(rows, default)]
    return _pack(rows, default, entries)


def _pack(
    rows: list[tuple[int, ...]], default: list[int], entries: list[list[int]]
) -> tuple[list[int], list[int], list[int], list[int]]:
    """The packing of :func:`_comb` (*entries*: the columns of each row
    that differ from its default)."""
    m, ncols = len(rows), len(rows[0])
    base = [0] * m
    used = 0  # bit i: slot i belongs to a row
    # First fit, the fullest rows first.  Bit arithmetic on Python ints
    # finds the offset for a whole row at once: bit b of ``clash`` is set
    # when offset first + b puts an entry on a used slot.
    for s in sorted(range(m), key=lambda s: (-len(entries[s]), s)):
        cols = entries[s]
        if not cols:
            continue
        free = ~used
        first_free = (free & -free).bit_length() - 1
        # A smaller offset puts the first (smallest) column on a used slot.
        first = max(0, first_free - cols[0])
        window = used >> first
        clash = 0
        for c in cols:
            clash |= window >> c
        fits = ~clash
        b = first + (fits & -fits).bit_length() - 1
        for c in cols:
            used |= 1 << (b + c)
        base[s] = b
    size = max(b + ncols for b in base)
    nxt = [0] * size
    check = [m] * size
    for s, cols in enumerate(entries):
        for c in cols:
            nxt[base[s] + c] = rows[s][c]
            check[base[s] + c] = s
    return base, default, nxt, check


def _array_lines(c_type: str, name: str, values: list[int]) -> list[str]:
    """A ``static const`` array, 16 values per line."""
    lines = [f"static const {c_type} {name}[{len(values)}] = {{"]
    for i in range(0, len(values), 16):
        row = ", ".join(str(v) for v in values[i:i + 16])
        lines.append(f"    {row}{',' if i + 16 < len(values) else ''}")
    return lines + ["};"]


def _transition_tables(
    n: int,
    trans: dict,
    *,
    prefix: str,
    row_dedup: str,
    comb_compression: str,
    alphabet_compression: str,
    size_threshold: int,
    num_symbols: int | None = None,
    map_bytes: int = 0,
) -> _Tables:
    """Emit the transition table (state 0 for missing entries), optionally
    with alphabet compression and row deduplication, or comb compression.

    The columns are bytes, or with *num_symbols* that many
    symbols (code-point classes, no alphabet compression), whose map takes
    *map_bytes*."""
    check_choice("row_dedup", row_dedup, MODES)
    check_choice("comb_compression", comb_compression, MODES)
    check_choice("alphabet_compression", alphabet_compression, MODES)
    if row_dedup == "yes" and comb_compression == "yes":
        raise ValueError("row_dedup and comb_compression cannot both be 'yes'")
    # States are 0 .. n-1.
    state_t, state_bits = uint_type(n - 1)

    by_class = num_symbols is not None
    if num_symbols is not None:
        alphabet_compression = "no"
        table_size = n * (1 << (num_symbols - 1).bit_length())
    else:
        table_size = n * 256

    # Alphabet compression: the rows get one column per byte class, padded
    # to a power of two so that a row starts at state << k (a multiply
    # would lengthen the dependent load chain by ~16 %).  "auto" applies
    # it when the map and the narrower table are smaller than 256 columns.
    do_alphabet = False
    if alphabet_compression != "no":
        class_map, num_classes, class_reps = _compute_alphabet_classes(n, trans)
        num_cols = 1 << (num_classes - 1).bit_length()
        if alphabet_compression == "yes":
            do_alphabet = num_cols < 256
        else:
            do_alphabet = 256 + n * num_cols * state_bits // 8 < n * 256 * state_bits // 8
    if num_symbols is not None:
        num_classes = num_symbols
        num_cols = 1 << (num_classes - 1).bit_length()
        class_reps = list(range(num_classes))
    elif not do_alphabet:
        num_cols = num_classes = 256
        class_reps = list(range(256))

    all_rows: list[tuple[int, ...]] = []
    for s in range(n):
        row = tuple(trans.get((s, class_reps[c]), 0) for c in range(num_classes))
        all_rows.append(row + (0,) * (num_cols - num_classes))

    # Row deduplication adds a dependent load per byte (~70 % slower), so
    # "auto" applies it only above the size threshold and when it saves at
    # least a quarter of the table bytes.
    do_dedup = _should_apply(row_dedup, table_size, size_threshold)
    if do_dedup:
        unique_rows: list[tuple[int, ...]] = []
        row_index: dict[tuple[int, ...], int] = {}
        state_to_row: list[int] = []
        for s in range(n):
            row = all_rows[s]
            if row not in row_index:
                row_index[row] = len(unique_rows)
                unique_rows.append(row)
            state_to_row.append(row_index[row])
        num_unique = len(unique_rows)
        has_row_map = num_unique < n
        if row_dedup == "auto":
            row_bits = uint_type(num_unique - 1)[1] if has_row_map else 0
            saved = (n - num_unique) * num_cols * state_bits - n * row_bits
            total = (256 * 8 if do_alphabet else 0) + map_bytes * 8 + n * num_cols * state_bits
            do_dedup = 4 * saved >= total
    if not do_dedup:
        unique_rows = all_rows
        state_to_row = list(range(n))
        num_unique = n
        has_row_map = False

    row_to_states: list[list[int]] = [[] for _ in range(num_unique)]
    for s, r in enumerate(state_to_row):
        row_to_states[r].append(s)

    map_size = (256 if do_alphabet else 0) + map_bytes
    nbytes = map_size + num_unique * num_cols * state_bits // 8
    if has_row_map:
        row_t, row_bits = uint_type(num_unique - 1)
        nbytes += n * row_bits // 8

    # Comb compression: a dependent load and a compare more per byte (as
    # row deduplication), so "auto" applies it under the same rule, in
    # place of row deduplication when it saves more.
    comb = None
    if row_dedup != "yes" and _should_apply(comb_compression, table_size, size_threshold):
        rows = [row[:num_classes] for row in all_rows]
        default = [Counter(row).most_common(1)[0][0] for row in rows]
        entries = [[c for c, v in enumerate(row) if v != d] for row, d in zip(rows, default)]
        check_t, check_bits = uint_type(n)
        one_default = len(set(default)) == 1

        def comb_size(base_bits: int, length: int) -> int:
            per_state = base_bits + (0 if one_default else state_bits)
            return map_size + (n * per_state + length * (state_bits + check_bits)) // 8

        # Every entry takes a slot of its own: when even that saves too
        # little, "auto" skips the packing (seconds on large dense tables).
        least = comb_size(8, sum(map(len, entries)))
        if comb_compression == "yes" or 4 * (nbytes - least) >= nbytes:
            base, default, nxt, check = _pack(rows, default, entries)
            base_t, base_bits = uint_type(max(base))
            comb_bytes = comb_size(base_bits, len(nxt))
            if comb_compression == "yes" or 4 * (nbytes - comb_bytes) >= nbytes:
                comb = (base, default, nxt, check, base_t, check_t, one_default)
                nbytes = comb_bytes
                do_dedup = has_row_map = False

    global_lines: list[str] = []

    if do_alphabet:
        # num_classes < 256 here (otherwise compression was switched off).
        global_lines += _class_legend(class_map, num_classes)
        global_lines.append(f"static const uint8_t {prefix}_alphabet[256] = {{")
        for row_start in range(0, 256, 16):
            row_end = min(row_start + 16, 256)
            vals = ", ".join(str(class_map[b]) for b in range(row_start, row_end))
            if row_end < 256:
                global_lines.append(f"    {vals},")
            else:
                global_lines.append(f"    {vals}")
        global_lines.append("};")
        global_lines.append("")

    if comb is not None:
        base, default, nxt, check, base_t, check_t, one_default = comb
        global_lines += [
            "/* Comb compression: the successor of state s on column c is",
            " * comb_next[comb_base[s] + c] if comb_check[comb_base[s] + c] == s,",
            " * else the default of s. */",
        ]
        global_lines += _array_lines(base_t, f"{prefix}_comb_base", base) + [""]
        if not one_default:
            global_lines += _array_lines(state_t, f"{prefix}_comb_default", default) + [""]
        global_lines += _array_lines(state_t, f"{prefix}_comb_next", nxt) + [""]
        global_lines += _array_lines(check_t, f"{prefix}_comb_check", check)
        return _Tables(
            global_lines, state_t, do_alphabet, False, False, nbytes,
            default[0] if one_default else -1,
        )

    global_lines.append(
        f"static const {state_t} {prefix}_transitions[{num_unique}][{num_cols}] = {{"
    )
    for row_idx, row in enumerate(unique_rows):
        states = row_to_states[row_idx]
        comment = (
            f"/* state {states[0]} */"
            if len(states) == 1
            else f"/* states {', '.join(str(s) for s in states)} */"
        )
        non_zero = [(i, v) for i, v in enumerate(row) if v != 0]
        if not non_zero:
            row_str = "{ 0 }"
        else:
            entries = []
            for i, v in non_zero:
                idx = f"[{i}]" if do_alphabet or by_class else byte_designator(i)
                entries.append(f"{idx} = {v}")
            row_str = "{ " + ", ".join(entries) + " }"
        global_lines.append(f"    {comment} {row_str},")
    global_lines.append("};")

    if has_row_map:
        global_lines.append("")
        global_lines.append(f"static const {row_t} {prefix}_row_map[{n}] = {{")
        global_lines.append(f"    {', '.join(str(i) for i in state_to_row)}")
        global_lines.append("};")

    return _Tables(global_lines, state_t, do_alphabet, do_dedup, has_row_map, nbytes)


def generate_c_code(
    dfa: dict,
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
    early_exit: bool = False,
    unicode_classes: bool = False,
    syntax: str = "re2",
    pcre_options: tuple[str, ...] = (),
    linkage: str = "extern",
) -> GeneratedCode:
    """Emit C code for a table-driven DFA matcher."""
    check_prefix(prefix)
    spec = storage(linkage)
    initial = dfa["initial"]
    first_accept = dfa["first_accept"]
    tables = _transition_tables(
        dfa["num_states"],
        dfa["transitions"],
        prefix=prefix,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        alphabet_compression=alphabet_compression,
        size_threshold=size_threshold,
    )
    globals_str = "\n".join(tables.lines)
    state_t = tables.state_t
    do_alphabet = tables.alphabet
    do_dedup = tables.row_dedup

    fields: list[tuple[str, str]] = []
    if pattern is not None:
        fields += pattern_fields(
            pattern, flags, encoding, unicode_classes, syntax, pcre_options
        )
    fields += [
        ("alphabet-compression", "yes" if do_alphabet else "no"),
        ("row-deduplication", "yes" if do_dedup else "no"),
        *tables.comb_field(),
        ("early-exit", "yes" if early_exit else "no"),
    ]
    match_lines = metadata_comment(fields)

    func_name = f"{prefix}_match"

    match_lines.append(f"{spec}bool {func_name}(const char *input, size_t len) {{")
    match_lines.append(f"    {state_t} state = {initial};")
    match_lines.append("    for (size_t i = 0; i < len; i++) {")
    next_state = tables.next_state(prefix, "(unsigned char)input[i]")
    match_lines.append(f"        state = {next_state};")
    if early_exit:
        match_lines.append("        if (state == 0) break;")
    match_lines.append("    }")
    match_lines.append(f"    return state >= {first_accept};")
    match_lines.append("}")
    match_str = "\n".join(match_lines)

    return GeneratedCode(
        includes=includes(emit_main),
        globals=globals_str,
        match_function=match_str,
        main_function=main_function(func_name) if emit_main else None,
    )


def generate(
    pattern: str,
    flags: str = "",
    *,
    emit_main: bool = False,
    prefix: str = "regex",
    encoding: str = "utf8",
    engine: str = "auto",
    row_dedup: str = "auto",
    comb_compression: str = "auto",
    alphabet_compression: str = "auto",
    size_threshold: int = 8192,
    early_exit: bool = False,
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    scan: bool = False,
    syntax: str = "re2",
    pcre_options: Iterable[str] = (),
    unit: str = "auto",
    linkage: str = "extern",
) -> GeneratedCode:
    """High-level API: compile *pattern* and return generated C code.

    When *engine* is ``"auto"`` (the default) the DFA backend is tried first.
    If DFA compilation fails because it needs more than *max_dfa_states*
    states, the bit-parallel NFA backend is used as a fallback.

    *unicode_classes* gives ``\\d`` and ``\\s`` their Unicode meaning
    (general category Nd and the White_Space property), as Hugging Face
    tokenizers do; ``\\w``, ``\\b`` and POSIX classes are then rejected.

    *syntax* ``"oniguruma"`` reads *pattern* the way Hugging Face
    tokenizers' Oniguruma (Ruby syntax) does: ``^``/``$`` are line anchors,
    ``(?m)`` is dot-all, ``x{n}?`` is an optional ``x{n}``, ``\\h`` is a
    hex digit, ...; it implies *unicode_classes* and rejects flag ``m`` and
    ``encoding="bytes"``.  *syntax* ``"pcre"`` reads it as PCRE2 does in
    UTF mode: flag ``x`` is extended mode, ``$`` also matches before a
    final ``"\\n"``, ``\\s`` includes VT, ``\\h`` / ``\\v`` are horizontal /
    vertical white space, ``{,n}`` is ``{0,n}``, ...; it rejects
    ``encoding="bytes"``.

    *pcre_options* (``syntax="pcre"`` only) turns on PCRE2 compile options
    by their lower-case PCRE2 names: ``"alt_bsux"`` (PCRE2_ALT_BSUX:
    ``\\uhhhh`` and ``\\xhh`` take exactly four / two hex digits, otherwise
    ``\\u``, ``\\U`` and ``\\x`` are the letters) and
    ``"allow_empty_class"`` (PCRE2_ALLOW_EMPTY_CLASS: ``[]`` never matches,
    ``[^]`` matches any character).

    *scan* generates a search function instead of a full match:
    ``bool <prefix>_find(input, len, from, *start, *end)`` reports the
    leftmost match at or after *from*, and of the matches starting there
    the one a backtracking engine (Oniguruma, PCRE, Python ``re``) finds
    first; Oniguruma's ``\\G`` holds at *from* only.  It needs the DFA
    engine (``"auto"`` does not fall back to bitnfa) and always stops once
    the match is decided, so *early_exit* is rejected; ``emit_main``
    prints every match of ``argv[1]``.

    *unit* ``"codepoint"`` makes the DFA read whole code points: the C code
    decodes UTF-8 (ill-formed input does not match; a search reports the
    same matches as the byte unit) and looks up the class of each code
    point, so the transition table needs one column per class instead of
    one row per UTF-8 byte position; bitnfa then reads code-point classes
    (one position per class).  It needs ``encoding="utf8"`` and a pattern
    that matches only well-formed UTF-8 (not ``\\C``).  ``"auto"``
    (default) takes it when its tables are smaller than the byte DFA's or
    bitnfa's (with *scan* only when the byte table has more than
    *size_threshold* cells: a search decodes a character at every start),
    unless *alphabet_compression* is
    ``"yes"`` (a byte-unit option); ``"byte"`` never does.  So with *scan*,
    *size_threshold* steers both ``row_dedup="auto"`` and ``unit="auto"``.
    Where the byte construction exceeds a size limit
    (:class:`~emx_regex_cgen.SizeLimitExceeded`: the NFA's, *max_dfa_states*
    or a look-ahead's), ``"auto"`` and ``"codepoint"`` build the automaton
    over code-point classes instead (README: *Code-point classes*); only
    if that fails too does ``engine="auto"`` fall back to bitnfa.

    *linkage* ``"static"`` defines the entry function (``<prefix>_match``
    or ``<prefix>_find``) ``static``, for code embedded in a larger
    translation unit; ``"extern"`` (default) leaves it external.  Tables
    and helper functions are always ``static``, ``main()`` always external.

    Raises :class:`ValueError` for an invalid option (:class:`TypeError` for
    a *max_dfa_states* that is not an int) and
    :class:`~emx_regex_cgen.PatternError` for an invalid pattern.
    """
    check_choice("engine", engine, ENGINES)
    check_choice("encoding", encoding, ENCODINGS)
    check_prefix(prefix)
    check_max_dfa_states(max_dfa_states)
    check_choice("syntax", syntax, SYNTAXES)
    pcre_options = check_pcre_options(pcre_options, syntax)
    check_choice("unit", unit, UNITS)
    check_choice("linkage", linkage, LINKAGES)
    check_choice("row_dedup", row_dedup, MODES)
    check_choice("comb_compression", comb_compression, MODES)
    check_choice("alphabet_compression", alphabet_compression, MODES)
    if row_dedup == "yes" and comb_compression == "yes":
        raise ValueError("row_dedup and comb_compression cannot both be 'yes'")
    if unit == "codepoint":
        if encoding == "bytes":
            raise ValueError("unit 'codepoint' requires encoding='utf8'")
    if unicode_classes and encoding == "bytes":
        raise ValueError("unicode_classes requires encoding='utf8'")
    if syntax != "re2" and encoding == "bytes":
        raise ValueError(f"syntax {syntax!r} requires encoding='utf8'")
    if syntax == "oniguruma":
        unicode_classes = True
    # Where the byte construction exceeds a size limit, build the automaton
    # over code-point classes instead.
    by_classes = encoding == "utf8" and (
        unit == "codepoint" or (unit == "auto" and alphabet_compression != "yes")
    )
    if scan:
        if engine == "bitnfa":
            raise ValueError("scan requires engine 'dfa' or 'auto'")
        if early_exit:
            raise ValueError("early_exit does not apply to scan (it always stops early)")
        from .scan import compile_scan

        scan_options: dict[str, Any] = dict(
            prefix=prefix,
            emit_main=emit_main,
            row_dedup=row_dedup,
            comb_compression=comb_compression,
            alphabet_compression=alphabet_compression,
            size_threshold=size_threshold,
            pattern=pattern,
            flags=flags,
            encoding=encoding,
            unicode_classes=unicode_classes,
            syntax=syntax,
            pcre_options=pcre_options,
            linkage=linkage,
        )
        scan_args: dict[str, Any] = dict(
            unicode_classes=unicode_classes,
            max_dfa_states=max_dfa_states,
            syntax=syntax,
            pcre_options=pcre_options,
        )
        try:
            sdfa = compile_scan(pattern, flags, encoding, **scan_args)
        except SizeLimitExceeded as exc:
            if not by_classes:
                raise
            from .codegen_scan import generate_scan_c_code
            from .codepoint import atoms_codepoint_scan_dfa, class_map

            try:
                sdfa = compile_scan(pattern, flags, encoding, codepoint=True, **scan_args)
            except ValueError as err:
                raise exc from err  # the byte construction's limit
            cdfa = atoms_codepoint_scan_dfa(sdfa)
            return generate_scan_c_code(cdfa, class_map(cdfa), **scan_options)
        return _scan_code(sdfa, unit, scan_options)

    def bitnfa() -> GeneratedCode:
        from .codegen_bitnfa import generate_bitnfa_c_code, table_bytes
        from .codepoint import atoms_bitnfa

        nfa_args: dict[str, Any] = dict(
            encoding=encoding,
            unicode_classes=unicode_classes,
            max_dfa_states=max_dfa_states,
            syntax=syntax,
            pcre_options=pcre_options,
        )
        nfa = limit = None
        if unit != "codepoint":
            try:
                nfa = compile_nfa(pattern, flags, **nfa_args)
            except SizeLimitExceeded as exc:
                if not by_classes:
                    raise
                limit = exc
        if by_classes:
            # Over code-point classes: fewer positions (a class of any size
            # is one), the C code decodes UTF-8.  "auto" takes it when its
            # tables are smaller.
            try:
                cnfa = atoms_bitnfa(compile_nfa(pattern, flags, codepoint=True, **nfa_args))
            except ValueError as err:
                if nfa is None:
                    if unit == "codepoint":
                        raise
                    assert limit is not None  # the byte construction ran and failed
                    raise limit from err  # the byte construction's limit
            else:
                if nfa is None or table_bytes(cnfa) < table_bytes(nfa):
                    nfa = cnfa
        assert nfa is not None  # "codepoint" builds over classes (by_classes)
        return generate_bitnfa_c_code(
            nfa,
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

    if engine == "bitnfa":
        return bitnfa()
    options: dict[str, Any] = dict(
        prefix=prefix,
        emit_main=emit_main,
        row_dedup=row_dedup,
        comb_compression=comb_compression,
        size_threshold=size_threshold,
        pattern=pattern,
        flags=flags,
        encoding=encoding,
        early_exit=early_exit,
        unicode_classes=unicode_classes,
        syntax=syntax,
        pcre_options=pcre_options,
        linkage=linkage,
    )
    regex_args: dict[str, Any] = dict(
        encoding=encoding,
        unicode_classes=unicode_classes,
        max_dfa_states=max_dfa_states,
        syntax=syntax,
        pcre_options=pcre_options,
    )
    try:
        dfa = compile_regex(pattern, flags, **regex_args)
    except SizeLimitExceeded as exc:
        class_err = None
        if by_classes:
            from .codegen_codepoint import generate_codepoint_c_code
            from .codepoint import atoms_codepoint_dfa, class_map

            try:
                cdfa = atoms_codepoint_dfa(
                    compile_regex(pattern, flags, codepoint=True, **regex_args)
                )
            except ValueError as err:
                cdfa, class_err = None, err  # report the byte construction's limit
            if cdfa is not None:
                return generate_codepoint_c_code(cdfa, class_map(cdfa), **options)
        if not isinstance(exc, DFAStateLimitExceeded) or engine != "auto":
            raise exc from class_err
        return bitnfa()
    # An explicit alphabet_compression="yes" asks for the byte unit.
    if unit == "codepoint" or (
        unit == "auto" and encoding == "utf8" and alphabet_compression != "yes"
    ):
        code = _codepoint_code(dfa, unit, alphabet_compression, options)
        if code is not None:
            return code
    return generate_c_code(dfa, alphabet_compression=alphabet_compression, **options)


_NEEDS_WELL_FORMED = "unit 'codepoint' needs a pattern that matches only well-formed UTF-8"


def _codepoint_code(
    dfa: dict, unit: str, alphabet_compression: str, options: dict
) -> GeneratedCode | None:
    """The code-point matcher of *dfa*; ``None`` when *unit* is ``"auto"``
    and its tables are not smaller than the byte matcher's."""
    from .codegen_codepoint import codepoint_tables, generate_codepoint_c_code
    from .codepoint import class_map, codepoint_dfa

    cdfa = codepoint_dfa(dfa)
    if cdfa is None:
        if unit == "codepoint":
            raise ValueError(_NEEDS_WELL_FORMED)
        return None
    cmap = class_map(cdfa)
    if unit == "auto":
        tables = dict(
            prefix=options["prefix"],
            row_dedup=options["row_dedup"],
            comb_compression=options["comb_compression"],
            size_threshold=options["size_threshold"],
        )
        byte_bytes = _transition_tables(
            dfa["num_states"],
            dfa["transitions"],
            alphabet_compression=alphabet_compression,
            **tables,
        ).nbytes
        if codepoint_tables(cdfa, cmap, **tables).nbytes >= byte_bytes:
            return None
    return generate_codepoint_c_code(cdfa, cmap, **options)


def _scan_code(sdfa: dict, unit: str, options: dict) -> GeneratedCode:
    """The search function of scan DFA *sdfa*: over code points if *unit*
    asks for it, or if it is ``"auto"``, the byte table has more than
    *size_threshold* cells and the code-point tables are smaller.  (A
    search decodes a character at every start; on small tables that costs
    up to ~60 % speed.)"""
    from .codegen_scan import generate_scan_c_code, scan_tables

    if unit == "codepoint" or (
        unit == "auto"
        and options["encoding"] == "utf8"
        and options["alphabet_compression"] != "yes"
        and sdfa["num_states"] * 256 > options["size_threshold"]
    ):
        from .codepoint import class_map, codepoint_scan_dfa

        cdfa = codepoint_scan_dfa(sdfa)
        if cdfa is None:
            if unit == "codepoint":
                raise ValueError(_NEEDS_WELL_FORMED)
        else:
            cmap = class_map(cdfa)
            sizes = dict(
                prefix=options["prefix"],
                row_dedup=options["row_dedup"],
                comb_compression=options["comb_compression"],
                alphabet_compression=options["alphabet_compression"],
                size_threshold=options["size_threshold"],
            )
            if (
                unit == "codepoint"
                or scan_tables(cdfa, cmap, **sizes)[1] < scan_tables(sdfa, None, **sizes)[1]
            ):
                return generate_scan_c_code(cdfa, cmap, **options)
    return generate_scan_c_code(sdfa, **options)
