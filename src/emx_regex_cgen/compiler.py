"""Compile regex patterns to minimised DFA.

Pipeline: regex string → custom parser AST → Thompson NFA →
subset-construction DFA → Hopcroft minimisation → renumbered DFA with
explicit dead state.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from functools import cache
from types import MappingProxyType
from typing import NamedTuple

from .parser import (
    _ONIG_LATIN1_WORD,
    ANY,
    AT,
    AT_BEGINNING,
    AT_BEGINNING_LINE,
    AT_BEGINNING_LINE_ONIG,
    AT_BEGINNING_STRING,
    AT_BOUNDARY,
    AT_END,
    AT_END_LINE,
    AT_END_STRING,
    AT_NON_BOUNDARY,
    AT_SEARCH_START,
    AT_UNI_BOUNDARY,
    AT_UNI_NON_BOUNDARY,
    BRANCH,
    BYTE,
    CATEGORY,
    CATEGORY_DIGIT,
    CATEGORY_NOT_DIGIT,
    CATEGORY_NOT_SPACE,
    CATEGORY_NOT_WORD,
    CATEGORY_SPACE,
    CATEGORY_WORD,
    DOTALL,
    FLAGS,
    FOLD_SEQUENCES,
    FULL_FOLD,
    GRAPHEME,
    IGNORECASE,
    IN,
    LITERAL,
    LOOKAHEAD,
    LOOKBEHIND,
    MAXREPEAT,
    MULTILINE,
    NEGATE,
    ONIGURUMA,
    PCRE,
    RANGE,
    REPEAT,
    REPEATED,
    SEARCH,
    SYMMETRIC,
    UNICODE_CLASSES,
    UNICODE_PROPERTY,
    VERBOSE,
)
from .parser import (
    parse as _parse_regex,
)
from .unicode_data import (
    DEFAULT_VERSION,
    UNICODE_VERSIONS,
    full_folds,
    pcre_grapheme_breaks,
    simple_folds,
)
from .unicode_data import WHITE_SPACE as _WHITE_SPACE
from .unicode_data import onig_word as _onig_word
from .unicode_data import resolve_property as _resolve_property

# Default limit to prevent runaway DFA construction (``max_dfa_states``).
MAX_DFA_STATES = 10_000

# Limit for bit-parallel NFA (generated table is positions × 256 entries)
_MAX_BITNFA_POSITIONS = 256

# Limit for Thompson NFA states to prevent runaway construction
_MAX_NFA_STATES = 50_000


# Accepted input encodings.
ENCODINGS = ("utf8", "bytes")

# Accepted pattern syntaxes.
SYNTAXES = ("re2", "oniguruma", "pcre")


def check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    """Raise :class:`ValueError` unless *value* is one of *choices*."""
    if value not in choices:
        allowed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


class SizeLimitExceeded(ValueError):
    """A construction would exceed a size limit: the NFA's states, the
    bit-parallel NFA's positions, or a DFA's (``max_dfa_states``), also a
    look-ahead's.

    Over UTF-8 bytes a large code-point class costs a state per byte of
    its characters; :func:`~emx_regex_cgen.generate` then builds the
    automaton over code-point classes instead (*unit* ``"auto"`` or
    ``"codepoint"``).
    """


class DFAStateLimitExceeded(SizeLimitExceeded):
    """The subset construction would need more than ``max_dfa_states`` states.

    :func:`~emx_regex_cgen.generate` with ``engine="auto"`` catches it and
    falls back to the bit-parallel NFA engine.
    """

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DIGIT = frozenset(range(48, 58))  # '0'-'9'
_WORD = (
    frozenset(range(48, 58))
    | frozenset(range(65, 91))
    | frozenset(range(97, 123))
    | frozenset({95})
)
_SPACE = frozenset({9, 10, 12, 13, 32})


def _is_surrogate(code: int) -> bool:
    """Return True when *code* is a UTF-16 surrogate code point."""
    return 0xD800 <= code <= 0xDFFF


@cache
def _casefold_table(version: str) -> MappingProxyType[int, frozenset[int]]:
    """Simple case fold → the code points that fold to it, itself included:
    the simple case-folding classes (re2's ``(?i)``) of Unicode *version*."""
    table: dict[int, set[int]] = {}
    for cp, fold in simple_folds(version).items():
        table.setdefault(fold, {fold}).add(cp)
    return MappingProxyType({k: frozenset(v) for k, v in table.items()})


@cache
def _fold_sequences(version: str) -> MappingProxyType[str, tuple[int, ...]]:
    """Full case fold → the code points that fold to it ("ss" → ß, ẞ)."""
    table: dict[str, list[int]] = {}
    for cp, cf in full_folds(version).items():
        table.setdefault(cf, []).append(cp)
    return MappingProxyType({k: tuple(v) for k, v in table.items()})


def _category_bytes(cat: int) -> frozenset[int]:
    if cat == CATEGORY_DIGIT:
        return _DIGIT
    if cat == CATEGORY_NOT_DIGIT:
        return frozenset(range(256)) - _DIGIT
    if cat == CATEGORY_WORD:
        return _WORD
    if cat == CATEGORY_NOT_WORD:
        return frozenset(range(256)) - _WORD
    if cat == CATEGORY_SPACE:
        return _SPACE
    if cat == CATEGORY_NOT_SPACE:
        return frozenset(range(256)) - _SPACE
    return frozenset()


def _unicode_property_bytes(
    name: str, negate: bool, byte_limit: int,
) -> frozenset[int]:
    """Return byte values matching Unicode property *name* within [0, *byte_limit*)."""
    # Bytes mode is re2 only.
    ranges = _resolve_property(name, UNICODE_VERSIONS["re2"])
    chars: set[int] = set()
    for lo, hi in ranges:
        if lo >= byte_limit:
            break
        for b in range(lo, min(hi + 1, byte_limit)):
            chars.add(b)
    result = frozenset(chars)
    if negate:
        return frozenset(range(byte_limit)) - result
    return result


# -- code-point interval helpers (UTF-8 mode character classes) -------------

_MAX_CP = 0x10FFFF

_NOT_CATEGORY = {
    CATEGORY_NOT_DIGIT: CATEGORY_DIGIT,
    CATEGORY_NOT_WORD: CATEGORY_WORD,
    CATEGORY_NOT_SPACE: CATEGORY_SPACE,
}


@cache
def _cased_cps(version: str) -> tuple[int, ...]:
    """Every code point that has at least one other simple case-fold
    equivalent, sorted."""
    table = _casefold_table(version)
    return tuple(sorted(cp for cls in table.values() if len(cls) > 1 for cp in cls))


def _case_variants(code: int, version: str) -> frozenset[int]:
    """The simple case-folding class of *code* in Unicode *version*."""
    fold = simple_folds(version).get(code, code)
    return _casefold_table(version).get(fold, frozenset({code}))


def _normalize(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping or adjacent intervals."""
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(ivs):
        if lo > hi:
            continue
        if out and lo <= out[-1][1] + 1:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def _set_to_intervals(cps) -> list[tuple[int, int]]:
    return _normalize([(c, c) for c in cps])


def _add_same_folds(ivs: list[tuple[int, int]], version: str) -> list[tuple[int, int]]:
    """Add to folded intervals the code points that share a multi-character
    full fold with a member: Oniguruma's (?i) "[ﬅ]" matches "ﬆ" ("st")."""
    seqs = _fold_sequences(version)
    extra = [
        (x, x)
        for cp, cf in full_folds(version).items()
        if _in_intervals(ivs, cp)
        for x in seqs[cf]
    ]
    return _fold_intervals(_normalize(ivs + extra), version) if extra else ivs


def _in_intervals(ivs: list[tuple[int, int]], code: int) -> bool:
    """True when *code* lies in the sorted, disjoint intervals *ivs*."""
    i = bisect_left(ivs, (code + 1,)) - 1
    return i >= 0 and ivs[i][1] >= code


def _clip(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    return [(max(a, lo), min(b, hi)) for a, b in ivs if b >= lo and a <= hi]


def _remove_surrogates(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return _clip(ivs, 0, 0xD7FF) + _clip(ivs, 0xE000, _MAX_CP)


# PCRE2's grapheme break table (pcre2_ucd.c, without GB9c): the Grapheme_
# Cluster_Break values that may follow one in a cluster.
_GB_MARKS = frozenset({"Extend", "SpacingMark", "ZWJ"})
_GB_JOINS: dict[str, frozenset[str]] = {
    "CR": frozenset({"LF"}),
    "LF": frozenset(),
    "Control": frozenset(),
    "Prepend": _GB_MARKS | {"Prepend", "L", "V", "T", "LV", "LVT", "RI", "Other"},
    "L": _GB_MARKS | {"L", "V", "LV", "LVT"},
    "V": _GB_MARKS | {"V", "T"},
    "LV": _GB_MARKS | {"V", "T"},
    "T": _GB_MARKS | {"T"},
    "LVT": _GB_MARKS | {"T"},
    "RI": frozenset({"RI"}),
    "ZWJ": _GB_MARKS | {"EP"},
}

# A state of PCRE's \X after a character: (lgb, after "EP ZWJ", an odd
# number of regional indicators before the last one).
_GraphemeState = tuple[str, bool, bool]


def _grapheme_join(state: _GraphemeState, rgb: str) -> _GraphemeState | None:
    """The state after a character of break value *rgb*; ``None`` when PCRE
    ends the cluster before it (pcre2_extuni)."""
    lgb, after_zwj, odd = state
    if rgb not in _GB_JOINS.get(lgb, _GB_MARKS):  # Extend, SpacingMark, Other, EP
        return None
    if lgb == "ZWJ" and rgb == "EP" and not after_zwj:
        return None
    if lgb == "RI" and odd:
        return None
    keep = lgb == "EP" and rgb == "Extend"
    return (lgb if keep else rgb, lgb == "EP" and rgb == "ZWJ", lgb == "RI")


@cache
def _grapheme_automaton(version: str, pairwise: bool = False) -> tuple[
    list[tuple[str, bool, int]],
    list[dict[int, list[tuple[int, int]]]],
    list[list[tuple[int, int]]],
]:
    """PCRE's ``\\X`` as a minimal DFA over Grapheme_Cluster_Break values.

    Returns the first characters as (break value, after an odd number of
    regional indicators, state); per state its successors with their code
    points; and per state the code points the last character joins in
    PCRE's table (with *pairwise*; else empty), which a backtracking ``\\X*``
    looks at.  Every state may end the cluster.
    """
    breaks = {k: _remove_surrogates(list(v)) for k, v in pcre_grapheme_breaks(version).items()}
    firsts = [(k, False) for k in breaks] + [("RI", True)]
    states: list[_GraphemeState] = []
    todo = [(k, False, odd) for k, odd in firsts]
    while todo:
        state = todo.pop()
        if state not in states:
            states.append(state)
            todo += filter(None, (_grapheme_join(state, k) for k in breaks))
    def joins(q: _GraphemeState) -> frozenset[str]:
        return _GB_JOINS.get(q[0], _GB_MARKS) if pairwise else frozenset()

    # Moore's partition refinement: merge the states that join the same.
    first: dict[frozenset[str], int] = {}
    block = {q: first.setdefault(joins(q), len(first)) for q in states}
    while True:
        sigs: dict[tuple, int] = {}
        new = {
            q: sigs.setdefault(
                (block[q], *(block.get(_grapheme_join(q, k), -1) for k in breaks)), len(sigs)
            )
            for q in states
        }
        if len(sigs) == len(set(block.values())):
            break
        block = new
    succ: list[dict[int, list[tuple[int, int]]]] = [{} for _ in sigs]
    for q in states:
        for k, ivs in breaks.items():
            t = _grapheme_join(q, k)
            if t is not None:
                succ[block[q]].setdefault(block[t], []).extend(ivs)
    succ = [{t: _normalize(ivs) for t, ivs in out.items()} for out in succ]
    pair: list[list[tuple[int, int]]] = [[] for _ in succ]
    for q in states:
        pair[block[q]] = _normalize([iv for k in joins(q) for iv in breaks[k]])
    return [(k, odd, block[(k, False, odd)]) for k, odd in firsts], succ, pair


def _intersect(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The intersection of two sorted, disjoint interval lists."""
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _complement(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Complement normalized *ivs* within all scalar values (no surrogates)."""
    out: list[tuple[int, int]] = []
    nxt = 0
    for lo, hi in ivs:
        if lo > nxt:
            out.append((nxt, lo - 1))
        nxt = max(nxt, hi + 1)
    if nxt <= _MAX_CP:
        out.append((nxt, _MAX_CP))
    return _remove_surrogates(out)


def _fold_intervals(ivs: list[tuple[int, int]], version: str) -> list[tuple[int, int]]:
    """Close normalized *ivs* under simple case folding (Unicode *version*)."""
    extra: list[tuple[int, int]] = []
    cased = _cased_cps(version)
    for lo, hi in ivs:
        i = bisect_left(cased, lo)
        while i < len(cased) and cased[i] <= hi:
            for alt in _case_variants(cased[i], version):
                extra.append((alt, alt))
            i += 1
    return _normalize(ivs + extra) if extra else ivs


_UTF8_MAX = (0x7F, 0x7FF, 0xFFFF)


def _utf8_sequences(lo: int, hi: int) -> list[list[tuple[int, int]]]:
    """Split code-point interval [lo, hi] into UTF-8 byte-range sequences.

    Each returned sequence is a list of ``(byte_lo, byte_hi)`` ranges such
    that the concatenation matches exactly the UTF-8 encodings of the code
    points in the sub-interval (the classic utf8-ranges construction).
    """
    out: list[list[tuple[int, int]]] = []
    todo = [(lo, hi)]
    while todo:
        s, e = todo.pop()
        if s > e:
            continue
        split = False
        for m in _UTF8_MAX:
            if s <= m < e:
                todo.append((m + 1, e))
                todo.append((s, m))
                split = True
                break
        if split:
            continue
        n = len(chr(s).encode("utf-8"))
        for i in range(1, n):
            mask = (1 << (6 * i)) - 1
            if s & ~mask != e & ~mask:
                if s & mask:
                    todo.append(((s | mask) + 1, e))
                    todo.append((s, s | mask))
                    split = True
                    break
                if e & mask != mask:
                    todo.append((e & ~mask, e))
                    todo.append((s, (e & ~mask) - 1))
                    split = True
                    break
        if split:
            continue
        bs = chr(s).encode("utf-8")
        be = chr(e).encode("utf-8")
        out.append(list(zip(bs, be)))
    return out



# ---------------------------------------------------------------------------
# NFA builder (Thompson construction)
# ---------------------------------------------------------------------------

# -- zero-width assertions ---------------------------------------------------
#
# An assertion is checked between two symbols.  The symbol before the
# position and the one after it each fall into one of these contexts;
# _CTX_EDGE is the start of input (before) or the end of input (after).

_CTX_EDGE = 0
_CTX_NL = 1
_CTX_WORD = 2
_CTX_OTHER = 3
_ALL_CTXS = (_CTX_EDGE, _CTX_NL, _CTX_WORD, _CTX_OTHER)
_BYTE_CTXS = (_CTX_NL, _CTX_WORD, _CTX_OTHER)

# Parser anchor -> assertion kind.
_ASSERTION_KIND = {
    AT_BEGINNING: "A",
    AT_BEGINNING_STRING: "A",
    AT_END: "z",
    AT_END_STRING: "z",
    AT_BEGINNING_LINE: "^m",
    AT_BEGINNING_LINE_ONIG: "^o",
    AT_END_LINE: "$m",
    AT_BOUNDARY: "b",
    AT_NON_BOUNDARY: "B",
    # Oniguruma's: turned into look-aheads by :func:`_tag_prev`.
    AT_UNI_BOUNDARY: "bu",
    AT_UNI_NON_BOUNDARY: "Bu",
    # Oniguruma's \G: resolved by :func:`_resolve_search_start`.
    AT_SEARCH_START: "G",
}
_WORD_KINDS = frozenset({"bu", "Bu"})
# The items of Oniguruma's bare \w, whose characters \b counts as word
# characters (including "²³¹¼½¾").
_ONIG_WORD_ITEMS = [(CATEGORY, CATEGORY_WORD), *_ONIG_LATIN1_WORD]
# At most this many character classes of look-behinds (and \b's word
# characters) in a search: its start needs 2 ** n states.
_MAX_WATCHED = 6
_START_KINDS = frozenset(
    {AT_BEGINNING, AT_BEGINNING_STRING, AT_BEGINNING_LINE, AT_BEGINNING_LINE_ONIG,
     AT_SEARCH_START}
)
_G_KINDS = frozenset({"G", "!G"})
_END_KINDS = frozenset({AT_END, AT_END_STRING, AT_END_LINE})


def _byte_ctx(b: int) -> int:
    if b == 10:
        return _CTX_NL
    return _CTX_WORD if b in _WORD else _CTX_OTHER


def _assertion_holds(kind: str, prev_ctx: int, next_ctx: int) -> bool:
    """Return whether assertion *kind* holds between the two contexts.

    ``"!"`` + *kind* (a negative look-behind of an anchor) is its negation.
    """
    if kind.startswith("!"):
        return not _assertion_holds(kind[1:], prev_ctx, next_ctx)
    if kind == "b":
        return (prev_ctx == _CTX_WORD) != (next_ctx == _CTX_WORD)
    if kind == "B":
        return (prev_ctx == _CTX_WORD) == (next_ctx == _CTX_WORD)
    if kind == "A":
        return prev_ctx == _CTX_EDGE
    if kind == "z":
        return next_ctx == _CTX_EDGE
    if kind == "^m":
        return prev_ctx in (_CTX_EDGE, _CTX_NL)
    if kind == "^o":
        # Oniguruma: no line starts after a "\n" that ends the input.
        return prev_ctx == _CTX_EDGE or (prev_ctx == _CTX_NL and next_ctx != _CTX_EDGE)
    if kind == "$m":
        return next_ctx in (_CTX_EDGE, _CTX_NL)
    raise ValueError(f"unknown assertion kind: {kind!r}")


def _prev_ctx_classes(kinds: set[str]) -> dict[int, int]:
    """Map every previous-symbol context to its class under *kinds*.

    Two contexts share a class when every assertion in *kinds* behaves the
    same after them; each class is named by its smallest context.  Only
    the class has to be remembered while matching, e.g. a single class
    when the pattern uses ``$`` alone, word / non-word for ``\b``.
    """
    ordered = sorted(kinds)
    seen: dict[tuple[bool, ...], int] = {}
    classes: dict[int, int] = {}
    for prev in _ALL_CTXS:
        sig = tuple(_assertion_holds(k, prev, nxt) for k in ordered for nxt in _ALL_CTXS)
        classes[prev] = seen.setdefault(sig, prev)
    return classes


def _strip_edge_anchors(items: list, at_start: bool, at_end: bool) -> list:
    r"""Drop anchors that always hold because they sit at the pattern's edge.

    ``^``/``\A`` before anything that consumes input and ``$``/``\z``
    after everything that does are always true for a full match, so they
    are removed instead of costing automaton states.
    """
    items = list(items)
    if at_start:
        while items and items[0][0] == AT and items[0][1] in _START_KINDS:
            items.pop(0)
    if at_end:
        while items and items[-1][0] == AT and items[-1][1] in _END_KINDS:
            items.pop()
    if not items:
        return items
    if len(items) == 1:
        return [_strip_edge_item(items[0], at_start, at_end)]
    if at_start:
        items[0] = _strip_edge_item(items[0], True, False)
    if at_end:
        items[-1] = _strip_edge_item(items[-1], False, True)
    return items


def _strip_edge_item(item, at_start: bool, at_end: bool):
    if not (at_start or at_end):
        return item
    op, val = item
    if op == BRANCH:
        _, branches = val
        return (BRANCH, (None, [_strip_edge_anchors(b, at_start, at_end) for b in branches]))
    if op == FLAGS:
        add, delete, pattern = val
        return (FLAGS, (add, delete, _strip_edge_anchors(pattern, at_start, at_end)))
    return item


class NFABuilder:
    """Build a Thompson NFA from a parser AST."""

    def __init__(
        self,
        *,
        case_insensitive: bool = False,
        dot_all: bool = False,
        bytes_mode: bool = False,
        unicode_classes: bool = False,
        onig_fold: bool = False,
        pcre_props: bool = False,
        unicode_version: str = DEFAULT_VERSION,
        max_dfa_states: int = MAX_DFA_STATES,
        watched: list[tuple[tuple[int, int], ...]] | None = None,
    ):
        self._next: int = 0
        self.transitions: dict[tuple[int, int], set[int]] = {}
        # Epsilons in priority order (first = preferred by a backtracking
        # search), which only the leftmost-first scan DFA looks at.
        self.epsilon: dict[int, list[int]] = {}
        # Conditional epsilons for zero-width assertions: src -> [(dst, kind)].
        self.assertion_epsilon: dict[int, list[tuple[int, str]]] = {}
        self.assertion_kinds: set[str] = set()
        # Look-ahead epsilons: src -> [(dst, index into self.lookaheads)].
        # :func:`_resolve_lookaheads` turns them into ordinary states.
        self.lookahead_epsilon: dict[int, list[tuple[int, int]]] = {}
        self.lookaheads: list[_Lookahead] = []
        self._lookahead_index: dict[tuple, int] = {}
        # Loops of ``*`` / ``+`` for the scan DFA: the epsilons that start
        # an iteration, (src, body start) -> loop, and the end of each
        # body -> (loop, exit state).  A backtracking engine leaves a loop
        # after an iteration that matched the empty string.
        self.loop_entries: dict[tuple[int, int], int] = {}
        self.loop_ends: dict[int, tuple[int, int]] = {}
        self.case_insensitive = case_insensitive
        self.dot_all = dot_all
        self.bytes_mode = bytes_mode
        self.unicode_classes = unicode_classes
        # Oniguruma's case folding under (?i): multi-character folds ("ss"
        # and "ß" match each other, see :meth:`_fold_run`), and a negated
        # item of a class is complemented before the class is folded.
        self.onig_fold = onig_fold
        # PCRE2's \p under (?i): Lu, Ll and Lt are L& and no other
        # property is folded.
        self.pcre_props = pcre_props
        # The Unicode version of properties and case folding.
        self.unicode_version = unicode_version
        self.max_dfa_states = max_dfa_states  # for look-ahead bodies
        # Oniguruma's look-behinds and \b / \B look at the character
        # before them: the classes they test (code-point intervals; \b
        # tests the word characters) are *watched*.  Every character ends
        # in a state of :attr:`char_tag`, whose bit i is set when the
        # character lies in watched class i; :func:`_tag_prev` reads them.
        # :meth:`build` collects the classes before it builds anything, and
        # the builders of look-aheads share the list.
        self.watched = [] if watched is None else watched
        self.char_tag: dict[int, int] = {}
        self._tag_ends: dict[tuple[int, int], int] = {}
        self._mask_atoms: list[tuple[int, list[tuple[int, int]]]] | None = None
        self._word_ivs: list[tuple[int, int]] | None = None
        # Look-behinds of one character: src -> [(dst, class, negate)].
        self.lookbehind_epsilon: dict[int, list[tuple[int, int, bool]]] = {}
        # PCRE's look-behinds of more characters: src -> [(dst, lb, negate)].
        # Look-behind lb is a trie over watched classes; its alternatives
        # end in the nodes lb_terminal[lb].  :func:`_tag_prev` tracks the
        # trie nodes that the characters read last reach: from every
        # floating root (an alternative may start anywhere) and, at the
        # start of the input, from the anchored roots ("^ab").
        self.multi_lb_epsilon: dict[int, list[tuple[int, int, bool]]] = {}
        self.lb_children: list[dict[int, int]] = []
        self.lb_float_roots: set[int] = set()
        self.lb_anchored_roots: set[int] = set()
        self.lb_terminal: list[frozenset[int]] = []
        self._ri_lb: int | None = None  # see _ri_parity()
        # The states that read k continuation bytes, then are at a state.
        self._utf8_tails: dict[int, list[int]] = {}
        # (dst, intervals) -> the first-byte edges of their UTF-8 trie.
        self._utf8_tries: dict[tuple[int, tuple], list[tuple[int, int]]] = {}
        # A look-ahead whose DFA depends on the character before it has one
        # per mask of that character, built on demand by
        # :meth:`lookahead_variant`: idx -> {mask: idx}.
        self.la_variants: dict[int, dict[int, int]] = {}
        self._la_subs: dict[int, tuple[bool, NFABuilder, int, int]] = {}
        # Set by :func:`_tag_prev` for a search: the start state per mask of
        # the character before it, and the look-aheads (?=C) of the
        # watched classes C, which classify that character.
        self.tag_starts: dict[int, int] | None = None
        self.class_lookaheads: list[int] = []
        # Set by :func:`_resolve_search_start` for a search with \G: the
        # start states (per mask, as tag_starts) where the search starts.
        self.g_starts: dict[int, int] | None = None
        # The symbols: bytes, or with :class:`_Atoms` code-point classes
        # (:class:`_CodepointNFABuilder`).
        self.atoms: _Atoms | None = None

    # -- state helpers -------------------------------------------------------

    def _new(self) -> int:
        s = self._next
        if s >= _MAX_NFA_STATES:
            raise SizeLimitExceeded(f"NFA state limit exceeded ({_MAX_NFA_STATES})")
        self._next += 1
        return s

    def _tr(self, src: int, byte: int, dst: int) -> None:
        self.transitions.setdefault((src, byte), set()).add(dst)

    def _eps(self, src: int, dst: int) -> None:
        targets = self.epsilon.setdefault(src, [])
        if dst not in targets:
            targets.append(dst)

    def _assertion_eps(self, src: int, dst: int, kind: str) -> None:
        self.assertion_epsilon.setdefault(src, []).append((dst, kind))
        self.assertion_kinds.add(kind)

    @property
    def has_assertions(self) -> bool:
        return bool(self.assertion_kinds)

    # -- character helpers ---------------------------------------------------

    def word_intervals(self) -> list[tuple[int, int]]:
        """The word characters of a Unicode ``\\b``: those of Oniguruma's bare
        ``\\w``, PCRE2's ``\\p{Xwd}`` (``(*UCP)``)."""
        if self._word_ivs is None:
            self._word_ivs = self._class_intervals(self.word_items, fold=False)
        return self._word_ivs

    @property
    def word_items(self) -> list:
        """The ``IN`` items of the word characters of a Unicode ``\\b``."""
        if self.pcre_props:
            return [(UNICODE_PROPERTY, ("pcre=Xwd", False))]
        return _ONIG_WORD_ITEMS

    @property
    def word_bit(self) -> int:
        """The index of the word characters of ``\\b`` in :attr:`watched`."""
        return self.watched.index(tuple(self.word_intervals()))

    @property
    def needs_tags(self) -> bool:
        """Whether something looks at the character before it:
        :func:`_tag_prev` resolves it."""
        return bool(
            self.assertion_kinds & _WORD_KINDS
            or self.la_variants
            or self.lookbehind_epsilon
            or self.multi_lb_epsilon
        )

    def _watch(self, ivs: list[tuple[int, int]]) -> int:
        """The index of class *ivs* in :attr:`watched`; added if new."""
        key = tuple(ivs)
        if key not in self.watched:
            self.watched.append(key)
        return self.watched.index(key)

    def _watch_classes(self, items: list) -> None:
        """Add the classes the look-behinds and ``\\b`` / ``\\B`` in *items*
        test to :attr:`watched`, under the flags each is compiled with."""
        for op, val in items:
            if op == FLAGS:
                saved = self._push_runtime_flags(val[0], val[1])
                try:
                    self._watch_classes(val[2])
                finally:
                    self._pop_runtime_flags(saved)
            elif op == BRANCH:
                for branch in val[1]:
                    self._watch_classes(branch)
            elif op == REPEAT:
                self._watch_classes(val[2])
            elif op == LOOKAHEAD:
                self._watch_classes(val[1])
            elif op == LOOKBEHIND and _multi_lookbehind(val[1]):
                # Any character: a character read ends the start of the input.
                self._watch(_remove_surrogates([(0, _MAX_CP)]))
                for seq in val[1][0][1][1]:
                    if seq and seq[0] == (AT, AT_BEGINNING_LINE):
                        self._watch([(10, 10)])
                    for node in seq:
                        if node[0] != AT:
                            self._watch(self._lookbehind_intervals([node]))
            elif op == GRAPHEME and not (isinstance(val, tuple) and val[1]):
                ri = self._ri_intervals()
                self._watch(ri)
                self._watch(_complement(ri))
            elif op == LOOKBEHIND and val[1][0][0] != AT:
                self._watch(self._lookbehind_intervals(val[1]))
            elif op == AT and val in (AT_UNI_BOUNDARY, AT_UNI_NON_BOUNDARY):
                self._watch(self.word_intervals())

    def _lookbehind_intervals(self, items: list) -> list[tuple[int, int]]:
        """The code points the one character *items* of a look-behind match."""
        if self.bytes_mode:
            raise ValueError("look-behind requires UTF-8")
        (op, val), = items
        if op == FLAGS:
            saved = self._push_runtime_flags(val[0], val[1])
            try:
                return self._lookbehind_intervals(val[2])
            finally:
                self._pop_runtime_flags(saved)
        if op == BRANCH:  # "a|[bc]": each alternative is one character
            return _normalize([iv for alt in val[1] for iv in self._lookbehind_intervals(alt)])
        fold = self.onig_fold and self.case_insensitive
        if op == LITERAL:
            if fold and val in full_folds(self.unicode_version):
                raise ValueError("look-behind of a character with a multi-character case fold")
            codes = self._fold_variants(val) if self.case_insensitive else (val,)
            return _remove_surrogates(_normalize([(c, c) for c in codes]))
        if op == IN:
            ivs = self._class_intervals(val)
            if fold and (FOLD_SEQUENCES, None) in val and any(
                _in_intervals(ivs, cp) for cp in full_folds(self.unicode_version)
            ):
                raise ValueError("look-behind of a character with a multi-character case fold")
            return ivs
        # ANY
        return _remove_surrogates([(0, _MAX_CP)] if self.dot_all else [(0, 9), (11, _MAX_CP)])

    def _tag_end(self, dst: int, mask: int) -> int:
        """With :attr:`watched` classes, the state a character of class mask
        *mask* ends in on its way to *dst*; else *dst*."""
        if not self.watched or self.bytes_mode:
            return dst
        key = (dst, mask)
        end = self._tag_ends.get(key)
        if end is None:
            end = self._tag_ends[key] = self._new()
            self.char_tag[end] = mask
            self._eps(end, dst)
        return end

    def mask_of(self, code: int) -> int:
        """The class mask of character *code*: bit i for watched class i."""
        mask = 0
        for i, ivs in enumerate(self.watched):
            if _in_intervals(ivs, code):
                mask |= 1 << i
        return mask

    def _atoms(self) -> list[tuple[int, list[tuple[int, int]]]]:
        """The non-ASCII code points by class mask: [(mask, intervals)]."""
        if self._mask_atoms is None:
            cuts = {0x80, _MAX_CP + 1}
            for ivs in self.watched:
                for lo, hi in ivs:
                    cuts.update(c for c in (lo, hi + 1) if c > 0x80)
            atoms: dict[int, list[tuple[int, int]]] = {}
            pts = sorted(cuts)
            for lo, nxt in zip(pts, pts[1:]):
                ivs = atoms.setdefault(self.mask_of(lo), [])
                if ivs and ivs[-1][1] == lo - 1:
                    ivs[-1] = (ivs[-1][0], nxt - 1)
                else:
                    ivs.append((lo, nxt - 1))
            self._mask_atoms = sorted(atoms.items())
        return self._mask_atoms

    def _ascii_tr(self, src: int, b: int, dst: int) -> None:
        """A transition on ASCII byte *b*, a whole character."""
        if self.watched:
            dst = self._tag_end(dst, self.mask_of(b))
        self._tr(src, b, dst)

    def _add_char(self, src: int, code: int, dst: int) -> None:
        """Add transition(s) for a single character code point."""
        if self.case_insensitive:
            for alt in self._fold_variants(code):
                self._add_char_raw(src, alt, dst)
        else:
            self._add_char_raw(src, code, dst)

    def _add_char_raw(self, src: int, code: int, dst: int) -> None:
        """Add transition for one code point (no case expansion)."""
        if self.bytes_mode:
            if code <= 255:
                self._tr(src, code, dst)
            return
        if _is_surrogate(code):
            return
        if self.watched:
            dst = self._tag_end(dst, self.mask_of(code))
        if code <= 127:
            self._tr(src, code, dst)
        else:
            utf8 = chr(code).encode("utf-8")
            prev = src
            for i, b in enumerate(utf8):
                nxt = dst if i == len(utf8) - 1 else self._new()
                self._tr(prev, b, nxt)
                prev = nxt

    def _fold_variants(self, code: int) -> frozenset[int]:
        """The characters ``(?i)`` lets *code* match.

        Bytes mode folds ASCII letters only, as re2 does for Latin-1
        (``(?i)\\xe9`` does not match ``\\xc9``).
        """
        if self.bytes_mode:
            if code < 128 and chr(code).isalpha():
                return frozenset({ord(chr(code).lower()), ord(chr(code).upper())})
            return frozenset({code})
        return _case_variants(code, self.unicode_version)

    def _add_utf8_paths(self, src: int, dst: int) -> None:
        """Add transitions for every valid multi-byte UTF-8 sequence.

        Uses shared intermediate states for a compact NFA.
        """
        if self.watched:
            self._add_utf8_intervals(src, dst, _remove_surrogates([(0x80, _MAX_CP)]))
            return
        # -- 2-byte sequences (U+0080 .. U+07FF) --
        inter = self._new()
        for first in range(0xC2, 0xE0):
            self._tr(src, first, inter)
        for second in range(0x80, 0xC0):
            self._tr(inter, second, dst)

        # -- 3-byte sequences (U+0800 .. U+FFFF, no surrogates) --
        cont3 = self._new()
        for b in range(0x80, 0xC0):
            self._tr(cont3, b, dst)
        s_e0 = self._new()
        self._tr(src, 0xE0, s_e0)
        for sb in range(0xA0, 0xC0):
            self._tr(s_e0, sb, cont3)
        s_norm3 = self._new()
        for fb in list(range(0xE1, 0xED)) + [0xEE, 0xEF]:
            self._tr(src, fb, s_norm3)
        for sb in range(0x80, 0xC0):
            self._tr(s_norm3, sb, cont3)
        s_ed = self._new()
        self._tr(src, 0xED, s_ed)
        for sb in range(0x80, 0xA0):
            self._tr(s_ed, sb, cont3)

        # -- 4-byte sequences (U+10000 .. U+10FFFF) --
        # Shared continuation state for last two bytes
        cont4_last = self._new()
        for b in range(0x80, 0xC0):
            self._tr(cont4_last, b, dst)
        cont4_mid = self._new()
        for b in range(0x80, 0xC0):
            self._tr(cont4_mid, b, cont4_last)
        # F0: F0 [90-BF] cont4_mid
        s_f0 = self._new()
        self._tr(src, 0xF0, s_f0)
        for sb in range(0x90, 0xC0):
            self._tr(s_f0, sb, cont4_mid)
        # F1-F3: [F1-F3] [80-BF] cont4_mid
        s_fnorm = self._new()
        for fb in range(0xF1, 0xF4):
            self._tr(src, fb, s_fnorm)
        for sb in range(0x80, 0xC0):
            self._tr(s_fnorm, sb, cont4_mid)
        # F4: F4 [80-8F] cont4_mid
        s_f4 = self._new()
        self._tr(src, 0xF4, s_f4)
        for sb in range(0x80, 0x90):
            self._tr(s_f4, sb, cont4_mid)

    def _add_utf8_intervals(
        self, src: int, dst: int, intervals: list[tuple[int, int]]
    ) -> None:
        """Add transitions accepting the non-ASCII code points in *intervals*.

        Each interval is split into UTF-8 byte-range sequences.  Sequences
        share prefix states (a trie keyed by byte range) and trailing
        ``[80-BF]`` continuation states, which keeps the NFA small.
        """
        if self.watched:
            for mask, atom in self._atoms():
                ivs = _intersect(intervals, atom)
                if ivs:
                    self._add_utf8_trie(src, self._tag_end(dst, mask), ivs)
            return
        self._add_utf8_trie(src, dst, intervals)

    def _add_utf8_trie(self, src: int, dst: int, intervals: list[tuple[int, int]]) -> None:
        """:meth:`_add_utf8_intervals` for one target state.

        Calls with the same *dst* and *intervals* share the trie below the
        first byte: the subsets of states that equal sources reach are equal.
        """
        key = (dst, tuple(intervals))
        edges = self._utf8_tries.get(key)
        if edges is None:
            edges = self._utf8_tries[key] = self._utf8_trie_edges(dst, intervals)
        for b, t in edges:
            self._tr(src, b, t)

    def _utf8_trie_edges(self, dst: int, intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Build the trie of the UTF-8 sequences of *intervals* that ends at
        *dst*; return its first-byte edges (byte, state)."""
        # Shared by all tries for dst: subsets of equal tails are equal.
        tails = self._utf8_tails.setdefault(dst, [dst])
        trie: dict[tuple[int, int, int], int] = {}
        edges: list[tuple[int, int]] = []

        def tail(k: int) -> int:
            # State that consumes exactly k continuation bytes, then is at dst.
            while len(tails) <= k:
                s = self._new()
                for b in range(0x80, 0xC0):
                    self._tr(s, b, tails[-1])
                tails.append(s)
            return tails[k]

        def edge(cur: int | None, b: int, nxt: int) -> None:
            if cur is None:
                edges.append((b, nxt))
            else:
                self._tr(cur, b, nxt)

        for lo, hi in intervals:
            for seq in _utf8_sequences(lo, hi):
                k = 0
                while k < len(seq) - 1 and seq[-1 - k] == (0x80, 0xBF):
                    k += 1
                head = seq[: len(seq) - k]
                cur: int | None = None  # the source
                for i, (blo, bhi) in enumerate(head):
                    if i == len(head) - 1:
                        nxt = tail(k)
                        for b in range(blo, bhi + 1):
                            edge(cur, b, nxt)
                    else:
                        key = (-1 if cur is None else cur, blo, bhi)
                        nxt = trie.get(key)
                        if nxt is None:
                            nxt = self._new()
                            trie[key] = nxt
                            for b in range(blo, bhi + 1):
                                edge(cur, b, nxt)
                        cur = nxt
        return edges

    def _char_set(self, items: list) -> set[int]:
        """Resolve a bytes-mode ``IN`` item list to a set of byte values.

        (UTF-8 mode resolves classes to code-point intervals instead, see
        :meth:`_class_intervals`.)
        """
        chars: set[int] = set()
        negate = False
        for op, value in items:
            if op == NEGATE:
                negate = True
                continue
            if op == LITERAL:
                codes = range(value, value + 1)
            elif op == RANGE:
                codes = range(value[0], min(value[1], 255) + 1)
            elif op == CATEGORY:
                chars |= _category_bytes(value)
                continue
            elif op == UNICODE_PROPERTY:
                prop_name, prop_negate = value
                prop = _unicode_property_bytes(prop_name, False, 256)
                if self.case_insensitive:
                    # Fold first, then negate (re2): (?i)\P{Lu} excludes "a".
                    prop = frozenset(a for c in prop for a in self._fold_variants(c))
                chars |= frozenset(range(256)) - prop if prop_negate else prop
                continue
            elif op == IN:
                chars |= self._char_set(value)
                continue
            else:
                continue
            for c in codes:
                if self.case_insensitive:
                    chars.update(self._fold_variants(c))
                elif c < 256:
                    chars.add(c)
        chars &= set(range(256))
        if negate:
            chars = set(range(256)) - chars
        return chars

    # -- fragment builders ---------------------------------------------------

    def build(self, parsed, *, full_match: bool = True) -> tuple[int, int]:
        """Build the NFA of *parsed*; return its start and accept state.

        For a full match, anchors at the pattern's edges always hold and
        are dropped (:func:`_strip_edge_anchors`).
        """
        items = list(parsed)
        if full_match:
            items = _strip_edge_anchors(items, True, True)
        if not self.bytes_mode and _has_grapheme(items):
            # A whole match has no characters before it.
            items, _ = self._mark_graphemes(items, full_match)
        self._watch_classes(items)
        return self._seq(items)

    def _mark_graphemes(self, items: list, even: bool) -> tuple[list, bool]:
        """Mark each ``\\X`` in *items* (``(GRAPHEME, even)``) with whether
        an even number of regional indicators surely ends right before it
        (*even*: before *items*); also return that for the end of *items*.

        Where it holds, \\X needs no look-behind: a regional indicator it
        starts with pairs with the next one.  After a \\X it holds when a
        regional indicator follows.
        """
        ri = self._ri_intervals()
        out = []
        for op, val in items:
            if op == GRAPHEME:
                pairwise = val[0] if isinstance(val, tuple) else val == _PAIRWISE
                out.append((op, (pairwise, even)))
                even = True
            elif op == REPEAT and _greedy_grapheme_repeat(val):
                lo, hi, _, _ = val
                if lo:
                    body, even = self._mark_graphemes([(REPEAT, (lo, lo, val[2], False))], even)
                    out += body
                tail, ends = _grapheme_repeat_tail(hi - lo if hi != MAXREPEAT else None)
                body, _ = self._mark_graphemes(tail, even)
                out += body
                even = even and all(self._mark_graphemes(alt, even)[1] for alt in ends)
            elif op == LITERAL:
                out.append((op, val))
                even = not _in_intervals(ri, val)
            elif op == IN:
                out.append((op, val))
                even = not _intersect(self._class_intervals(val), ri)
            elif op in (AT, LOOKBEHIND):
                out.append((op, val))
            elif op == LOOKAHEAD:
                out.append((op, (val[0], self._mark_graphemes(val[1], even)[0])))
            elif op == FLAGS:
                saved = self._push_runtime_flags(val[0], val[1])
                try:
                    body, even = self._mark_graphemes(val[2], even)
                finally:
                    self._pop_runtime_flags(saved)
                out.append((op, (val[0], val[1], body)))
            elif op == BRANCH:
                marked = [self._mark_graphemes(branch, even) for branch in val[1]]
                out.append((op, (val[0], [body for body, _ in marked])))
                even = all(after for _, after in marked)
            elif op == REPEAT:
                lo, hi, body, lazy = val
                if hi == 0:
                    out.append((op, (lo, hi, self._mark_graphemes(body, even)[0], lazy)))
                    continue
                # Every iteration starts where the one before ended.
                entry = even and (hi == 1 or self._mark_graphemes(body, even)[1])
                body, after = self._mark_graphemes(body, entry)
                out.append((op, (lo, hi, body, lazy)))
                even = after and (lo > 0 or even)
            else:  # ANY, BYTE
                out.append((op, val))
                even = False
        return out, even

    def _epsilon_fragment(self) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        self._eps(s0, s1)
        return s0, s1

    def _push_runtime_flags(self, add_flags: int, del_flags: int) -> tuple[bool, bool]:
        old = (self.case_insensitive, self.dot_all)
        if add_flags & IGNORECASE:
            self.case_insensitive = True
        if del_flags & IGNORECASE:
            self.case_insensitive = False
        if add_flags & DOTALL:
            self.dot_all = True
        if del_flags & DOTALL:
            self.dot_all = False
        return old

    def _pop_runtime_flags(self, saved: tuple[bool, bool]) -> None:
        self.case_insensitive, self.dot_all = saved

    def _seq(self, items: list) -> tuple[int, int]:
        frags: list[tuple[int, int]] = []
        i = 0
        while i < len(items):
            if self.onig_fold and self.case_insensitive and items[i][0] == LITERAL:
                j = i + 1
                while j < len(items) and items[j][0] == LITERAL:
                    j += 1
                frags += self._fold_run([code for _, code in items[i:j]])
                i = j
            else:
                frags.append(self._elem(items[i]))
                i += 1
        return self._concat(frags)

    def _concat(self, frags: list[tuple[int, int]]) -> tuple[int, int]:
        if not frags:
            return self._epsilon_fragment()
        for a, b in zip(frags, frags[1:]):
            self._eps(a[1], b[0])
        return frags[0][0], frags[-1][1]

    def _alternatives(self, frags: list[tuple[int, int]]) -> tuple[int, int]:
        """Branch to *frags*, the first one preferred."""
        s0, s1 = self._new(), self._new()
        for start, accept in frags:
            self._eps(s0, start)
            self._eps(accept, s1)
        return s0, s1

    def _fold_run(self, codes: list[int]) -> list[tuple[int, int]]:
        """Fragments for a run of literals under Oniguruma's (?i).

        Oniguruma cuts the run into units from the left.  A literal whose
        own full fold has several characters ("ß", "ﬃ") is a unit; else the
        longest stretch of 3 or 2 literals whose folds spell the full fold
        of some code point ("ss": "ß", "ẞ"), else one literal.  A stretch
        matches itself (each literal folded) or those code points; nothing
        is regrouped across units, so "sss" matches "ßs" but not "sß".
        """
        multi = full_folds(self.unicode_version)
        simple = simple_folds(self.unicode_version)
        seqs = _fold_sequences(self.unicode_version)
        frags = []
        i = 0
        while i < len(codes):
            full = multi.get(codes[i])
            if full is not None:
                frags.append(self._fold_unit(seqs[full], full))
                i += 1
                continue
            for k in (3, 2):
                chunk = codes[i : i + k]
                if len(chunk) == k and not any(c in multi for c in chunk):
                    folded = "".join(chr(simple.get(c, c)) for c in chunk)
                    if folded in seqs:
                        frags.append(self._fold_unit(seqs[folded], folded))
                        i += k
                        break
            else:
                frags.append(self._literal(codes[i]))
                i += 1
        return frags

    def _fold_unit(self, codes: tuple[int, ...], folded: str) -> tuple[int, int]:
        """*codes* (each with its simple-fold variants) or the characters of
        their common full fold *folded*, each folded."""
        s0, s1 = self._new(), self._new()
        for code in codes:
            self._add_char(s0, code, s1)
        return self._alternatives([
            (s0, s1), self._concat([self._literal(ord(c)) for c in folded])
        ])

    def _elem(self, item) -> tuple[int, int]:
        op, val = item
        if op == LITERAL:
            return self._literal(val)
        if op == ANY:
            return self._any()
        if op == BYTE:
            return self._byte()
        if op == IN:
            return self._in(val)
        if op == BRANCH:
            return self._branch(val)
        if op == FLAGS:
            return self._flags(val)
        if op == REPEAT:
            return self._repeat(val)
        if op == AT:
            kind = _ASSERTION_KIND.get(val)
            if kind is None:
                raise ValueError(f"Unsupported anchor: {val}")
            s0, s1 = self._new(), self._new()
            self._assertion_eps(s0, s1, kind)
            return s0, s1
        if op == LOOKAHEAD:
            return self._lookahead(*val)
        if op == LOOKBEHIND:
            return self._lookbehind(*val)
        if op == GRAPHEME:
            pairwise, even = val if isinstance(val, tuple) else (val == _PAIRWISE, False)
            return self._grapheme(pairwise, even)
        raise ValueError(f"Unsupported regex op: {op}")

    def _lookbehind(self, negate: bool, items: list) -> tuple[int, int]:
        """``(?<=X)`` / ``(?<!X)`` of one character *X*, an epsilon that
        :func:`_tag_prev` resolves; ``(?<!A)`` of an anchor *A*, the
        assertion ``"!"`` + *A*'s kind."""
        s0, s1 = self._new(), self._new()
        if items[0][0] == AT:
            kind = _ASSERTION_KIND.get(items[0][1])
            if kind is None or kind in _WORD_KINDS:
                raise ValueError(f"Unsupported anchor: {items[0][1]}")
            self._assertion_eps(s0, s1, "!" + kind)
            return s0, s1
        if _multi_lookbehind(items):
            lb = self._lookbehind_trie(items[0][1][1])
            self.multi_lb_epsilon.setdefault(s0, []).append((s1, lb, negate))
            return s0, s1
        cls = self.watched.index(tuple(self._lookbehind_intervals(items)))
        self.lookbehind_epsilon.setdefault(s0, []).append((s1, cls, negate))
        return s0, s1

    def _grapheme(self, pairwise: bool, even: bool) -> tuple[int, int]:
        """PCRE's ``\\X``: one extended grapheme cluster as PCRE2 splits it,
        never a shorter one (\\X does not backtrack).  With *even*, an even
        number of regional indicators surely ends before it
        (:meth:`_mark_graphemes`).  With *pairwise*, the cluster ends only
        where PCRE's table breaks between its last character and the next
        one (:meth:`_grapheme_repeat`)."""
        if self.bytes_mode:
            raise ValueError("\\X requires UTF-8")
        firsts, succ, pair = _grapheme_automaton(self.unicode_version, pairwise)
        s0, s1 = self._new(), self._new()
        ids = [self._new() for _ in succ]
        breaks = pcre_grapheme_breaks(self.unicode_version)
        starts: dict[tuple[bool | None, int], list[tuple[int, int]]] = {}
        for value, odd, state in firsts:
            # A regional indicator pairs with the next one after an even
            # number of them.
            if value == "RI" and even and odd:
                continue
            ri = value == "RI" and not even
            starts.setdefault((odd if ri else None, state), []).extend(breaks[value])
        for (odd, state), ivs in starts.items():
            src = s0
            if odd is not None:
                src = self._new()
                self.multi_lb_epsilon.setdefault(s0, []).append((src, self._ri_parity(), odd))
            self._add_intervals(src, ids[state], _remove_surrogates(_normalize(ivs)))
        for state, nxt in enumerate(succ):
            for t, ivs in nxt.items():
                self._add_intervals(ids[state], ids[t], ivs)
            if pairwise:
                # A next character that the last one does not join.
                breaks_after = _complement(pair[state])
                if breaks_after:
                    la0, la1 = self._lookahead(False, [
                        (FLAGS, (0, IGNORECASE, [(IN, [(RANGE, iv) for iv in breaks_after])]))
                    ])
                    self._eps(ids[state], la0)
                    self._eps(la1, s1)
                continue
            follow = _normalize([iv for ivs in nxt.values() for iv in ivs])
            if not follow:
                self._eps(ids[state], s1)
                continue
            # Ends where the next character does not join (also under (?i)).
            la0, la1 = self._lookahead(
                True, [(FLAGS, (0, IGNORECASE, [(IN, [(RANGE, iv) for iv in follow])]))]
            )
            self._eps(ids[state], la0)
            self._eps(la1, s1)
        return s0, s1

    def _ri_parity(self) -> int:
        """The look-behind (in :attr:`lb_terminal`) that holds after an even
        number of regional indicators (none at the start of the input)."""
        if self._ri_lb is None:
            ri = self._ri_intervals()
            other = self.watched.index(tuple(_complement(ri)))
            ri_cls = self.watched.index(tuple(ri))
            floating, even, odd = (len(self.lb_children) + i for i in range(3))
            self.lb_children += [{other: even}, {ri_cls: odd}, {ri_cls: even}]
            self.lb_float_roots.add(floating)
            self.lb_anchored_roots.add(even)
            self.lb_terminal.append(frozenset({even}))
            self._ri_lb = len(self.lb_terminal) - 1
        return self._ri_lb

    def _ri_intervals(self) -> list[tuple[int, int]]:
        return list(pcre_grapheme_breaks(self.unicode_version)["RI"])

    def _lookbehind_trie(self, sequences: list[list]) -> int:
        """Add the trie of a look-behind's alternatives *sequences* (of one
        character nodes, maybe led by a start anchor) over watched
        classes; its index in :attr:`lb_terminal`."""
        if self.bytes_mode:
            raise ValueError("look-behind requires UTF-8")

        def new_node() -> int:
            self.lb_children.append({})
            return len(self.lb_children) - 1

        floating, anchored = new_node(), new_node()
        self.lb_float_roots.add(floating)
        self.lb_anchored_roots.add(anchored)
        terminal = set()
        for seq in sequences:
            classes = [
                self.watched.index(tuple(self._lookbehind_intervals([node])))
                for node in seq
                if node[0] != AT
            ]
            roots = [floating]
            if seq and seq[0][0] == AT:
                roots = [anchored]
                if seq[0][1] == AT_BEGINNING_LINE:  # or after "\n"
                    roots.append(floating)
                    newline = self.watched.index(((10, 10),))
            for root in roots:
                node = root
                path = [newline, *classes] if root == floating and roots != [floating] else classes
                for cls in path:
                    children = self.lb_children[node]
                    if cls not in children:
                        children[cls] = new_node()
                    node = children[cls]
                terminal.add(node)
        self.lb_terminal.append(frozenset(terminal))
        return len(self.lb_terminal) - 1

    def _lookahead(self, negate: bool, items: list) -> tuple[int, int]:
        """``(?=items)`` / ``(?!items)``: an epsilon tagged with the DFA of
        *items*, compiled under the flags in effect here.

        Copies made by a counted repeat share one compiled look-ahead.
        """
        idx = self.lookahead_index(negate, items)
        s0, s1 = self._new(), self._new()
        self.lookahead_epsilon.setdefault(s0, []).append((s1, idx))
        return s0, s1

    def lookahead_index(self, negate: bool, items: list) -> int:
        """The index in :attr:`lookaheads` of ``(?=items)`` / ``(?!items)``.

        With Oniguruma's ``\\b`` / ``\\B`` or a look-behind in *items*, the
        DFA depends on the character before the look-ahead: one is built
        per class mask of that character (:meth:`lookahead_variant`), and
        the index is the one for mask 0.
        """
        key = (negate, repr(items), self.case_insensitive, self.dot_all)
        idx = self._lookahead_index.get(key)
        if idx is not None:
            return idx
        sub = self._sub_builder()
        start, accept = sub._seq(items)
        if sub.multi_lb_epsilon:
            raise ValueError(_LONG_LOOKBEHIND_UNSUPPORTED)
        # R·Σ*: a match of the DFA ends at the end of the input, so a
        # nested look-ahead or an end anchor in R that is still open
        # where R ends is decided by the bytes after it.
        rest = sub._new()
        sub._eps(accept, rest)
        for b in range(256):
            sub._tr(rest, b, rest)
        if sub.needs_tags:
            idx = self._add_lookahead(negate, *_tag_prev(sub, start, rest, 0))
            self.la_variants[idx] = {0: idx}
            self._la_subs[idx] = (negate, sub, start, rest)
        else:
            idx = self._add_lookahead(negate, sub, start, rest)
        self._lookahead_index[key] = idx
        return idx

    def _options(self) -> dict:
        """The options a builder of a look-ahead's body shares."""
        return dict(
            case_insensitive=self.case_insensitive,
            dot_all=self.dot_all,
            bytes_mode=self.bytes_mode,
            unicode_classes=self.unicode_classes,
            onig_fold=self.onig_fold,
            pcre_props=self.pcre_props,
            unicode_version=self.unicode_version,
            max_dfa_states=self.max_dfa_states,  # for nested look-aheads
            watched=self.watched,
        )

    def _sub_builder(self) -> NFABuilder:
        """A builder for the body of a look-ahead."""
        sub = NFABuilder(**self._options())
        sub._mask_atoms = self._mask_atoms
        return sub

    def lookahead_variant(self, idx: int, mask: int) -> int:
        """The variant of look-ahead *idx* (of :attr:`la_variants`) after a
        character of class mask *mask*."""
        variants = self.la_variants[idx]
        if mask not in variants:
            negate, sub, start, rest = self._la_subs[idx]
            variants[mask] = self._add_lookahead(negate, *_tag_prev(sub, start, rest, mask))
        return variants[mask]

    def _add_lookahead(self, negate: bool, sub: NFABuilder, start: int, accept: int) -> int:
        """Compile the NFA of R·Σ* to a :class:`_Lookahead`; its index."""
        sub, start, accept = _resolve_lookaheads(sub, start, accept)
        try:
            dfa = _nfa_to_dfa(sub, start, accept, self.max_dfa_states)
        except DFAStateLimitExceeded:
            # Not a DFAStateLimitExceeded: the bitnfa fallback needs
            # this DFA too, so it would fail the same way.
            raise SizeLimitExceeded(
                f"look-ahead needs more than {self.max_dfa_states} DFA states "
                "(raise max_dfa_states)"
            ) from None
        dfa = _minimize_dfa(_add_dead_state(dfa))
        self.lookaheads.append(_Lookahead.from_dfa(negate, dfa))
        return len(self.lookaheads) - 1

    def _literal(self, code: int) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        if not self.bytes_mode and _is_surrogate(code):
            return s0, s1
        self._add_char(s0, code, s1)
        return s0, s1

    def _any(self) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        if self.bytes_mode:
            # Bytes mode: match any single byte (except \n in non-dotall mode)
            for b in range(256):
                if self.dot_all or b != 10:
                    self._tr(s0, b, s1)
            return s0, s1
        # ASCII bytes (except \n in non-dotall mode)
        for b in range(128):
            if self.dot_all or b != 10:  # '\n' == 10
                self._ascii_tr(s0, b, s1)
        # Multi-byte UTF-8 sequences (all valid non-ASCII code points)
        self._add_utf8_paths(s0, s1)
        return s0, s1

    def _byte(self) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        for b in range(256):
            self._tr(s0, b, s1)
        return s0, s1

    def _in(self, items: list) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        if self.bytes_mode:
            for b in self._char_set(items):
                self._tr(s0, b, s1)
            return s0, s1
        # UTF-8 mode: resolve the whole class to code-point intervals.
        ivs = self._class_intervals(items)
        self._add_intervals(s0, s1, ivs)
        if self.onig_fold and self.case_insensitive and (FOLD_SEQUENCES, None) in items:
            # An Oniguruma bracket class also matches the full folds of its
            # members, after the class itself ("[sß]" finds "s" in "ss").
            folds = dict.fromkeys(
                cf
                for cp, cf in full_folds(self.unicode_version).items()
                if _in_intervals(ivs, cp)
            )
            if folds:
                return self._alternatives([
                    (s0, s1),
                    *(self._concat([self._literal(ord(c)) for c in f]) for f in folds),
                ])
        return s0, s1

    def _add_intervals(self, src: int, dst: int, ivs: list[tuple[int, int]]) -> None:
        """Transitions on the code points in *ivs*: ASCII bytes directly,
        everything else as UTF-8 sequences."""
        for lo, hi in ivs:
            if lo > 0x7F:
                break
            for b in range(lo, min(hi, 0x7F) + 1):
                self._ascii_tr(src, b, dst)
        self._add_utf8_intervals(src, dst, _clip(ivs, 0x80, 0x10FFFF))

    def _category_intervals(self, cat) -> list[tuple[int, int]]:
        """Code-point intervals of a positive ``\\d`` / ``\\s`` / ``\\w``."""
        if self.unicode_classes:
            if cat == CATEGORY_DIGIT:
                return list(_resolve_property("Nd", self.unicode_version))
            if cat == CATEGORY_SPACE:
                return list(_WHITE_SPACE)
            if cat == CATEGORY_WORD and self.onig_fold:  # onig_fold: syntax oniguruma
                return list(_onig_word(self.unicode_version))
        return _set_to_intervals(_category_bytes(cat))

    def _class_intervals(
        self, items: list, fold: bool | None = None, ascii_fold: bool = False
    ) -> list[tuple[int, int]]:
        """Resolve a UTF-8 mode ``IN`` item list to sorted code-point intervals.

        Follows re2: with case folding, every item is folded first; negated
        items (``\\P{..}``, ``\\D``, ``\\W``, ``\\S``) and the class itself are
        complemented after folding.  Oniguruma (:attr:`onig_fold`) complements
        a negated item before folding it.  Surrogates are never included.
        PCRE (:attr:`pcre_props`, and *ascii_fold* for its nested classes) folds
        ``\\d`` / ``\\s`` / ``\\w`` within ASCII only: ``(?i)\\w`` does not
        match U+212A (Kelvin sign) or U+017F (long s).
        """
        if fold is None:
            fold = self.case_insensitive
        if items and items[0] == (FULL_FOLD, SYMMETRIC):  # PCRE's "(?[A ^ B])"
            a, b = (self._class_intervals(node[1], fold) for node in items[1:])
            return _intersect(_normalize(a + b), _complement(_intersect(a, b)))
        negate = False
        acc: list[tuple[int, int]] = []
        for op, value in items:
            if op == NEGATE:
                negate = True
                continue
            item_negate = False
            if op == LITERAL:
                ivs = [(value, value)]
            elif op == RANGE:
                ivs = [value]
            elif op == CATEGORY:
                if value in _NOT_CATEGORY:
                    value = _NOT_CATEGORY[value]
                    item_negate = True
                ivs = self._category_intervals(value)
            elif op == UNICODE_PROPERTY:
                prop_name, item_negate = value
                if self.pcre_props:
                    if fold and prop_name in ("Lu", "Ll", "Lt"):
                        prop_name = "LC"
                    ivs = _normalize(list(_resolve_property(prop_name, self.unicode_version)))
                    acc.extend(_complement(ivs) if item_negate else ivs)
                    continue
                ivs = list(_resolve_property(prop_name, self.unicode_version))
            elif op == IN:
                if not self.onig_fold:
                    # Nested class (POSIX [:name:], PCRE's \s / \h / \v, an
                    # operand of "(?[...])"); folds and negates itself.  PCRE
                    # folds the first ones within ASCII, the last in full.
                    ascii_nested = self.pcre_props and (FULL_FOLD, None) not in value
                    acc.extend(self._class_intervals(value, ascii_fold=ascii_nested))
                    continue
                # Oniguruma folds the whole class once: a nested class
                # ("[a[^x]]", "&&") is resolved unfolded, then folded here.
                ivs = self._class_intervals(value, fold=False)
            else:
                continue
            ivs = _normalize(ivs)
            if item_negate and self.onig_fold:
                ivs = _complement(ivs)
                item_negate = False
            if fold and (ascii_fold or self.pcre_props and op == CATEGORY):
                ivs = _normalize(ivs + _clip(_fold_intervals(ivs, self.unicode_version), 0, 0x7F))
            elif fold:
                ivs = _fold_intervals(ivs, self.unicode_version)
                if self.onig_fold:
                    ivs = _add_same_folds(ivs, self.unicode_version)
            if item_negate:
                ivs = _complement(ivs)
            acc.extend(ivs)
        acc = _normalize(acc)
        return _complement(acc) if negate else _remove_surrogates(acc)

    def _branch(self, val) -> tuple[int, int]:
        _, branches = val
        s0, s1 = self._new(), self._new()
        for branch in branches:
            frag = self._seq(branch)
            self._eps(s0, frag[0])
            self._eps(frag[1], s1)
        return s0, s1

    def _flags(self, val) -> tuple[int, int]:
        add_flags, del_flags, pattern = val
        saved = self._push_runtime_flags(add_flags, del_flags)
        try:
            return self._seq(pattern)
        finally:
            self._pop_runtime_flags(saved)

    def _repeat(self, val) -> tuple[int, int]:
        lo, hi, pattern, lazy = val
        if lo == 0 and hi == MAXREPEAT:
            return self._star(pattern, lazy)
        if lo == 1 and hi == MAXREPEAT:
            return self._plus(pattern, lazy)
        if lo == 0 and hi == 1:
            return self._opt(pattern, lazy)
        return self._bounded(pattern, lo, hi, lazy)

    def _choice(self, src: int, body: int, skip: int, lazy: bool) -> None:
        """Epsilons from *src* into the repeated *body* and past it, the
        preferred one first (greedy: another round of the body)."""
        for dst in ((skip, body) if lazy else (body, skip)):
            self._eps(src, dst)

    def _star(self, pattern, lazy: bool = False) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._choice(s0, f[0], s1, lazy)
        self._choice(f[1], f[0], s1, lazy)
        self._loop(s0, f, s1)
        return s0, s1

    def _plus(self, pattern, lazy: bool = False) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._eps(s0, f[0])
        self._choice(f[1], f[0], s1, lazy)
        self._loop(s0, f, s1)
        return s0, s1

    def _loop(self, s0: int, body: tuple[int, int], exit_: int) -> None:
        loop = len(self.loop_ends)
        self.loop_entries[(s0, body[0])] = loop
        self.loop_entries[(body[1], body[0])] = loop
        self.loop_ends[body[1]] = (loop, exit_)

    def _opt(self, pattern, lazy: bool = False) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._choice(s0, f[0], s1, lazy)
        self._eps(f[1], s1)
        return s0, s1

    def _bounded(self, pattern, lo: int, hi: int, lazy: bool = False) -> tuple[int, int]:
        frags = []
        for _ in range(lo):
            frags.append(self._seq(pattern))
        if hi == MAXREPEAT:
            frags.append(self._star(pattern, lazy))
        else:
            for _ in range(hi - lo):
                frags.append(self._opt(pattern, lazy))
        if not frags:
            s0, s1 = self._new(), self._new()
            self._eps(s0, s1)
            return s0, s1
        result = frags[0]
        for f in frags[1:]:
            self._eps(result[1], f[0])
            result = (result[0], f[1])
        return result


# ---------------------------------------------------------------------------
# NFA over code-point classes
# ---------------------------------------------------------------------------

# The symbols of atoms that are neither "\n" nor ASCII word characters
# (bytes of context _CTX_OTHER); 0xFF stands for an ill-formed character.
_ILL_FORMED = 0xFF
_OTHER_SYMBOLS = tuple(b for b in range(_ILL_FORMED) if b != 10 and b not in _WORD)
_SURROGATE_START = 0xD800


class _Atoms:
    """The code points cut into *atoms* by the character sets of a pattern:
    every set is a union of atoms.

    An atom is a symbol of :class:`_CodepointNFABuilder`, a byte value of
    the same context (:func:`_byte_ctx`) as its characters: ``"\n"`` and
    the ASCII word characters are cut off from the others, ``"\n"`` is
    symbol 10, word characters take word bytes, the rest other bytes.  So
    the DFA constructions evaluate assertions on atoms as they do on
    bytes.  No atom takes 0xFF, which stands for an ill-formed character.
    """

    def __init__(self, sets) -> None:
        sets = [[(10, 10)], _set_to_intervals(_WORD), *sets]
        cuts = {0, _SURROGATE_START, 0xE000, _MAX_CP + 1}
        for ivs in sets:
            for lo, hi in ivs:
                cuts.update((lo, hi + 1))
        # Elementary intervals [starts[i], starts[i + 1]): no set cuts one.
        self.starts = sorted(cuts)[:-1]
        member = [0] * len(self.starts)
        for j, ivs in enumerate(sets):
            for lo, hi in _remove_surrogates(list(ivs)):
                i = bisect_left(self.starts, lo)
                while i < len(self.starts) and self.starts[i] <= hi:
                    member[i] |= 1 << j
                    i += 1
        # The symbol of every elementary interval (-1: the surrogates),
        # one per combination of sets.
        word_symbols = iter(sorted(_WORD))
        other_symbols = iter(_OTHER_SYMBOLS)
        by_sets: dict[int, int] = {}
        self.symbol: list[int] = []
        for start, m in zip(self.starts, member):
            if start == _SURROGATE_START:
                self.symbol.append(-1)
                continue
            if m not in by_sets:
                if m & 1:
                    by_sets[m] = 10
                elif m & 2:  # at most 63 word atoms: one per word character
                    by_sets[m] = next(word_symbols)
                else:
                    sym = next(other_symbols, None)
                    if sym is None:
                        raise ValueError(
                            f"more than {len(_OTHER_SYMBOLS)} code-point classes"
                        )
                    by_sets[m] = sym
            self.symbol.append(by_sets[m])
        self._symbols: dict[tuple, list[int]] = {}

    def symbols(self, ivs: list[tuple[int, int]]) -> list[int]:
        """The atoms of code-point set *ivs* (one of the sets, or a union)."""
        key = tuple(ivs)
        out = self._symbols.get(key)
        if out is None:
            found: set[int] = set()
            for lo, hi in _remove_surrogates(list(ivs)):
                i = bisect_right(self.starts, lo) - 1
                while i < len(self.starts) and self.starts[i] <= hi:
                    found.add(self.symbol[i])
                    i += 1
            out = self._symbols[key] = sorted(found)
        return out

    def runs(self) -> list[tuple[int, int]]:
        """``(first code point, symbol)`` runs over all code points; the
        surrogates continue the run before them."""
        runs: list[tuple[int, int]] = []
        for start, sym in zip(self.starts, self.symbol):
            if sym >= 0 and (not runs or runs[-1][1] != sym):
                runs.append((start, sym))
        return runs


class _CodepointNFABuilder(NFABuilder):
    """A Thompson NFA over the atoms of the pattern's character sets
    (:class:`_Atoms`) instead of UTF-8 bytes: a set of any size is one
    transition per atom, where UTF-8 needs a trie of byte ranges, and a
    counted repeat ``\\p{Nd}{510}`` copies a few states, not hundreds.

    :func:`parse_to_nfa` builds it twice: a first pass (*atoms* ``None``)
    only collects the sets into *sets* and compiles no look-ahead.  It
    rejects what reads bytes (``\\C``) or classifies the character before
    a position (Oniguruma's look-behinds and ``\\b``).
    """

    def __init__(self, atoms: _Atoms | None, sets: dict, **options) -> None:
        super().__init__(**options)
        self.atoms = atoms
        self.sets = sets

    def _sub_builder(self) -> NFABuilder:
        return _CodepointNFABuilder(self.atoms, self.sets, **self._options())

    def _watch(self, ivs: list[tuple[int, int]]) -> int:
        raise ValueError("look-behinds and a Unicode \\b need the byte construction")

    def _add_intervals(self, src: int, dst: int, ivs: list[tuple[int, int]]) -> None:
        if self.atoms is None:
            self.sets.setdefault(tuple(ivs))
            return
        for sym in self.atoms.symbols(ivs):
            self._tr(src, sym, dst)

    def _add_char_raw(self, src: int, code: int, dst: int) -> None:
        if not _is_surrogate(code):
            self._add_intervals(src, dst, [(code, code)])

    def _any(self) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        ivs = [(0, _MAX_CP)] if self.dot_all else [(0, 9), (11, _MAX_CP)]
        self._add_intervals(s0, s1, _remove_surrogates(ivs))
        return s0, s1

    def _byte(self) -> tuple[int, int]:
        raise ValueError("\\C needs the byte construction")

    def _add_lookahead(self, negate: bool, sub: NFABuilder, start: int, accept: int) -> int:
        if self.atoms is None:  # collecting the sets
            self.lookaheads.append(None)
            return len(self.lookaheads) - 1
        return super()._add_lookahead(negate, sub, start, accept)


# ---------------------------------------------------------------------------
# NFA → DFA (subset construction)
# ---------------------------------------------------------------------------

class _Lookahead(NamedTuple):
    """A look-ahead ``(?=R)`` / ``(?!R)`` as the minimised DFA of R·Σ*.

    The check is decided once its state is *sure* (every continuation
    matches: R has matched) or dead (none does); at the end of the input
    it holds when R matches there (:meth:`at_end`).  An accepting state
    that is not sure is one where R ends only if the input ends, e.g.
    after ``a`` in ``(?=a\\z)``.
    """

    negate: bool
    initial: int
    accept: frozenset[int]
    sure: frozenset[int]  # states from which every continuation matches
    dead: int | None  # the state from which R can no longer match
    transitions: dict[tuple[int, int], int]

    @classmethod
    def from_dfa(cls, negate: bool, dfa: dict) -> _Lookahead:
        trans = dfa["transitions"]
        accept = frozenset(dfa["accept"])
        dead = next(
            (
                s
                for s in range(dfa["num_states"])
                if s not in accept and all(trans[(s, b)] == s for b in range(256))
            ),
            None,
        )
        # The greatest set of accepting states closed under every byte:
        # drop a state with a byte leading out, then recheck its predecessors.
        preds: dict[int, set[int]] = {}
        for (s, _), t in trans.items():
            preds.setdefault(t, set()).add(s)
        sure = set(accept)
        work = [s for s in sure if any(trans[(s, b)] not in sure for b in range(256))]
        while work:
            s = work.pop()
            if s not in sure:
                continue
            sure.discard(s)
            work.extend(p for p in preds.get(s, ()) if p in sure)
        return cls(negate, dfa["initial"], accept, frozenset(sure), dead, trans)

    def decided(self, state: int) -> bool | int:
        """``True`` / ``False`` when the check is decided in *state*
        (the look-ahead holds / fails), otherwise *state*."""
        if state in self.sure:
            return self.negate is False
        if state == self.dead:
            return self.negate
        return state

    def entry(self) -> bool | None:
        """The check decided where the look-ahead is entered, else ``None``."""
        res = self.decided(self.initial)
        return res if isinstance(res, bool) else None

    def step(self, state: int, byte: int) -> bool | int:
        """Advance a pending check by *byte*.

        Returns ``True`` when the look-ahead now holds, ``False`` when it
        fails, otherwise the new DFA state of the still pending check.
        """
        return self.decided(self.transitions[(state, byte)])

    def at_end(self, state: int) -> bool:
        """Whether a check pending in *state* holds at the end of the input."""
        return (state in self.accept) is not self.negate


def _advance_pending(
    lookaheads: list[_Lookahead], pending: frozenset[tuple[int, int]], byte: int
) -> frozenset[tuple[int, int]] | None:
    """Advance every pending look-ahead by *byte*; ``None`` when one fails."""
    out = set()
    for idx, state in pending:
        res = lookaheads[idx].step(state, byte)
        if res is False:
            return None
        if res is not True:
            out.add((idx, res))
    return frozenset(out)


def _resolve_lookaheads(
    builder: NFABuilder, start: int, accept: int
) -> tuple[NFABuilder, int, int]:
    """Replace look-ahead epsilons by a product with the pending checks.

    A state of the result is an NFA state paired with the look-aheads
    entered on the way to it that have not been decided yet, each with
    the state of its DFA.  Every byte advances them; a check that fails
    drops the path.  At the end of the input a pending check holds when
    R matches there (:meth:`_Lookahead.at_end`): a pending ``(?!R)``
    usually holds and a pending ``(?=R)`` usually fails, as in the
    ``regex`` module and PCRE when the match ends at the end of the
    subject.
    """
    if not builder.lookaheads:
        return builder, start, accept
    las = builder.lookaheads
    out = NFABuilder()
    ids: dict[tuple[int, frozenset[tuple[int, int]]], int] = {}
    queue: deque[tuple[int, frozenset[tuple[int, int]]]] = deque()

    def state(q: int, pending: frozenset[tuple[int, int]]) -> int:
        key = (q, pending)
        if key not in ids:
            try:
                ids[key] = out._new()
            except SizeLimitExceeded as exc:
                raise SizeLimitExceeded(f"{exc} while resolving look-aheads") from None
            queue.append(key)
        return ids[key]

    new_start = state(start, frozenset())
    new_accept = out._new()
    state_bytes = _state_bytes(builder)
    while queue:
        q, pending = queue.popleft()
        src = ids[(q, pending)]
        if q == accept and all(las[idx].at_end(st) for idx, st in pending):
            out._eps(src, new_accept)
        for t in builder.epsilon.get(q, ()):
            out._eps(src, state(t, pending))
        for t, kind in builder.assertion_epsilon.get(q, ()):
            out._assertion_eps(src, state(t, pending), kind)
        for t, idx in builder.lookahead_epsilon.get(q, ()):
            la = las[idx]
            holds = la.entry()
            if holds is None:
                out._eps(src, state(t, pending | {(idx, la.initial)}))
            elif holds:
                out._eps(src, state(t, pending))
        for b in sorted(state_bytes.get(q, ())):
            nxt = _advance_pending(las, pending, b) if pending else pending
            if nxt is None:
                continue
            for t in builder.transitions[(q, b)]:
                out._tr(src, b, state(t, nxt))
    return out, new_start, new_accept


def _multi_lookbehind(items: list) -> bool:
    """Whether look-behind body *items* is PCRE's alternatives of more than
    one character (or none, or led by an anchor): ``[(BRANCH, (None,
    sequences))]`` from the parser."""
    if len(items) != 1 or items[0][0] != BRANCH:
        return False
    return any(len(seq) != 1 or seq[0][0] == AT for seq in items[0][1][1])


def _tag_prev(
    builder: NFABuilder, start: int, accept: int, start_mask: int | None
) -> tuple[NFABuilder, int, int]:
    """Resolve what looks at the character before a position: Oniguruma's
    look-behinds and ``\\b`` / ``\\B``.

    A state of the result is an NFA state paired with the class mask of
    the character before it (bit i: in :attr:`~NFABuilder.watched` class
    i; ``None`` inside a character); every character ends in a state of
    :attr:`NFABuilder.char_tag`.  With that known, a look-behind of one
    character holds or not, ``\\b`` is ``(?!\\w)`` after a word character
    and ``(?=\\w)`` after any other, ``\\B`` the reverse, and a look-ahead
    that contains them takes its variant for the mask.  The start state
    is preceded by a character of mask *start_mask* (0: none, or none
    of the classes); with ``None`` (a search) the result has one start
    state per mask in :attr:`~NFABuilder.tag_starts` and returns the one
    for mask 0.
    """
    out = NFABuilder(max_dfa_states=builder.max_dfa_states)
    out.lookaheads = builder.lookaheads
    out._lookahead_index = builder._lookahead_index
    out.watched = builder.watched  # for mask_of(); out adds no characters
    ids: dict[tuple[int, int | None, frozenset[int]], int] = {}
    queue: deque[tuple[int, int | None, frozenset[int]]] = deque()
    # PCRE's longer look-behinds: the trie nodes the characters read last
    # reach (with the floating roots, which every position reaches).
    floating = frozenset(builder.lb_float_roots)
    children = builder.lb_children

    def step(reached: frozenset[int], mask: int) -> frozenset[int]:
        return frozenset(
            child
            for node in reached | floating
            for cls, child in children[node].items()
            if mask >> cls & 1
        )

    reads_mask, reads_reached = _tag_readers(builder)

    def state(q: int, mask: int | None, reached: frozenset[int]) -> int:
        # Forget what nothing after q looks at: fewer states to determinize.
        if mask is not None and q not in reads_mask:
            mask = 0
        if q not in reads_reached:
            reached = frozenset()
        key = (q, mask, reached)
        if key not in ids:
            ids[key] = out._new()
            queue.append(key)
        return ids[key]

    if builder.multi_lb_epsilon and start_mask != 0:
        # The characters before a search start or a look-ahead are unknown.
        raise ValueError(_LONG_LOOKBEHIND_UNSUPPORTED)
    start_reached = frozenset(builder.lb_anchored_roots)
    new_accept = out._new()
    if start_mask is None:
        if len(builder.watched) > _MAX_WATCHED:
            raise ValueError(f"more than {_MAX_WATCHED} different look-behind classes")
        out.tag_starts = {
            m: state(start, m, start_reached) for m in range(1 << len(builder.watched))
        }
        new_start = out.tag_starts[0]
        # The search classifies the character before its start with them.
        out.class_lookaheads = [
            builder.lookahead_index(
                False, [(FLAGS, (0, IGNORECASE, [(IN, [(RANGE, iv) for iv in ivs])]))]
            )
            for ivs in builder.watched
        ]
    else:
        new_start = state(start, start_mask, start_reached)
    word_bit = builder.word_bit if builder.assertion_kinds & _WORD_KINDS else 0
    state_bytes = _state_bytes(builder)
    while queue:
        q, mask, reached = queue.popleft()
        src = ids[(q, mask, reached)]
        if q == accept:
            out._eps(src, new_accept)
        for t in builder.epsilon.get(q, ()):
            dst = state(t, mask, reached)
            out._eps(src, dst)
            loop = builder.loop_entries.get((q, t))
            if loop is not None:
                out.loop_entries[(src, dst)] = loop
        end = builder.loop_ends.get(q)
        if end is not None:
            out.loop_ends[src] = (end[0], state(end[1], mask, reached))
        if mask is None and (
            any(kind in _WORD_KINDS for _, kind in builder.assertion_epsilon.get(q, ()))
            or any(idx in builder.la_variants for _, idx in builder.lookahead_epsilon.get(q, ()))
            or q in builder.lookbehind_epsilon
            or q in builder.multi_lb_epsilon
        ):
            raise ValueError("look-behind or word boundary after an unknown character")
        for t, cls, negate in builder.lookbehind_epsilon.get(q, ()):
            if bool(mask >> cls & 1) != negate:
                out._eps(src, state(t, mask, reached))
        for t, lb, negate in builder.multi_lb_epsilon.get(q, ()):
            if bool((reached | floating) & builder.lb_terminal[lb]) != negate:
                out._eps(src, state(t, mask, reached))
        for t, kind in builder.assertion_epsilon.get(q, ()):
            if kind in _WORD_KINDS:
                # \b: the next character is a word character iff this one
                # is not; \B: iff it is.
                word = bool(mask >> word_bit & 1)
                idx = builder.lookahead_index((kind == "bu") == word, [(IN, builder.word_items)])
                out.lookahead_epsilon.setdefault(src, []).append((state(t, mask, reached), idx))
            else:
                out._assertion_eps(src, state(t, mask, reached), kind)
        for t, idx in builder.lookahead_epsilon.get(q, ()):
            if idx in builder.la_variants:
                idx = builder.lookahead_variant(idx, mask)
            out.lookahead_epsilon.setdefault(src, []).append((state(t, mask, reached), idx))
        for b in sorted(state_bytes.get(q, ())):
            for t in builder.transitions[(q, b)]:
                tag = builder.char_tag.get(t)
                after = reached if tag is None or not children else step(reached, tag)
                out._tr(src, b, state(t, tag, after))
    return out, new_start, new_accept


_LONG_LOOKBEHIND_UNSUPPORTED = (
    "look-behind of more than one character, and \\X after what may be a regional "
    "indicator, are only supported in a whole match, outside look-aheads"
)
# (GRAPHEME, _PAIRWISE): a \\X that ends only where PCRE's table breaks
# between its last character and the next one; see _grapheme_repeat_tail().
_PAIRWISE = "pairwise"
_ANY_CHAR = (FLAGS, (DOTALL, 0, [(ANY, None)]))
_AT_END = (LOOKAHEAD, (True, [_ANY_CHAR]))


def _greedy_grapheme_repeat(val) -> bool:
    """Whether REPEAT *val* is a greedy ``\\X{lo,hi}`` of a bare ``\\X``,
    which backtracks as :func:`_grapheme_repeat_tail` describes; a group's
    (``(?:\\X)*``) gives back whole clusters, an ordinary repeat."""
    lo, hi, body, lazy = val
    return not lazy and hi > lo and body == [(GRAPHEME, REPEATED)]


def _grapheme_repeat_tail(most: int | None) -> tuple[list, list[list]]:
    """What a greedy ``\\X{lo,hi}`` matches after its first *lo* clusters,
    at most *most* (= hi - lo; ``None``: unbounded) more: the items, and
    their alternatives that end before a character.

    PCRE matches as many clusters as it can, then backtracks to the
    positions before it where its table breaks between two characters
    (pcre2_match, OP_EXTUNI), not to the cluster ends: in a run of
    regional indicators or before "ZWJ EP" it backs up further.
    """
    # In PCRE's order (for a search): the most clusters, then back.  The
    # repeats of (GRAPHEME, None) are ordinary ones.
    one = [(GRAPHEME, None)]
    if most is None:
        to_end = [[(REPEAT, (1, MAXREPEAT, [_ANY_CHAR], False)), _AT_END]]
        before = [(REPEAT, (0, MAXREPEAT, one, False))]
    else:
        to_end = [[(REPEAT, (most, most, one, False))]]
        if most > 1:
            to_end.append([(REPEAT, (1, most - 1, one, False)), _AT_END])
        before = [(REPEAT, (0, most - 1, one, False))] if most > 1 else []
    at_break = [*before, (GRAPHEME, _PAIRWISE)]
    return [(BRANCH, (None, [*to_end, at_break, []]))], [at_break, []]


def _has_grapheme(items: list) -> bool:
    """Whether *items* contain a ``\\X``."""
    for op, val in items:
        if op == GRAPHEME:
            return True
        if op in (FLAGS, REPEAT) and _has_grapheme(val[2]):
            return True
        if op == BRANCH and any(_has_grapheme(branch) for branch in val[1]):
            return True
        if op in (LOOKAHEAD, LOOKBEHIND) and _has_grapheme(val[1]):
            return True
    return False


def _tag_readers(builder: NFABuilder) -> tuple[set[int], set[int]]:
    """The NFA states from which :func:`_tag_prev` looks at the class mask
    of the character before (without reading one), and those from which
    it looks at the reached look-behind trie nodes (at any later point)."""
    eps: dict[int, list[int]] = {}
    chars: dict[int, list[int]] = {}
    for src, ts in builder.epsilon.items():
        eps.setdefault(src, []).extend(ts)
    for src, (_, t) in builder.loop_ends.items():
        eps.setdefault(src, []).append(t)
    for table in (
        builder.lookbehind_epsilon,
        builder.multi_lb_epsilon,
        builder.assertion_epsilon,
        builder.lookahead_epsilon,
    ):
        for src, entries in table.items():
            eps.setdefault(src, []).extend(entry[0] for entry in entries)
    for (src, _), ts in builder.transitions.items():
        chars.setdefault(src, []).extend(ts)
    mask_users = set(builder.lookbehind_epsilon)
    mask_users.update(
        q for q, entries in builder.assertion_epsilon.items()
        if any(kind in _WORD_KINDS for _, kind in entries)
    )
    mask_users.update(
        q for q, entries in builder.lookahead_epsilon.items()
        if any(idx in builder.la_variants for _, idx in entries)
    )
    return (
        _backward_reach(mask_users, [eps]),
        _backward_reach(set(builder.multi_lb_epsilon), [eps, chars]),
    )


def _backward_reach(targets: set[int], graphs: list[dict[int, list[int]]]) -> set[int]:
    """The states from which an edge path of *graphs* reaches *targets*."""
    preds: dict[int, list[int]] = {}
    for graph in graphs:
        for src, ts in graph.items():
            for t in ts:
                preds.setdefault(t, []).append(src)
    seen = set(targets)
    todo = list(targets)
    while todo:
        for src in preds.get(todo.pop(), ()):
            if src not in seen:
                seen.add(src)
                todo.append(src)
    return seen


def _resolve_search_start(
    builder: NFABuilder, start: int, accept: int, search: bool
) -> tuple[NFABuilder, int, int]:
    """Resolve Oniguruma's ``\\G``, which holds where the search started.

    A state of the result is an NFA state paired with whether it is still
    at that position (no character read yet, from a start where the
    search started).  A whole match starts there; a search gets the start
    states :attr:`~NFABuilder.g_starts` for its first position (per mask
    of :attr:`~NFABuilder.tag_starts`, or mask 0) and keeps the others
    for the positions after it.
    """
    out = NFABuilder(max_dfa_states=builder.max_dfa_states)
    out.lookaheads = builder.lookaheads
    out._lookahead_index = builder._lookahead_index
    out.watched = builder.watched
    out.class_lookaheads = builder.class_lookaheads
    ids: dict[tuple[int, bool], int] = {}
    queue: deque[tuple[int, bool]] = deque()

    def state(q: int, here: bool) -> int:
        key = (q, here)
        if key not in ids:
            ids[key] = out._new()
            queue.append(key)
        return ids[key]

    new_accept = out._new()
    if search:
        starts = builder.tag_starts or {0: start}
        if builder.tag_starts:
            out.tag_starts = {m: state(s, False) for m, s in starts.items()}
        out.g_starts = {m: state(s, True) for m, s in starts.items()}
        new_start = state(start, False)
    else:
        new_start = state(start, True)
    state_bytes = _state_bytes(builder)
    while queue:
        q, here = queue.popleft()
        src = ids[(q, here)]
        if q == accept:
            out._eps(src, new_accept)
        for t in builder.epsilon.get(q, ()):
            dst = state(t, here)
            out._eps(src, dst)
            loop = builder.loop_entries.get((q, t))
            if loop is not None:
                out.loop_entries[(src, dst)] = loop
        end = builder.loop_ends.get(q)
        if end is not None:
            out.loop_ends[src] = (end[0], state(end[1], here))
        for t, kind in builder.assertion_epsilon.get(q, ()):
            if kind in _G_KINDS:
                if here == (kind == "G"):
                    out._eps(src, state(t, here))
            else:
                out._assertion_eps(src, state(t, here), kind)
        for t, idx in builder.lookahead_epsilon.get(q, ()):
            out.lookahead_epsilon.setdefault(src, []).append((state(t, here), idx))
        for b in sorted(state_bytes.get(q, ())):
            for t in builder.transitions[(q, b)]:
                out._tr(src, b, state(t, False))
    return out, new_start, new_accept


def _epsilon_closure(states: set[int], eps: dict[int, list[int]]) -> frozenset[int]:
    closure = set(states)
    stack = list(states)
    while stack:
        s = stack.pop()
        for t in eps.get(s, ()):
            if t not in closure:
                closure.add(t)
                stack.append(t)
    return frozenset(closure)


def _state_bytes(builder: NFABuilder) -> dict[int, set[int]]:
    """Map each NFA state to the bytes it has transitions on."""
    out: dict[int, set[int]] = {}
    for src, b in builder.transitions:
        out.setdefault(src, set()).add(b)
    return out


def _cond_eps_closure(
    states: frozenset[int] | set[int],
    eps: dict[int, list[int]],
    assertion_eps: dict[int, list[tuple[int, str]]],
    prev_ctx: int,
    next_ctx: int,
) -> frozenset[int]:
    """Epsilon closure that also follows the assertions that hold.

    Regular epsilons are always followed; an assertion epsilon only when
    :func:`_assertion_holds` is true between the symbols of context
    *prev_ctx* (before the position) and *next_ctx* (after it).
    """
    closure = set(states)
    stack = list(states)
    while stack:
        s = stack.pop()
        for t in eps.get(s, ()):
            if t not in closure:
                closure.add(t)
                stack.append(t)
        for t, kind in assertion_eps.get(s, ()):
            if t not in closure and _assertion_holds(kind, prev_ctx, next_ctx):
                closure.add(t)
                stack.append(t)
    return frozenset(closure)


def _nfa_to_dfa(
    builder: NFABuilder, start: int, accept: int, max_states: int = MAX_DFA_STATES
) -> dict:
    r"""NFA→DFA subset construction.

    Each DFA state encodes *(frozenset of NFA states, previous context)*,
    where the previous context is reduced to the classes the pattern's
    assertions can tell apart (:func:`_prev_ctx_classes`).  Assertions
    are evaluated when the next byte (or the end of input) is known.
    Without assertions there is a single context class and the closure
    does not depend on the next byte.
    """
    eps = builder.epsilon
    aeps = builder.assertion_epsilon
    has_assertions = builder.has_assertions
    prev_class = _prev_ctx_classes(builder.assertion_kinds)
    state_bytes = _state_bytes(builder)

    def expand(nfa: frozenset[int], prev: int) -> dict[int, frozenset[int]]:
        """Closure of *nfa* before a byte, per context of that byte."""
        if not has_assertions:
            return dict.fromkeys(_BYTE_CTXS, nfa)
        return {ctx: _cond_eps_closure(nfa, eps, aeps, prev, ctx) for ctx in _BYTE_CTXS}

    def accepts(nfa: frozenset[int], prev: int) -> bool:
        if not has_assertions:
            return accept in nfa
        return accept in _cond_eps_closure(nfa, eps, aeps, prev, _CTX_EDGE)

    initial_key = (_epsilon_closure({start}, eps), prev_class[_CTX_EDGE])
    dfa_map: dict[tuple[frozenset[int], int], int] = {initial_key: 0}
    dfa_trans: dict[tuple[int, int], int] = {}
    dfa_accept: set[int] = set()
    if accepts(*initial_key):
        dfa_accept.add(0)

    counter = 1
    queue: deque[tuple[frozenset[int], int]] = deque([initial_key])
    while queue:
        cur_key = queue.popleft()
        cur_id = dfa_map[cur_key]
        expanded = expand(*cur_key)
        active: set[int] = set()
        for closure in set(expanded.values()):
            for s in closure:
                if s in state_bytes:
                    active |= state_bytes[s]

        for b in active:
            ctx = _byte_ctx(b)
            nxt_nfa: set[int] = set()
            for s in expanded[ctx]:
                nxt_nfa |= builder.transitions.get((s, b), set())
            if not nxt_nfa:
                continue
            nxt_key = (_epsilon_closure(nxt_nfa, eps), prev_class[ctx])
            if nxt_key not in dfa_map:
                if counter >= max_states:
                    raise DFAStateLimitExceeded(
                        f"DFA state limit exceeded ({max_states})"
                    )
                dfa_map[nxt_key] = counter
                counter += 1
                queue.append(nxt_key)
                if accepts(*nxt_key):
                    dfa_accept.add(dfa_map[nxt_key])
            dfa_trans[(cur_id, b)] = dfa_map[nxt_key]

    return {
        "num_states": counter,
        "initial": 0,
        "accept": dfa_accept,
        "transitions": dfa_trans,
    }


# ---------------------------------------------------------------------------
# DFA helpers
# ---------------------------------------------------------------------------

def _add_dead_state(dfa: dict) -> dict:
    """Ensure every (state, byte) pair has a transition.

    Missing transitions are redirected to an explicit *dead state* that
    loops to itself on every byte.
    """
    n = dfa["num_states"]
    trans = dict(dfa["transitions"])
    dead = n
    needs_dead = False

    for s in range(n):
        for b in range(256):
            if (s, b) not in trans:
                trans[(s, b)] = dead
                needs_dead = True

    if not needs_dead:
        return dfa

    for b in range(256):
        trans[(dead, b)] = dead

    return {
        "num_states": dead + 1,
        "initial": dfa["initial"],
        "accept": dfa["accept"],
        "transitions": trans,
    }


def _minimize_dfa(dfa: dict) -> dict:
    """Hopcroft's DFA minimisation."""
    n = dfa["num_states"]
    accept = dfa["accept"]
    trans = dfa["transitions"]
    initial = dfa["initial"]

    if n <= 1:
        return dfa

    accept_s = set(accept)
    non_accept_s = set(range(n)) - accept_s
    state_map, num_blocks = _refine_partition(n, trans, [accept_s, non_accept_s])

    new_trans: dict[tuple[int, int], int] = {}
    new_accept: set[int] = set()
    for (s, b), t in trans.items():
        new_trans[(state_map[s], b)] = state_map[t]
    for s in accept:
        new_accept.add(state_map[s])

    return {
        "num_states": num_blocks,
        "initial": state_map[initial],
        "accept": new_accept,
        "transitions": new_trans,
    }


def _refine_partition(
    n: int, trans: dict[tuple[int, int], int], partition: list[set[int]]
) -> tuple[list[int], int]:
    """Hopcroft's partition refinement of a complete DFA.

    Splits the blocks of *partition* until states in one block agree on
    the block of every successor.  Returns the block of each state, blocks
    numbered by their smallest state, and the number of blocks.
    """
    # Symbols with the same column (the same successor in every state)
    # split alike: refine on one representative each.  The coarsest
    # partition is unique, so this changes nothing but the run time.
    columns: dict[int, list[int | None]] = {}
    for (s, b), t in trans.items():
        col = columns.get(b)
        if col is None:
            col = columns[b] = [None] * n
        col[s] = t
    reps: dict[tuple, int] = {}
    for b, col in columns.items():
        reps.setdefault(tuple(col), b)

    # Reverse transitions: target -> [(symbol, source), ...]
    reverse: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for b in reps.values():
        for s, t in enumerate(columns[b]):
            if t is not None:
                reverse[t].append((b, s))

    # Blocks are addressed by id; a split keeps the id for one half and
    # appends the other, so the worklist can hold ids (O(1) membership).
    blocks: list[set[int]] = [set(b) for b in partition if b]
    block_of = [0] * n
    for i, block in enumerate(blocks):
        for st in block:
            block_of[st] = i
    work = list(range(len(blocks)))
    in_work = [True] * len(blocks)

    while work:
        a_id = work.pop()
        in_work[a_id] = False
        # X[c] = states that move into the splitter on byte c.
        X: dict[int, set[int]] = {}
        for a in blocks[a_id]:
            for c, src in reverse[a]:
                X.setdefault(c, set()).add(src)
        for c in sorted(X):
            touched: dict[int, set[int]] = {}
            for st in X[c]:
                touched.setdefault(block_of[st], set()).add(st)
            for y_id, inter in touched.items():
                y = blocks[y_id]
                if len(inter) == len(y):
                    continue
                y -= inter
                new_id = len(blocks)
                blocks.append(inter)
                for st in inter:
                    block_of[st] = new_id
                if in_work[y_id]:
                    work.append(new_id)
                    in_work.append(True)
                else:
                    small = new_id if len(inter) <= len(y) else y_id
                    work.append(small)
                    in_work.append(small == new_id)
                    in_work[y_id] = in_work[y_id] or small == y_id

    # Number the blocks by their smallest state (stable output).
    P = sorted(blocks, key=min)

    state_map = [0] * n
    for i, part in enumerate(P):
        for s in part:
            state_map[s] = i
    return state_map, len(P)


def _renumber(dfa: dict) -> dict:
    """Renumber states so that dead-state = 0, initial-state = 1, and all
    accepting states are grouped at the end (indices >= *first_accept*).

    This ordering allows the generated C matcher to use the efficient test
    ``return state >= first_accept;`` instead of a boolean lookup table.
    """
    n = dfa["num_states"]
    trans = dfa["transitions"]
    accept = dfa["accept"]
    initial = dfa["initial"]

    # Find dead state: non-accepting, all self-loops
    dead = None
    for s in range(n):
        if s in accept:
            continue
        if all(trans.get((s, b), s) == s for b in range(256)):
            dead = s
            break

    mapping: dict[int, int] = {}
    nxt = 0
    # 1. dead state → 0
    if dead is not None:
        mapping[dead] = 0
        nxt = 1
    # 2. initial state (if non-accepting) → next slot
    if initial not in mapping and initial not in accept:
        mapping[initial] = nxt
        nxt += 1
    # 3. remaining non-accepting states
    for s in range(n):
        if s not in mapping and s not in accept:
            mapping[s] = nxt
            nxt += 1
    # All states with index < first_accept are non-accepting.
    first_accept = nxt
    # 4. initial state (if accepting) → first accepting slot
    if initial not in mapping:
        mapping[initial] = nxt
        nxt += 1
    # 5. remaining accepting states
    for s in range(n):
        if s not in mapping:
            mapping[s] = nxt
            nxt += 1

    new_trans: dict[tuple[int, int], int] = {}
    new_accept: set[int] = set()
    for (s, b), t in trans.items():
        new_trans[(mapping[s], b)] = mapping[t]
    for s in accept:
        new_accept.add(mapping[s])

    return {
        "num_states": n,
        "initial": mapping[initial],
        "accept": new_accept,
        "first_accept": first_accept,
        "transitions": new_trans,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _build_nfa(
    pattern: str,
    flags: str = "",
    encoding: str = "utf8",
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    syntax: str = "re2",
) -> tuple[NFABuilder, int, int]:
    """Shared front-end: parse *pattern* and build a Thompson NFA whose
    look-aheads are resolved into ordinary states."""
    builder, start, accept = parse_to_nfa(
        pattern, flags, encoding, unicode_classes, max_dfa_states, syntax=syntax
    )
    return _resolve_lookaheads(builder, start, accept)


def parse_to_nfa(
    pattern: str,
    flags: str = "",
    encoding: str = "utf8",
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    *,
    full_match: bool = True,
    syntax: str = "re2",
    codepoint: bool = False,
) -> tuple[NFABuilder, int, int]:
    """Parse *pattern* and build its Thompson NFA (look-aheads unresolved).

    *full_match* drops anchors at the pattern's edges, which always hold
    when the whole input has to match.  *codepoint* builds it over
    code-point classes (:class:`_CodepointNFABuilder`): the builder's
    ``atoms`` then name its symbols.
    """
    check_choice("encoding", encoding, ENCODINGS)
    check_choice("syntax", syntax, SYNTAXES)
    onig = syntax == "oniguruma"
    if syntax != "re2" and encoding == "bytes":
        raise ValueError(f"syntax {syntax!r} requires encoding='utf8'")
    if onig:
        if "m" in flags:
            raise ValueError(
                "flag 'm' is not supported with syntax 'oniguruma' "
                "(^ and $ always match at lines; 's' is dot-all)"
            )
        unicode_classes = True
    if unicode_classes and encoding == "bytes":
        raise ValueError("unicode_classes requires encoding='utf8'")
    re_flags = 0
    ci = False
    da = False
    unknown = sorted(set(flags) - set("imsx"))
    if unknown:
        raise ValueError(
            f"unknown flag(s) {''.join(unknown)!r}; supported flags are i, m, s, x"
        )
    for f in flags:
        if f == "i":
            ci = True
            re_flags |= IGNORECASE
        elif f == "s":
            da = True
            re_flags |= DOTALL
        elif f == "m":
            re_flags |= MULTILINE
        elif f == "x" and syntax == "pcre":
            re_flags |= VERBOSE
        # Note: with syntax re2, 'x' (verbose) is intentionally NOT mapped
        # to VERBOSE: re2 does not support verbose mode; the flag is a
        # PCRE2 test directive that we ignore.
    if unicode_classes:
        re_flags |= UNICODE_CLASSES
    if onig:
        re_flags |= ONIGURUMA
    if syntax == "pcre":
        re_flags |= PCRE
    if not full_match:
        re_flags |= SEARCH

    parsed = _parse_regex(pattern, re_flags)

    options = dict(
        case_insensitive=ci,
        dot_all=da,
        bytes_mode=(encoding == "bytes"),
        unicode_classes=unicode_classes,
        onig_fold=onig,
        pcre_props=(syntax == "pcre"),
        unicode_version=UNICODE_VERSIONS[syntax],
        max_dfa_states=max_dfa_states,
    )
    if codepoint:
        if encoding == "bytes":
            raise ValueError("the code-point construction requires encoding='utf8'")
        sets: dict = {}
        _CodepointNFABuilder(None, sets, **options).build(parsed, full_match=full_match)
        builder: NFABuilder = _CodepointNFABuilder(_Atoms(sets), sets, **options)
    else:
        builder = NFABuilder(**options)
    start, accept = builder.build(parsed, full_match=full_match)
    atoms = builder.atoms
    if builder.needs_tags:
        # Matched as a whole, the input is preceded by no character.
        builder, start, accept = _tag_prev(builder, start, accept, 0 if full_match else None)
    if builder.assertion_kinds & _G_KINDS:
        builder, start, accept = _resolve_search_start(builder, start, accept, not full_match)
    builder.atoms = atoms
    return builder, start, accept


def check_max_dfa_states(value: int) -> None:
    """Validate the ``max_dfa_states`` option."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_dfa_states must be an int")
    if value < 1:
        raise ValueError("max_dfa_states must be at least 1")


def compile_regex(
    pattern: str,
    flags: str = "",
    encoding: str = "utf8",
    *,
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    syntax: str = "re2",
    codepoint: bool = False,
) -> dict:
    """Compile *pattern* to a minimised, renumbered DFA.

    Returns a dict with ``num_states``, ``initial``, ``accept``, and
    ``transitions`` keys.

    Parameters
    ----------
    encoding:
        ``"utf8"`` (default) treats the input as UTF-8 text; ``.`` matches
        one Unicode code point and character classes are Unicode-aware.
        ``"bytes"`` uses pure byte semantics: ``.`` matches one arbitrary
        byte and all literals/classes operate on raw byte values (0-255).
    unicode_classes:
        Give ``\\d`` and ``\\s`` their Unicode meaning (general category Nd
        and the White_Space property), as Hugging Face tokenizers do.
        ``\\w``, ``\\b`` and POSIX classes are rejected in this mode.
        Requires ``encoding="utf8"``.
    max_dfa_states:
        Abort with :class:`DFAStateLimitExceeded` when the subset
        construction needs more states than this.  Must be an int ≥ 1
        (``TypeError`` / ``ValueError`` otherwise).
    syntax:
        ``"re2"`` (default) or ``"oniguruma"``: the dialect of Hugging Face
        tokenizers (Ruby syntax).  It implies *unicode_classes*, gives
        ``\\w`` its Unicode meaning, makes ``^``/``$`` line anchors, and
        rejects flag ``m`` and ``encoding="bytes"``.
    codepoint:
        Build the DFA over code-point classes (:class:`_Atoms`, in
        ``"atoms"``) instead of bytes.
    """
    check_max_dfa_states(max_dfa_states)
    builder, start, accept = parse_to_nfa(
        pattern, flags, encoding, unicode_classes, max_dfa_states, syntax=syntax,
        codepoint=codepoint,
    )
    atoms = builder.atoms
    builder, start, accept = _resolve_lookaheads(builder, start, accept)

    dfa = _nfa_to_dfa(builder, start, accept, max_dfa_states)
    dfa = _add_dead_state(dfa)
    dfa = _minimize_dfa(dfa)
    dfa = _renumber(dfa)
    if atoms is not None:
        dfa["atoms"] = atoms
    return dfa


def _prune_positions(
    initial_bits: int, accept_bits: int, trans_masks: list[dict[int, int]]
) -> dict:
    """Drop positions that are unreachable or cannot reach an accept position.

    The remaining positions are renumbered contiguously from 0.  Returns the
    position-NFA dict of :func:`compile_nfa`.
    """
    num_positions = len(trans_masks)
    #  (a) Forward reachability from the initial set.
    reachable = initial_bits
    prev = 0
    while reachable != prev:
        prev = reachable
        p = reachable
        while p:
            pos = (p & -p).bit_length() - 1  # lowest set bit
            p &= p - 1
            for bits in trans_masks[pos].values():
                reachable |= bits

    #  (b) Backward reachability: positions from which some accept position
    #      is reachable (including accept positions themselves).
    #      Build reverse adjacency first.
    reverse_adj: list[int] = [0] * num_positions
    for p in range(num_positions):
        for bits in trans_masks[p].values():
            b = bits
            while b:
                q = (b & -b).bit_length() - 1
                b &= b - 1
                reverse_adj[q] |= 1 << p

    productive = accept_bits
    prev = 0
    while productive != prev:
        prev = productive
        p = productive
        while p:
            pos = (p & -p).bit_length() - 1
            p &= p - 1
            productive |= reverse_adj[pos]

    keep_mask = reachable & productive
    keep = []
    m = keep_mask
    while m:
        pos = (m & -m).bit_length() - 1
        m &= m - 1
        keep.append(pos)

    # Renumber if any positions were pruned.
    if len(keep) < num_positions:
        remap = {old: new for new, old in enumerate(keep)}
        num_positions = len(keep)

        new_initial = 0
        for old in keep:
            if initial_bits & (1 << old):
                new_initial |= 1 << remap[old]

        new_accept = 0
        for old in keep:
            if accept_bits & (1 << old):
                new_accept |= 1 << remap[old]

        new_trans: list[dict[int, int]] = []
        for old in keep:
            masks = trans_masks[old]
            remapped: dict[int, int] = {}
            for b, bits in masks.items():
                new_bits = 0
                remaining = bits & keep_mask
                while remaining:
                    q = (remaining & -remaining).bit_length() - 1
                    remaining &= remaining - 1
                    new_bits |= 1 << remap[q]
                if new_bits:
                    remapped[b] = new_bits
            new_trans.append(remapped)

        initial_bits = new_initial
        accept_bits = new_accept
        trans_masks = new_trans

    return {
        "num_positions": num_positions,
        "initial": initial_bits,
        "accept": accept_bits,
        "trans_masks": trans_masks,
    }


def _reduce_to_position_nfa(
    builder: NFABuilder, start: int, accept: int
) -> dict:
    """Reduce a Thompson NFA to a position NFA (Glushkov-equivalent).

    Eliminates epsilon-only intermediate states so that bit-positions are
    assigned only to states with outgoing byte transitions and the accept
    state.  After construction the NFA is pruned: positions that are not
    forward-reachable from the initial set or that cannot reach any accept
    position are removed, and the remaining positions are renumbered
    contiguously starting at 0.

    Returns the same dict format as :func:`compile_nfa`.
    """

    # -- Step 1: identify byte-states (states with outgoing byte transitions)
    byte_states: set[int] = set()
    for src, _b in builder.transitions:
        byte_states.add(src)

    # All relevant positions: byte-states plus the accept state.
    # The accept state must keep a bit so the accept check works even when
    # it has no outgoing byte transitions itself.
    all_positions = sorted(byte_states | {accept})
    old_to_new = {s: i for i, s in enumerate(all_positions)}
    num_positions = len(all_positions)

    state_bytes = _state_bytes(builder)

    # -- Step 2: initial bitset (ε-closure of start ∩ relevant positions)
    start_closure = _epsilon_closure({start}, builder.epsilon)
    initial_bits = 0
    for s in start_closure:
        if s in old_to_new:
            initial_bits |= 1 << old_to_new[s]

    # -- Step 3: accept bitset
    # A position is accepting if the Thompson accept state is ε-reachable
    # from it *or* if it is the accept state itself.
    accept_bits = 0
    for s in all_positions:
        if accept in _epsilon_closure({s}, builder.epsilon):
            accept_bits |= 1 << old_to_new[s]

    # -- Step 4: transition masks using only the reduced position set
    trans_masks: list[dict[int, int]] = [{} for _ in range(num_positions)]
    for old_s in all_positions:
        new_pos = old_to_new[old_s]
        masks: dict[int, int] = {}
        for b in state_bytes.get(old_s, ()):
            dests = builder.transitions.get((old_s, b), set())
            if dests:
                closure = _epsilon_closure(dests, builder.epsilon)
                bits = 0
                for s in closure:
                    if s in old_to_new:
                        bits |= 1 << old_to_new[s]
                if bits:
                    masks[b] = bits
        trans_masks[new_pos] = masks

    return _prune_positions(initial_bits, accept_bits, trans_masks)


def _reduce_to_position_nfa_assertions(
    builder: NFABuilder, start: int, accept: int
) -> dict:
    r"""Reduce a Thompson NFA with zero-width assertions to a position NFA.

    Each original position *p* is split into one copy per previous-context
    class (:func:`_prev_ctx_classes`): copy ``k*p + i`` means "the symbol
    before this position is of class *i*".  With only ``\b`` / ``\B``
    this is the word / non-word split (``2*p`` non-word, ``2*p+1`` word).

    Assertion epsilons are evaluated via :func:`_cond_eps_closure` during
    transition-mask construction so that the resulting position NFA is
    epsilon-free yet encodes the assertion semantics.

    Unlike :func:`_reduce_to_position_nfa`, positions include the start
    state and assertion source states in addition to byte-states and the
    accept state.  These extra positions carry no byte transitions of
    their own but participate via the conditional epsilon expansion that
    precedes every byte-transition step.
    """

    eps = builder.epsilon
    aeps = builder.assertion_epsilon
    prev_class = _prev_ctx_classes(builder.assertion_kinds)
    classes = sorted(set(prev_class.values()))
    class_idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)

    # -- Step 1: identify positions ----------------------------------------
    byte_states: set[int] = set()
    for src, _b in builder.transitions:
        byte_states.add(src)

    # Assertion source states need their own positions so they can be
    # tracked after a byte is consumed and later evaluated at end of input
    # (or before the next byte) via _cond_eps_closure.
    all_positions = sorted(byte_states | {accept} | {start} | set(aeps))
    old_to_new = {s: i for i, s in enumerate(all_positions)}
    num_positions = k * len(all_positions)

    state_bytes = _state_bytes(builder)

    def bit(orig: int, ctx_class: int) -> int:
        return 1 << (k * orig + class_idx[ctx_class])

    # -- Step 2: initial bitset (previous symbol: start of input) ----------
    initial_bits = 0
    for s in _epsilon_closure({start}, eps):
        if s in old_to_new:
            initial_bits |= bit(old_to_new[s], prev_class[_CTX_EDGE])

    # -- Step 3: accept bitset (next symbol: end of input) -----------------
    accept_bits = 0
    for s in all_positions:
        for c in classes:
            if accept in _cond_eps_closure({s}, eps, aeps, c, _CTX_EDGE):
                accept_bits |= bit(old_to_new[s], c)

    # -- Step 4: transition masks -----------------------------------------
    # For each position, expand through _cond_eps_closure *before* following
    # byte transitions – mirroring the DFA construction.  The set of active
    # bytes comes from the *expanded* set, not just the position itself.
    trans_masks: list[dict[int, int]] = [{} for _ in range(num_positions)]
    for old_s in all_positions:
        orig_p = old_to_new[old_s]
        for c in classes:
            expanded = {
                ctx: _cond_eps_closure({old_s}, eps, aeps, c, ctx)
                for ctx in _BYTE_CTXS
            }
            active: set[int] = set()
            for closure in expanded.values():
                for s in closure:
                    if s in state_bytes:
                        active |= state_bytes[s]

            masks: dict[int, int] = {}
            for b in active:
                ctx = _byte_ctx(b)
                dests: set[int] = set()
                for es in expanded[ctx]:
                    dests |= builder.transitions.get((es, b), set())
                if not dests:
                    continue
                bits = 0
                for s in _epsilon_closure(dests, eps):
                    if s in old_to_new:
                        bits |= bit(old_to_new[s], prev_class[ctx])
                if bits:
                    masks[b] = bits
            trans_masks[k * orig_p + class_idx[c]] = masks

    return _prune_positions(initial_bits, accept_bits, trans_masks)


def compile_nfa(
    pattern: str,
    flags: str = "",
    encoding: str = "utf8",
    *,
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    syntax: str = "re2",
    codepoint: bool = False,
) -> dict:
    """Compile *pattern* to NFA data for bit-parallel simulation.

    The Thompson NFA is first reduced to a position NFA (Glushkov-
    equivalent) so that only states with actual byte transitions occupy
    bit-positions.  This typically halves the number of required bits
    compared to the raw Thompson NFA.

    Returns a dict with:

    * ``num_positions`` – total number of NFA states (bit-positions).
    * ``initial`` – Python int bitset of initially active positions.
    * ``accept`` – Python int bitset for the accept position.
    * ``trans_masks`` – list of length *num_positions*; each entry is a
      ``dict[int, int]`` mapping byte values to destination bitsets.

    *encoding*, *unicode_classes*, *syntax* and *codepoint* are as for
    :func:`compile_regex` (with *codepoint* the masks map code-point
    classes, ``"atoms"``, instead of bytes); *max_dfa_states* limits the
    DFA of each look-ahead body.
    """
    check_max_dfa_states(max_dfa_states)
    builder, start, accept = parse_to_nfa(
        pattern, flags, encoding, unicode_classes, max_dfa_states, syntax=syntax,
        codepoint=codepoint,
    )
    atoms = builder.atoms
    builder, start, accept = _resolve_lookaheads(builder, start, accept)

    if builder.has_assertions:
        nfa = _reduce_to_position_nfa_assertions(builder, start, accept)
    else:
        nfa = _reduce_to_position_nfa(builder, start, accept)

    if nfa["num_positions"] > _MAX_BITNFA_POSITIONS:
        raise SizeLimitExceeded(
            f"NFA has {nfa['num_positions']} positions "
            f"(limit: {_MAX_BITNFA_POSITIONS}); "
            "use the DFA engine for this pattern"
        )
    if atoms is not None:
        nfa["atoms"] = atoms
    return nfa
