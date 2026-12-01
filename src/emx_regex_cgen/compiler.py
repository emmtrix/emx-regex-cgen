"""Compile regex patterns to minimised DFA.

Pipeline: regex string → custom parser AST → Thompson NFA →
subset-construction DFA → Hopcroft minimisation → renumbered DFA with
explicit dead state.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import deque

from .parser import (
    ANY,
    AT,
    AT_BEGINNING,
    AT_BEGINNING_LINE,
    AT_BEGINNING_STRING,
    AT_BOUNDARY,
    AT_END,
    AT_END_LINE,
    AT_END_STRING,
    AT_NON_BOUNDARY,
    BRANCH,
    BYTE,
    CATEGORY,
    CATEGORY_DIGIT,
    CATEGORY_NOT_DIGIT,
    CATEGORY_NOT_SPACE,
    CATEGORY_NOT_WORD,
    CATEGORY_SPACE,
    CATEGORY_WORD,
    IN,
    LITERAL,
    MAX_REPEAT,
    MAXREPEAT,
    MIN_REPEAT,
    NEGATE,
    NOT_LITERAL,
    RANGE,
    SUBPATTERN,
    UNICODE_PROPERTY,
)
from .parser import (
    parse as _parse_regex,
)
from .unicode_data import resolve_property as _resolve_property

# Limit to prevent runaway DFA construction
_MAX_DFA_STATES = 10_000

# Limit for bit-parallel NFA (generated table is positions × 256 entries)
_MAX_BITNFA_POSITIONS = 256

# Limit for Thompson NFA states to prevent runaway construction
_MAX_NFA_STATES = 50_000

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


def _build_casefold_table() -> dict[str, frozenset[int]]:
    """Build a lookup: fold-key → set of code-points in the same class.

    Uses ``str.casefold()`` for single-character folds and falls back to
    ``str.lower()`` for characters with multi-character casefolds (e.g. ß).
    This matches re2's *simple* case-folding behaviour.
    """
    table: dict[str, set[int]] = {}
    for cp in range(0x110000):
        ch = chr(cp)
        cf = ch.casefold()
        if len(cf) == 1:
            table.setdefault(cf, set()).add(cp)
        else:
            # Multi-char casefold (e.g. ß→ss): use lower() as simple fold
            lc = ch.lower()
            if len(lc) == 1:
                table.setdefault(lc, set()).add(cp)
    return {k: frozenset(v) for k, v in table.items()}


_CF_TABLE: dict[str, frozenset[int]] = _build_casefold_table()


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
    ranges = _resolve_property(name)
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

# Every code point that has at least one other simple case-fold equivalent.
_CASED_CPS: list[int] = sorted(
    cp for cls in _CF_TABLE.values() if len(cls) > 1 for cp in cls
)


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


def _clip(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    return [(max(a, lo), min(b, hi)) for a, b in ivs if b >= lo and a <= hi]


def _remove_surrogates(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return _clip(ivs, 0, 0xD7FF) + _clip(ivs, 0xE000, _MAX_CP)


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


def _fold_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Close normalized *ivs* under simple case folding."""
    extra: list[tuple[int, int]] = []
    for lo, hi in ivs:
        i = bisect_left(_CASED_CPS, lo)
        while i < len(_CASED_CPS) and _CASED_CPS[i] <= hi:
            for alt in NFABuilder._case_variants(_CASED_CPS[i]):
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
    AT_END_LINE: "$m",
    AT_BOUNDARY: "b",
    AT_NON_BOUNDARY: "B",
}
_START_KINDS = frozenset({AT_BEGINNING, AT_BEGINNING_STRING, AT_BEGINNING_LINE})
_END_KINDS = frozenset({AT_END, AT_END_STRING, AT_END_LINE})


def _byte_ctx(b: int) -> int:
    if b == 10:
        return _CTX_NL
    return _CTX_WORD if b in _WORD else _CTX_OTHER


def _assertion_holds(kind: str, prev_ctx: int, next_ctx: int) -> bool:
    """Return whether assertion *kind* holds between the two contexts."""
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
    if op == SUBPATTERN:
        gid, add, delete, pattern = val
        return (SUBPATTERN, (gid, add, delete, _strip_edge_anchors(pattern, at_start, at_end)))
    return item


class NFABuilder:
    """Build a Thompson NFA from a parser AST."""

    def __init__(
        self,
        *,
        case_insensitive: bool = False,
        dot_all: bool = False,
        bytes_mode: bool = False,
    ):
        self._next: int = 0
        self.transitions: dict[tuple[int, int], set[int]] = {}
        self.epsilon: dict[int, set[int]] = {}
        # Conditional epsilons for zero-width assertions: src -> [(dst, kind)].
        self.assertion_epsilon: dict[int, list[tuple[int, str]]] = {}
        self.assertion_kinds: set[str] = set()
        self.case_insensitive = case_insensitive
        self.dot_all = dot_all
        self.bytes_mode = bytes_mode

    # -- state helpers -------------------------------------------------------

    def _new(self) -> int:
        s = self._next
        if s >= _MAX_NFA_STATES:
            raise ValueError(
                f"NFA state limit exceeded ({_MAX_NFA_STATES})"
            )
        self._next += 1
        return s

    def _tr(self, src: int, byte: int, dst: int) -> None:
        self.transitions.setdefault((src, byte), set()).add(dst)

    def _eps(self, src: int, dst: int) -> None:
        self.epsilon.setdefault(src, set()).add(dst)

    def _assertion_eps(self, src: int, dst: int, kind: str) -> None:
        self.assertion_epsilon.setdefault(src, []).append((dst, kind))
        self.assertion_kinds.add(kind)

    @property
    def has_assertions(self) -> bool:
        return bool(self.assertion_kinds)

    # -- character helpers ---------------------------------------------------

    def _add_char(self, src: int, code: int, dst: int) -> None:
        """Add transition(s) for a single character code point."""
        if self.case_insensitive:
            for alt in self._case_variants(code):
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
        if code <= 127:
            self._tr(src, code, dst)
        else:
            utf8 = chr(code).encode("utf-8")
            prev = src
            for i, b in enumerate(utf8):
                nxt = dst if i == len(utf8) - 1 else self._new()
                self._tr(prev, b, nxt)
                prev = nxt

    @staticmethod
    def _case_variants(code: int) -> frozenset[int]:
        """Return the Unicode simple-case-fold equivalence class of *code*."""
        ch = chr(code)
        cf = ch.casefold()
        if len(cf) == 1:
            return _CF_TABLE.get(cf, frozenset({code}))
        # Multi-character casefold (e.g. ß → ss): use lower() as key
        lc = ch.lower()
        if len(lc) == 1:
            return _CF_TABLE.get(lc, frozenset({code}))
        return frozenset({code})

    def _add_utf8_paths(self, src: int, dst: int) -> None:
        """Add transitions for every valid multi-byte UTF-8 sequence.

        Uses shared intermediate states for a compact NFA.
        """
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
        tails: list[int] = [dst]
        trie: dict[tuple[int, int, int], int] = {}

        def tail(k: int) -> int:
            # State that consumes exactly k continuation bytes, then is at dst.
            while len(tails) <= k:
                s = self._new()
                for b in range(0x80, 0xC0):
                    self._tr(s, b, tails[-1])
                tails.append(s)
            return tails[k]

        for lo, hi in intervals:
            for seq in _utf8_sequences(lo, hi):
                k = 0
                while k < len(seq) - 1 and seq[-1 - k] == (0x80, 0xBF):
                    k += 1
                head = seq[: len(seq) - k]
                cur = src
                for i, (blo, bhi) in enumerate(head):
                    if i == len(head) - 1:
                        nxt = tail(k)
                        for b in range(blo, bhi + 1):
                            self._tr(cur, b, nxt)
                    else:
                        key = (cur, blo, bhi)
                        nxt = trie.get(key)
                        if nxt is None:
                            nxt = self._new()
                            trie[key] = nxt
                            for b in range(blo, bhi + 1):
                                self._tr(cur, b, nxt)
                        cur = nxt


    def _char_set(self, items: list) -> set[int]:
        """Resolve an ``IN`` item list to a set of byte values.

        In UTF-8 mode only ASCII code-points (0-127) are included; non-ASCII
        code-points are handled separately via multi-byte UTF-8 paths.
        In bytes mode all byte values (0-255) are included directly.
        """
        byte_limit = 256 if self.bytes_mode else 128
        chars: set[int] = set()
        negate = False
        for op, value in items:
            if op == NEGATE:
                negate = True
            elif op == LITERAL:
                if self.case_insensitive:
                    for alt in self._case_variants(value):
                        if alt < byte_limit:
                            chars.add(alt)
                elif value < byte_limit:
                    chars.add(value)
            elif op == RANGE:
                lo, hi = value
                for c in range(lo, min(hi + 1, byte_limit)):
                    if self.case_insensitive:
                        for alt in self._case_variants(c):
                            if alt < byte_limit:
                                chars.add(alt)
                    else:
                        chars.add(c)
                # Case-insensitive (UTF-8 mode only): also find ASCII chars whose
                # non-ASCII case-fold equivalents fall within [lo, hi].
                if not self.bytes_mode and self.case_insensitive and hi >= 128:
                    non_ascii_lo = max(lo, 128)
                    for cf_key, equivalents in _CF_TABLE.items():
                        if len(cf_key) == 1 and ord(cf_key) <= 127:
                            if any(non_ascii_lo <= eq <= hi for eq in equivalents):
                                for alt in equivalents:
                                    if alt <= 127:
                                        chars.add(alt)
            elif op == CATEGORY:
                chars |= set(_category_bytes(value))
            elif op == UNICODE_PROPERTY:
                prop_name, prop_negate = value
                chars |= set(_unicode_property_bytes(prop_name, prop_negate, byte_limit))
        chars &= set(range(byte_limit))
        if negate:
            chars = set(range(byte_limit)) - chars
        return chars

    # -- fragment builders ---------------------------------------------------

    def build(self, parsed) -> tuple[int, int]:
        return self._seq(_strip_edge_anchors(list(parsed), True, True))

    def _epsilon_fragment(self) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        self._eps(s0, s1)
        return s0, s1

    def _push_runtime_flags(self, add_flags: int, del_flags: int) -> tuple[bool, bool]:
        old = (self.case_insensitive, self.dot_all)
        if add_flags & re.IGNORECASE:
            self.case_insensitive = True
        if del_flags & re.IGNORECASE:
            self.case_insensitive = False
        if add_flags & re.DOTALL:
            self.dot_all = True
        if del_flags & re.DOTALL:
            self.dot_all = False
        return old

    def _pop_runtime_flags(self, saved: tuple[bool, bool]) -> None:
        self.case_insensitive, self.dot_all = saved

    def _seq(self, items: list) -> tuple[int, int]:
        frag: tuple[int, int] | None = None
        for item in items:
            nxt = self._elem(item)
            if frag is None:
                frag = nxt
            else:
                self._eps(frag[1], nxt[0])
                frag = (frag[0], nxt[1])
        if frag is None:
            return self._epsilon_fragment()
        return frag

    def _elem(self, item) -> tuple[int, int]:
        op, val = item
        if op == LITERAL:
            return self._literal(val)
        if op == NOT_LITERAL:
            return self._not_literal(val)
        if op == ANY:
            return self._any()
        if op == BYTE:
            return self._byte()
        if op == IN:
            return self._in(val)
        if op == BRANCH:
            return self._branch(val)
        if op == SUBPATTERN:
            return self._subpat(val)
        if op in (MAX_REPEAT, MIN_REPEAT):
            return self._repeat(val)
        if op == AT:
            kind = _ASSERTION_KIND.get(val)
            if kind is None:
                raise ValueError(f"Unsupported anchor: {val}")
            s0, s1 = self._new(), self._new()
            self._assertion_eps(s0, s1, kind)
            return s0, s1
        raise ValueError(f"Unsupported regex op: {op}")

    def _literal(self, code: int) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        if not self.bytes_mode and _is_surrogate(code):
            return s0, s1
        self._add_char(s0, code, s1)
        return s0, s1

    def _not_literal(self, code: int) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        if self.bytes_mode:
            excluded: set[int] = set()
            if self.case_insensitive:
                for alt in self._case_variants(code):
                    if alt <= 255:
                        excluded.add(alt)
            elif code <= 255:
                excluded.add(code)
            for b in range(256):
                if b not in excluded:
                    self._tr(s0, b, s1)
            return s0, s1
        excluded_ascii: set[int] = set()
        excluded_nonascii: set[int] = set()
        if self.case_insensitive:
            for alt in self._case_variants(code):
                if alt <= 127:
                    excluded_ascii.add(alt)
                else:
                    excluded_nonascii.add(alt)
        else:
            if code <= 127:
                excluded_ascii.add(code)
            else:
                excluded_nonascii.add(code)
        for b in range(128):
            if b not in excluded_ascii:
                self._tr(s0, b, s1)
        # Accept multi-byte UTF-8 except excluded code-points
        if excluded_nonascii:
            excl = _set_to_intervals(excluded_nonascii)
            self._add_utf8_intervals(s0, s1, _clip(_complement(excl), 0x80, 0x10FFFF))
        else:
            self._add_utf8_paths(s0, s1)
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
                self._tr(s0, b, s1)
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
        # UTF-8 mode: resolve the whole class to code-point intervals, then
        # emit ASCII bytes directly and everything else as UTF-8 sequences.
        ivs = self._class_intervals(items)
        for lo, hi in ivs:
            if lo > 0x7F:
                break
            for b in range(lo, min(hi, 0x7F) + 1):
                self._tr(s0, b, s1)
        self._add_utf8_intervals(s0, s1, _clip(ivs, 0x80, 0x10FFFF))
        return s0, s1

    def _class_intervals(self, items: list) -> list[tuple[int, int]]:
        """Resolve a UTF-8 mode ``IN`` item list to sorted code-point intervals.

        Follows re2: with case folding, every item is folded first; negated
        items (``\\P{..}``, ``\\D``, ``\\W``, ``\\S``) and the class itself are
        complemented after folding.  Surrogates are never included.
        """
        fold = self.case_insensitive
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
                ivs = _set_to_intervals(_category_bytes(value))
            elif op == UNICODE_PROPERTY:
                prop_name, item_negate = value
                ivs = list(_resolve_property(prop_name))
            else:
                continue
            ivs = _normalize(ivs)
            if fold:
                ivs = _fold_intervals(ivs)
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

    def _subpat(self, val) -> tuple[int, int]:
        _gid, add_flags, del_flags, pattern = val
        saved = self._push_runtime_flags(add_flags, del_flags)
        try:
            return self._seq(pattern)
        finally:
            self._pop_runtime_flags(saved)

    def _repeat(self, val) -> tuple[int, int]:
        lo, hi, pattern = val
        if lo == 0 and hi == MAXREPEAT:
            return self._star(pattern)
        if lo == 1 and hi == MAXREPEAT:
            return self._plus(pattern)
        if lo == 0 and hi == 1:
            return self._opt(pattern)
        return self._bounded(pattern, lo, hi)

    def _star(self, pattern) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._eps(s0, f[0])
        self._eps(s0, s1)
        self._eps(f[1], f[0])
        self._eps(f[1], s1)
        return s0, s1

    def _plus(self, pattern) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._eps(s0, f[0])
        self._eps(f[1], f[0])
        self._eps(f[1], s1)
        return s0, s1

    def _opt(self, pattern) -> tuple[int, int]:
        s0, s1 = self._new(), self._new()
        f = self._seq(pattern)
        self._eps(s0, f[0])
        self._eps(s0, s1)
        self._eps(f[1], s1)
        return s0, s1

    def _bounded(self, pattern, lo: int, hi: int) -> tuple[int, int]:
        frags = []
        for _ in range(lo):
            frags.append(self._seq(pattern))
        if hi == MAXREPEAT:
            frags.append(self._star(pattern))
        else:
            for _ in range(hi - lo):
                frags.append(self._opt(pattern))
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
# NFA → DFA (subset construction)
# ---------------------------------------------------------------------------

def _epsilon_closure(states: set[int], eps: dict[int, set[int]]) -> frozenset[int]:
    closure = set(states)
    stack = list(states)
    while stack:
        s = stack.pop()
        for t in eps.get(s, ()):
            if t not in closure:
                closure.add(t)
                stack.append(t)
    return frozenset(closure)


def _nfa_to_dfa(
    builder: NFABuilder, start: int, accept: int
) -> dict:
    # Pre-compute per-state outgoing bytes for fast lookup
    state_bytes: dict[int, set[int]] = {}
    for (src, b) in builder.transitions:
        state_bytes.setdefault(src, set()).add(b)

    initial = _epsilon_closure({start}, builder.epsilon)

    dfa_map: dict[frozenset[int], int] = {initial: 0}
    dfa_trans: dict[tuple[int, int], int] = {}
    dfa_accept: set[int] = set()

    if accept in initial:
        dfa_accept.add(0)

    counter = 1
    queue: deque[frozenset[int]] = deque([initial])

    while queue:
        cur = queue.popleft()
        cur_id = dfa_map[cur]

        # Collect all bytes that have at least one transition from *cur*
        active_bytes: set[int] = set()
        for s in cur:
            if s in state_bytes:
                active_bytes |= state_bytes[s]

        for b in active_bytes:
            nxt_nfa: set[int] = set()
            for s in cur:
                nxt_nfa |= builder.transitions.get((s, b), set())
            if not nxt_nfa:
                continue
            nxt_closure = _epsilon_closure(nxt_nfa, builder.epsilon)
            if nxt_closure not in dfa_map:
                if counter >= _MAX_DFA_STATES:
                    raise ValueError(
                        f"DFA state limit exceeded ({_MAX_DFA_STATES})"
                    )
                dfa_map[nxt_closure] = counter
                counter += 1
                queue.append(nxt_closure)
                if accept in nxt_closure:
                    dfa_accept.add(dfa_map[nxt_closure])
            dfa_trans[(cur_id, b)] = dfa_map[nxt_closure]

    return {
        "num_states": counter,
        "initial": 0,
        "accept": dfa_accept,
        "transitions": dfa_trans,
    }


def _cond_eps_closure(
    states: frozenset[int] | set[int],
    eps: dict[int, set[int]],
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


def _nfa_to_dfa_assertions(
    builder: NFABuilder, start: int, accept: int
) -> dict:
    r"""NFA→DFA subset construction with zero-width assertions.

    Each DFA state encodes *(frozenset of NFA states, previous context)*,
    where the previous context is reduced to the classes the pattern's
    assertions can tell apart (:func:`_prev_ctx_classes`).  Assertions
    are evaluated when the next byte (or the end of input) is known.
    """
    eps = builder.epsilon
    aeps = builder.assertion_epsilon
    prev_class = _prev_ctx_classes(builder.assertion_kinds)

    state_bytes: dict[int, set[int]] = {}
    for (src, b) in builder.transitions:
        state_bytes.setdefault(src, set()).add(b)

    initial = _epsilon_closure({start}, eps)
    initial_key = (initial, prev_class[_CTX_EDGE])

    dfa_map: dict[tuple[frozenset[int], int], int] = {initial_key: 0}
    dfa_trans: dict[tuple[int, int], int] = {}
    dfa_accept: set[int] = set()

    def accepts(nfa: frozenset[int], prev: int) -> bool:
        return accept in _cond_eps_closure(nfa, eps, aeps, prev, _CTX_EDGE)

    if accepts(*initial_key):
        dfa_accept.add(0)

    counter = 1
    queue: deque[tuple[frozenset[int], int]] = deque([initial_key])

    while queue:
        cur_key = queue.popleft()
        cur_nfa, prev = cur_key
        cur_id = dfa_map[cur_key]

        expanded = {
            ctx: _cond_eps_closure(cur_nfa, eps, aeps, prev, ctx)
            for ctx in _BYTE_CTXS
        }
        active: set[int] = set()
        for closure in expanded.values():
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
                if counter >= _MAX_DFA_STATES:
                    raise ValueError(
                        f"DFA state limit exceeded ({_MAX_DFA_STATES})"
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

    # Pre-compute reverse transitions: (byte, target) -> set of sources
    reverse: dict[tuple[int, int], set[int]] = {}
    for (s, b), t in trans.items():
        reverse.setdefault((b, t), set()).add(s)

    accept_s = set(accept)
    non_accept_s = set(range(n)) - accept_s

    P: list[set[int]] = []
    if accept_s:
        P.append(accept_s)
    if non_accept_s:
        P.append(non_accept_s)

    W: list[set[int]] = [set(s) for s in P]

    while W:
        A = W.pop()
        for c in range(256):
            # X = states that transition to some state in A on byte c
            X: set[int] = set()
            for a in A:
                X |= reverse.get((c, a), set())
            if not X:
                continue

            new_P: list[set[int]] = []
            for Y in P:
                inter = Y & X
                diff = Y - X
                if inter and diff:
                    new_P.append(inter)
                    new_P.append(diff)
                    if Y in W:
                        W.remove(Y)
                        W.append(inter)
                        W.append(diff)
                    else:
                        W.append(inter if len(inter) <= len(diff) else diff)
                else:
                    new_P.append(Y)
            P = new_P

    state_map: dict[int, int] = {}
    for i, part in enumerate(P):
        for s in part:
            state_map[s] = i

    new_trans: dict[tuple[int, int], int] = {}
    new_accept: set[int] = set()
    for (s, b), t in trans.items():
        new_trans[(state_map[s], b)] = state_map[t]
    for s in accept:
        new_accept.add(state_map[s])

    return {
        "num_states": len(P),
        "initial": state_map[initial],
        "accept": new_accept,
        "transitions": new_trans,
    }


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
# Pre-processing
# ---------------------------------------------------------------------------

def _preprocess_pattern(pattern: str) -> str:
    r"""Pre-process PCRE2 / re2 pattern extensions.

    * POSIX character classes ``[:alpha:]`` etc. → equivalent ranges.
    """
    # POSIX class mapping (inside [...])
    _POSIX = {
        "[:alnum:]": "a-zA-Z0-9",
        "[:^alnum:]": "^a-zA-Z0-9",
        "[:alpha:]": "a-zA-Z",
        "[:^alpha:]": "^a-zA-Z",
        "[:ascii:]": "\\x00-\\x7f",
        "[:^ascii:]": "^\\x00-\\x7f",
        "[:blank:]": " \\t",
        "[:^blank:]": "^ \\t",
        "[:cntrl:]": "\\x00-\\x1f\\x7f",
        "[:^cntrl:]": "^\\x00-\\x1f\\x7f",
        "[:digit:]": "0-9",
        "[:^digit:]": "^0-9",
        "[:graph:]": "!-~",
        "[:^graph:]": "^!-~",
        "[:lower:]": "a-z",
        "[:^lower:]": "^a-z",
        "[:print:]": " -~",
        "[:^print:]": "^ -~",
        "[:punct:]": "!-/:-@[-`{-~",
        "[:^punct:]": "^!-/:-@[-`{-~",
        "[:space:]": " \\t\\n\\r\\f\\v",
        "[:^space:]": "^ \\t\\n\\r\\f\\v",
        "[:upper:]": "A-Z",
        "[:^upper:]": "^A-Z",
        "[:word:]": "a-zA-Z0-9_",
        "[:^word:]": "^a-zA-Z0-9_",
        "[:xdigit:]": "0-9a-fA-F",
        "[:^xdigit:]": "^0-9a-fA-F",
    }

    # Replace POSIX classes inside character classes
    for posix, replacement in _POSIX.items():
        pattern = pattern.replace(posix, replacement)

    return pattern


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _build_nfa(
    pattern: str, flags: str = "", encoding: str = "utf8"
) -> tuple[NFABuilder, int, int]:
    """Shared front-end: parse *pattern* and build a Thompson NFA."""
    if encoding not in ("utf8", "bytes"):
        raise ValueError(f"encoding must be 'utf8' or 'bytes', got {encoding!r}")
    re_flags = 0
    ci = False
    da = False
    for f in flags:
        if f == "i":
            ci = True
            re_flags |= re.IGNORECASE
        elif f == "s":
            da = True
            re_flags |= re.DOTALL
        elif f == "m":
            re_flags |= re.MULTILINE
        # Note: 'x' (verbose) is intentionally NOT mapped to re.VERBOSE.
        # re2 does not support verbose mode; the flag is a PCRE2 test
        # directive that we ignore.

    pattern = _preprocess_pattern(pattern)
    parsed = _parse_regex(pattern, re_flags)

    builder = NFABuilder(case_insensitive=ci, dot_all=da, bytes_mode=(encoding == "bytes"))
    start, accept = builder.build(parsed)
    return builder, start, accept


def compile_regex(pattern: str, flags: str = "", encoding: str = "utf8") -> dict:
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
    """
    builder, start, accept = _build_nfa(pattern, flags, encoding)

    if builder.has_assertions:
        dfa = _nfa_to_dfa_assertions(builder, start, accept)
    else:
        dfa = _nfa_to_dfa(builder, start, accept)
    dfa = _add_dead_state(dfa)
    dfa = _minimize_dfa(dfa)
    dfa = _renumber(dfa)
    return dfa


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

    # Pre-compute per-state outgoing bytes for fast lookup (same as _nfa_to_dfa)
    state_bytes: dict[int, set[int]] = {}
    for src, b in builder.transitions:
        state_bytes.setdefault(src, set()).add(b)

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

    # -- Step 5: reachability pruning using bitset arithmetic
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

    # -- Step 6: renumber if any positions were pruned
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

    state_bytes: dict[int, set[int]] = {}
    for src, b in builder.transitions:
        state_bytes.setdefault(src, set()).add(b)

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

    # -- Step 5: reachability pruning using bitset arithmetic ---------------
    #  (a) Forward reachability from initial set.
    reachable = initial_bits
    prev = 0
    while reachable != prev:
        prev = reachable
        p = reachable
        while p:
            pos = (p & -p).bit_length() - 1
            p &= p - 1
            for bits in trans_masks[pos].values():
                reachable |= bits

    #  (b) Backward reachability from accept positions.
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

    # -- Step 6: renumber if any positions were pruned ----------------------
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


def compile_nfa(pattern: str, flags: str = "", encoding: str = "utf8") -> dict:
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
    """
    builder, start, accept = _build_nfa(pattern, flags, encoding)

    if builder.has_assertions:
        nfa = _reduce_to_position_nfa_assertions(builder, start, accept)
    else:
        nfa = _reduce_to_position_nfa(builder, start, accept)

    if nfa["num_positions"] > _MAX_BITNFA_POSITIONS:
        raise ValueError(
            f"NFA has {nfa['num_positions']} positions "
            f"(limit: {_MAX_BITNFA_POSITIONS}); "
            "use the DFA engine for this pattern"
        )

    return nfa
