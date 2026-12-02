"""A DFA over code-point classes, derived from a byte DFA (``unit="codepoint"``).

The byte DFA of a UTF-8 pattern reads every multi-byte character byte by
byte.  Its *boundary states* are the states it can be in between two
characters; on code point *cp* a boundary state *s* moves to
``δ*(s, utf8(cp))``.  Code points that move every boundary state alike form
one *class*, and the code-point DFA is the boundary states with one column
per class.  Everything the byte DFA knows (assertions, look-aheads, case
folding) carries over unchanged.

The generated C decodes UTF-8 and rejects ill-formed input, so the
code-point DFA matches the same strings as the byte DFA only if the byte
DFA rejects all ill-formed UTF-8 too; :func:`codepoint_dfa` checks that
(``\\C`` breaks it) and returns ``None`` otherwise.

The class of a code point comes from a three-stage table: the code point
is split into ``top | mid | leaf`` bits, ``top`` selects a block of
``mid`` entries, that entry a block of ``leaf`` classes.  Equal blocks are
stored once.
"""

from __future__ import annotations

from typing import NamedTuple

from .c_util import uint_type

MAX_CP = 0x10FFFF
SURROGATES = (0xD800, 0xDFFF)

# States of a UTF-8 validator (RFC 3629, section 4): what the next bytes
# must be.  ``_V_START`` is a character boundary.
_V_START, _V_CONT1, _V_CONT2, _V_CONT3, _V_E0, _V_ED, _V_F0, _V_F4, _V_ERR = range(9)


def _validate(v: int, b: int) -> int:
    """The validator state after byte *b* in state *v*."""
    if v == _V_START:
        if b < 0x80:
            return _V_START
        if 0xC2 <= b <= 0xDF:
            return _V_CONT1
        if b == 0xE0:
            return _V_E0
        if b == 0xED:
            return _V_ED
        if 0xE1 <= b <= 0xEF:
            return _V_CONT2
        if b == 0xF0:
            return _V_F0
        if 0xF1 <= b <= 0xF3:
            return _V_CONT3
        if b == 0xF4:
            return _V_F4
        return _V_ERR
    lo, hi, nxt = {
        _V_CONT1: (0x80, 0xBF, _V_START),
        _V_CONT2: (0x80, 0xBF, _V_CONT1),
        _V_CONT3: (0x80, 0xBF, _V_CONT2),
        _V_E0: (0xA0, 0xBF, _V_CONT1),
        _V_ED: (0x80, 0x9F, _V_CONT1),
        _V_F0: (0x90, 0xBF, _V_CONT2),
        _V_F4: (0x80, 0x8F, _V_CONT2),
    }[v]
    return nxt if lo <= b <= hi else _V_ERR


def rejects_ill_formed_utf8(dfa: dict) -> bool:
    """Whether the byte DFA rejects every input that is not well-formed UTF-8.

    It does unless, on some input, it can still accept after a byte that
    makes the input ill-formed, or accepts in the middle of a character.
    """
    n, trans, first_accept = dfa["num_states"], dfa["transitions"], dfa["first_accept"]
    # States from which an accepting state can be reached.
    preds: list[set[int]] = [set() for _ in range(n)]
    for (s, _), t in trans.items():
        preds[t].add(s)
    live = set(range(first_accept, n))
    todo = list(live)
    while todo:
        for p in preds[todo.pop()]:
            if p not in live:
                live.add(p)
                todo.append(p)

    start = (dfa["initial"], _V_START)
    seen, todo = {start}, [start]
    while todo:
        s, v = todo.pop()
        if v == _V_ERR:
            if s in live:
                return False
            continue
        if v != _V_START and s >= first_accept:
            return False
        for b in range(256):
            nxt = (trans.get((s, b), 0), _validate(v, b))
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return True


class CodepointDFA(NamedTuple):
    """A DFA over code-point classes."""

    num_states: int
    initial: int
    first_accept: int
    num_classes: int
    # transitions[state][class]
    transitions: list[list[int]]
    # (first code point, class) of every run of equal classes, ascending;
    # a run ends where the next begins, the last at MAX_CP.
    runs: list[tuple[int, int]]

    def class_of(self) -> list[int]:
        """The class of every code point 0 .. MAX_CP."""
        out = [0] * (MAX_CP + 1)
        ends = [start for start, _ in self.runs[1:]] + [MAX_CP + 1]
        for (start, cls), end in zip(self.runs, ends):
            out[start:end] = [cls] * (end - start)
        return out


def _append(runs: list[tuple[int, int]], start: int, target: int) -> None:
    if not runs or runs[-1][1] != target:
        runs.append((start, target))


def codepoint_dfa(dfa: dict) -> CodepointDFA | None:
    """The code-point DFA of byte DFA *dfa*, or ``None`` if *dfa* accepts
    ill-formed UTF-8."""
    if not rejects_ill_formed_utf8(dfa):
        return None
    trans = dfa["transitions"]

    def step(s: int, b: int) -> int:
        return trans.get((s, b), 0)

    # suffix[(s, k)]: runs (offset, state) over the 64**k values of k
    # continuation bytes read from state s.
    suffix: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def suffix_runs(s: int, k: int) -> list[tuple[int, int]]:
        key = (s, k)
        if key not in suffix:
            runs: list[tuple[int, int]] = []
            if k == 0:
                runs.append((0, s))
            else:
                size = 64 ** (k - 1)
                for c in range(64):
                    for off, t in suffix_runs(step(s, 0x80 | c), k - 1):
                        _append(runs, c * size + off, t)
            suffix[key] = runs
        return suffix[key]

    # (lead bytes, first code point of the lead's block, continuation bytes)
    leads = [(range(0xC2, 0xE0), 0xC0, 6, 1), (range(0xE0, 0xF0), 0xE0, 12, 2),
             (range(0xF0, 0xF5), 0xF0, 18, 3)]

    def cp_runs(s: int) -> list[tuple[int, int]]:
        """(first code point, successor state) runs of boundary state s.
        Surrogates are ill-formed (the decoder rejects them); they continue
        the run before them, which keeps the classes few."""
        runs: list[tuple[int, int]] = []
        for b in range(0x80):
            _append(runs, b, step(s, b))
        for lead_range, base, shift, k in leads:
            for lead in lead_range:
                block = (lead - base) << shift
                lo = max(block, (0x80, 0x800, 0x10000)[k - 1])
                hi = min(block + (1 << shift) - 1, MAX_CP)
                for off, t in suffix_runs(step(s, lead), k):
                    cp = block + off
                    if cp > hi:
                        break
                    if SURROGATES[0] <= cp <= SURROGATES[1]:
                        continue
                    _append(runs, max(cp, lo), t)
                # A run that began before lo (overlong part) starts at lo.
        return runs

    # Boundary states, reached from the initial state on whole characters.
    by_state: dict[int, list[tuple[int, int]]] = {}
    todo = [dfa["initial"], 0]
    while todo:
        s = todo.pop()
        if s in by_state:
            continue
        by_state[s] = cp_runs(s)
        todo.extend(t for _, t in by_state[s] if t not in by_state)

    # Renumber in the byte DFA's order: the dead state stays 0, the
    # accepting states stay last.
    order = sorted(by_state)
    index = {s: i for i, s in enumerate(order)}
    first_accept = sum(s < dfa["first_accept"] for s in order)

    # Classes: sweep the run starts of all states; a class is a column of
    # successor states.
    starts = sorted({start for runs in by_state.values() for start, _ in runs})
    pos = {s: 0 for s in order}
    sig_class: dict[tuple[int, ...], int] = {}
    columns: list[tuple[int, ...]] = []
    runs: list[tuple[int, int]] = []
    for start in starts:
        sig = []
        for s in order:
            rs = by_state[s]
            i = pos[s]
            while i + 1 < len(rs) and rs[i + 1][0] <= start:
                i += 1
            pos[s] = i
            sig.append(index[rs[i][1]])
        sig_t = tuple(sig)
        if sig_t not in sig_class:
            sig_class[sig_t] = len(columns)
            columns.append(sig_t)
        _append(runs, start, sig_class[sig_t])

    transitions = [[col[i] for col in columns] for i in range(len(order))]
    return CodepointDFA(
        num_states=len(order),
        initial=index[dfa["initial"]],
        first_accept=first_accept,
        num_classes=len(columns),
        transitions=transitions,
        runs=runs,
    )


class ClassMap(NamedTuple):
    """The code point → class table.

    Code points from *limit* (at least 128) on all have class *default*.
    Below it the class is looked up in ``len(bits) + 1`` stages: *tables*
    runs from the top stage to the leaf classes, ``bits[i]`` is the number
    of code-point bits that index into a block of ``tables[i + 1]``.  The
    first leaf block holds the classes of the lowest code points, so ASCII
    reads the leaf table directly unless its blocks are shorter than 128;
    then *ascii* holds the ASCII classes.  If all of ASCII has one class,
    *ascii_class* is that class and no table is read for ASCII.
    """

    limit: int
    default: int
    bits: tuple[int, ...]
    tables: list[list[int]]
    ascii: list[int] | None
    ascii_class: int | None
    nbytes: int


def _blocks(values: list[int], size: int) -> tuple[list[int], list[int]]:
    """Split *values* into blocks of *size* (the last one padded with its
    last value); return the block number of every block and the distinct
    blocks concatenated, block 0 first."""
    values = values + [values[-1]] * (-len(values) % size)
    index: dict[tuple[int, ...], int] = {}
    refs: list[int] = []
    data: list[int] = []
    for i in range(0, len(values), size):
        block = tuple(values[i:i + size])
        if block not in index:
            index[block] = len(index)
            data.extend(block)
        refs.append(index[block])
    return refs, data


def _width(max_val: int) -> int:
    return uint_type(max_val)[1] // 8


def class_map(cdfa: CodepointDFA) -> ClassMap:
    """The smallest table for the classes of *cdfa*: direct, two or three
    stages."""
    limit, default = cdfa.runs[-1]
    limit = max(limit, 128)
    classes = cdfa.class_of()[:limit]
    class_w = _width(cdfa.num_classes - 1)
    ascii_class = classes[0] if len(set(classes[:128])) == 1 else None
    best = ClassMap(limit, default, (), [classes], None, ascii_class, limit * class_w)
    for leaf_bits in range(1, 12):
        if 1 << leaf_bits >= limit:
            break
        leaf_refs, leaf = _blocks(classes, 1 << leaf_bits)
        ascii_ = classes[:128] if leaf_bits < 7 and ascii_class is None else None
        leaf_cost = (len(leaf) + (128 if ascii_ else 0)) * class_w
        ref_w = _width((len(leaf) >> leaf_bits) - 1)
        nbytes = len(leaf_refs) * ref_w + leaf_cost
        if nbytes < best.nbytes:
            best = ClassMap(
                limit, default, (leaf_bits,), [leaf_refs, leaf], ascii_, ascii_class, nbytes
            )
        for mid_bits in range(1, 12):
            if 1 << mid_bits >= len(leaf_refs):
                break
            top, mid = _blocks(leaf_refs, 1 << mid_bits)
            nbytes = len(top) * _width((len(mid) >> mid_bits) - 1) + len(mid) * ref_w + leaf_cost
            if nbytes < best.nbytes:
                best = ClassMap(
                    limit, default, (mid_bits, leaf_bits), [top, mid, leaf], ascii_,
                    ascii_class, nbytes,
                )
    if limit == 128 and ascii_class is not None:
        # One class for all code points: no table at all.
        best = ClassMap(limit, default, (), [], None, ascii_class, 0)
    return best
