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

from typing import TYPE_CHECKING, NamedTuple

from .c_util import uint_type

if TYPE_CHECKING:
    from .compiler import _Lookahead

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


def scan_rejects_ill_formed_utf8(sdfa: dict) -> bool:
    """Whether scan DFA *sdfa* treats every ill-formed character as byte
    0xFF does, as the code-point unit reads it (``fail_back``).

    From each boundary state it follows every ill-formed character up to
    the byte that breaks it (or the end of the input, or a dead or
    terminal state of the byte DFA, after which a well-formed character
    could not follow either): the match the byte DFA then has seen in the
    character must end where 0xFF puts it, and after the breaking byte the
    byte DFA must be dead or terminal (nothing reads the byte, as ``\\C``
    does).
    """
    trans, first_terminal = sdfa["transitions"], sdfa["first_terminal"]
    match_back, eoi_back = sdfa["match_back"], sdfa["eoi_back"]

    def end(j: int, back: int, prev: int | None) -> int | None:
        """The end of the last match, relative to the start of the
        character, after an event *back* at its *j*-th byte."""
        return j - back if back else prev

    # Boundary states: the start states and the successors of check states
    # (a check state reads no byte).
    boundary = set(sdfa["initial"])
    for _, targets in sdfa.get("checks", {}).values():
        boundary.update(targets)
    todo_b = list(boundary)
    # Partial characters (state, validator, last match end, bytes read,
    # 0xFF's match end); equal ones from different boundary states are
    # followed once.
    seen: set[tuple] = set()
    todo: list[tuple] = []
    while todo_b or todo:
        if todo_b:
            s0 = todo_b.pop()
            want = end(1, match_back[trans.get((s0, 0xFF), 0)], None)
            items = [(s0, _V_START, None, 0, want)]
        else:
            items = [todo.pop()]
        for s, v, last, j, want in items:
            for b in range(256):
                t, w = trans.get((s, b), 0), _validate(v, b)
                got = end(j + 1, match_back[t], last)
                if w == _V_START:
                    if t and t not in boundary:
                        boundary.add(t)
                        todo_b.append(t)
                    continue
                if w == _V_ERR:
                    if got != want or 0 < t < first_terminal:
                        return False
                    continue
                # In the middle of a character: the byte DFA stops here
                # (dead or terminal), or the input ends, or it goes on.
                if not t or t >= first_terminal:
                    if got != want:
                        return False
                    continue
                if end(j + 2, eoi_back[t], got) != want:
                    return False
                key = (t, w, got, j + 1, want)
                if key not in seen:
                    seen.add(key)
                    todo.append(key)
    return True


def _class_of(runs: list[tuple[int, int]], limit: int = MAX_CP + 1) -> list[int]:
    """The class of every code point below *limit*."""
    out = [0] * limit
    ends = [start for start, _ in runs[1:]] + [MAX_CP + 1]
    for (start, cls), end in zip(runs, ends):
        if start >= limit:
            break
        end = min(end, limit)
        out[start:end] = [cls] * (end - start)
    return out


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
        return _class_of(self.runs)


class CodepointScanDFA(NamedTuple):
    """A scan DFA (:func:`~.scan.compile_scan`) over code-point classes.

    The fields are those of the byte scan DFA, but *match_back* counts
    from the start of the character that led to the state: the match ends
    ``match_back - 1`` bytes before it.  *fail_back* is the *match_back* of
    the state an ill-formed character leads to: it reads as byte 0xFF,
    which no character contains (the match attempt ends there)."""

    num_states: int
    initial: list[int]
    first_terminal: int
    num_classes: int
    transitions: list[list[int]]
    runs: list[tuple[int, int]]
    match_back: list[int]
    eoi_back: list[int]
    fail_back: list[int]
    # The check states and look-aheads of the byte scan DFA (compile_scan).
    checks: dict[int, tuple[tuple[int, ...], list[int]]] | None = None
    lookaheads: list[_Lookahead] | None = None
    # The look-aheads (?=C) of the classes Oniguruma's look-behinds and \b
    # test, which classify the character before the start (compile_scan).
    prev_classes: list[_Lookahead] | None = None
    # Oniguruma's \G: initial holds a second block for the search's start.
    search_start: bool = False
    # The look-aheads read classes (num_classes + 1 columns, the last one
    # for an ill-formed character) instead of bytes: atoms_codepoint_scan_dfa.
    class_lookaheads: bool = False

    def class_of(self) -> list[int]:
        """The class of every code point 0 .. MAX_CP."""
        return _class_of(self.runs)


def _append(runs: list, start: int, target) -> None:
    if not runs or runs[-1][1] != target:
        runs.append((start, target))


# (lead bytes, first code point of the lead's block, code-point bits below
# the lead, continuation bytes)
_LEADS = [(range(0xC2, 0xE0), 0xC0, 6, 1), (range(0xE0, 0xF0), 0xE0, 12, 2),
          (range(0xF0, 0xF5), 0xF0, 18, 3)]


def _char_dfa(
    trans: dict, roots: list[int], match_back: list[int] | None = None
) -> tuple[list[tuple[int, int]], list[list[int]], list[tuple[int, int]]]:
    """The byte DFA *trans* read a character at a time, from *roots*.

    A state is a pair ``(s, back)``: the byte DFA is in boundary state *s*,
    and *back* is 0 or, for a scan DFA (*match_back* given), the last match
    event among the bytes of the character just read (a look-ahead can
    confirm a match in the middle of a character): the match ends
    ``back - 1`` bytes before the start of the character.  Counting from
    the start, not the end, keeps one state for characters of any length.
    Returns the states in ascending order, ``transitions[state][class]`` and
    the class runs.
    """

    def step(s: int, b: int) -> int:
        return trans.get((s, b), 0)

    def event(t: int, after: int) -> int:
        """The event of entering *t* with *after* bytes of the character
        still to read."""
        return after + match_back[t] if match_back and match_back[t] else 0

    def back(ev: int, k: int) -> int:
        """Event *ev* (counted from the end) of a k + 1 byte character,
        counted from its start."""
        if not ev:
            return 0
        if ev <= k:
            # Only \C ends a match inside a character, and
            # scan_rejects_ill_formed_utf8 excludes it.
            raise ValueError("a match ends inside a character")
        return ev - k

    # suffix[(s, k)]: runs (offset, (state, event)) over the 64**k values of
    # k continuation bytes read from state s; the event counts back from
    # the end of the k bytes.
    suffix: dict[tuple[int, int], list] = {}

    def suffix_runs(s: int, k: int) -> list:
        key = (s, k)
        if key not in suffix:
            runs: list = []
            if k == 0:
                runs.append((0, (s, 0)))
            else:
                size = 64 ** (k - 1)
                for c in range(64):
                    t1 = step(s, 0x80 | c)
                    ev = event(t1, k - 1)
                    for off, (t, back) in suffix_runs(t1, k - 1):
                        _append(runs, c * size + off, (t, back or ev))
            suffix[key] = runs
        return suffix[key]

    runs_of: dict[int, list] = {}

    def cp_runs(s: int) -> list:
        """(first code point, successor) runs of boundary state s.
        Surrogates are ill-formed (the decoder rejects them); they continue
        the run before them, which keeps the classes few."""
        if s in runs_of:
            return runs_of[s]
        runs: list = []
        for b in range(0x80):
            t = step(s, b)
            _append(runs, b, (t, event(t, 0)))

        for lead_range, base, shift, k in _LEADS:
            for lead in lead_range:
                block = (lead - base) << shift
                lo = max(block, (0x80, 0x800, 0x10000)[k - 1])
                hi = min(block + (1 << shift) - 1, MAX_CP)
                t0 = step(s, lead)
                ev = event(t0, k)
                for off, (t, ev_rest) in suffix_runs(t0, k):
                    cp = block + off
                    if cp > hi:
                        break
                    if SURROGATES[0] <= cp <= SURROGATES[1]:
                        continue
                    # A run that began before lo (overlong part) starts at lo.
                    _append(runs, max(cp, lo), (t, back(ev_rest or ev, k)))
        runs_of[s] = runs
        return runs

    # States reached from the roots on whole characters.
    seen: set[tuple[int, int]] = set()
    todo = [(r, 0) for r in roots]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo.extend(t for _, t in cp_runs(key[0]) if t not in seen)
    order = sorted(seen)
    index = {key: i for i, key in enumerate(order)}

    # Classes: sweep the run starts of all states; a class is a column of
    # successor states.
    starts = sorted({start for s, _ in order for start, _ in cp_runs(s)})
    pos = {s: 0 for s, _ in order}
    sig_class: dict[tuple[int, ...], int] = {}
    columns: list[tuple[int, ...]] = []
    runs: list[tuple[int, int]] = []
    for start in starts:
        sig = []
        for s, _ in order:
            rs = cp_runs(s)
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
    return order, transitions, runs


def codepoint_dfa(dfa: dict) -> CodepointDFA | None:
    """The code-point DFA of byte DFA *dfa*, or ``None`` if *dfa* accepts
    ill-formed UTF-8."""
    if not rejects_ill_formed_utf8(dfa):
        return None
    # Sorted like the byte DFA: the dead state stays 0, the accepting
    # states stay last.
    order, transitions, runs = _char_dfa(dfa["transitions"], [dfa["initial"], 0])
    return CodepointDFA(
        num_states=len(order),
        initial=order.index((dfa["initial"], 0)),
        first_accept=sum(s < dfa["first_accept"] for s, _ in order),
        num_classes=len(transitions[0]),
        transitions=transitions,
        runs=runs,
    )


def codepoint_scan_dfa(sdfa: dict) -> CodepointScanDFA | None:
    """The code-point DFA of scan DFA *sdfa*, or ``None`` if *sdfa* reads
    bytes that make the input ill-formed (``\\C``).

    It reports the same matches: the match a state reports ends
    ``match_back - 1`` bytes before the start of the character that led to
    it (the byte DFA: ``match_back`` bytes before the position after the
    byte).  On ill-formed UTF-8, the byte DFA's threads all die at the
    byte that breaks the character, and its pending look-aheads are
    decided as by any byte that starts no character; *fail_back* reads
    byte 0xFF for it.
    """
    from .scan import _minimize

    if not scan_rejects_ill_formed_utf8(sdfa):
        return None
    checks = sdfa.get("checks", {})
    roots = {*sdfa["initial"], 0, *(t for _, targets in checks.values() for t in targets)}
    order, transitions, runs = _char_dfa(sdfa["transitions"], sorted(roots), sdfa["match_back"])
    index = {key: i for i, key in enumerate(order)}
    mdfa = _minimize({
        "num_states": len(order),
        "initial": [index[(s, 0)] for s in sdfa["initial"]],
        "transitions": {
            (s, c): t for s, row in enumerate(transitions) for c, t in enumerate(row)
        },
        "match_back": [back for _, back in order],
        "eoi_back": [sdfa["eoi_back"][s] for s, _ in order],
        "fail_back": [
            sdfa["match_back"][sdfa["transitions"].get((s, 0xFF), 0)] for s, _ in order
        ],
        "checks": {
            i: (checks[s][0], [index[(t, 0)] for t in checks[s][1]])
            for i, (s, _) in enumerate(order)
            if s in checks
        },
    })
    # Merged states can make classes equal: merge them too.
    n = mdfa["num_states"]
    old_columns = [
        tuple(mdfa["transitions"].get((s, c), 0) for s in range(n))
        for c in range(len(transitions[0]))
    ]
    new_class: dict[tuple[int, ...], int] = {}
    for col in old_columns:
        new_class.setdefault(col, len(new_class))
    merged: list[tuple[int, int]] = []
    for start, cls in runs:
        _append(merged, start, new_class[old_columns[cls]])
    columns = list(new_class)
    return CodepointScanDFA(
        num_states=n,
        initial=mdfa["initial"],
        first_terminal=mdfa["first_terminal"],
        num_classes=len(columns),
        transitions=[[col[s] for col in columns] for s in range(n)],
        runs=merged,
        match_back=mdfa["match_back"],
        eoi_back=mdfa["eoi_back"],
        fail_back=mdfa["fail_back"],
        checks=mdfa["checks"],
        lookaheads=sdfa.get("lookaheads", []),
        prev_classes=sdfa.get("prev_classes"),
        search_start=sdfa.get("search_start", False),
    )


def _merge_columns(
    n: int, trans: dict, symbols: list[int], more: tuple[dict, ...] = ()
) -> tuple[dict[int, int], list[tuple[int, ...]]]:
    """The class of each of *symbols*: those with equal columns of *trans*
    (and of the transitions *more*) share one.  Also the column of every
    class in *trans*."""
    states = [sorted({s for s, _ in t}) for t in more]
    index: dict[tuple, int] = {}
    columns: list[tuple[int, ...]] = []
    class_of: dict[int, int] = {}
    for sym in symbols:
        col = tuple(trans.get((s, sym), 0) for s in range(n))
        key = (col, *(tuple(t.get((s, sym), 0) for s in st) for t, st in zip(more, states)))
        if key not in index:
            index[key] = len(columns)
            columns.append(col)
        class_of[sym] = index[key]
    return class_of, columns


def _relabel(runs: list[tuple[int, int]], class_of: dict[int, int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, sym in runs:
        _append(out, start, class_of[sym])
    return out


def atoms_codepoint_dfa(dfa: dict) -> CodepointDFA:
    """The code-point DFA of a DFA over code-point classes
    (``compile_regex(..., codepoint=True)``): the same states, a class per
    column of the atoms' transitions."""
    n, trans = dfa["num_states"], dfa["transitions"]
    runs = dfa["atoms"].runs()
    class_of, columns = _merge_columns(n, trans, sorted({sym for _, sym in runs}))
    return CodepointDFA(
        num_states=n,
        initial=dfa["initial"],
        first_accept=dfa["first_accept"],
        num_classes=len(columns),
        transitions=[[col[s] for col in columns] for s in range(n)],
        runs=_relabel(runs, class_of),
    )


def atoms_codepoint_scan_dfa(sdfa: dict) -> CodepointScanDFA:
    """The code-point scan DFA of a scan DFA over code-point classes
    (``compile_scan(..., codepoint=True)``): the same states.

    Its symbol 0xFF is an ill-formed character (*fail_back*).  Checked
    look-aheads read the same classes, and class ``num_classes`` for an
    ill-formed character.  Atoms whose columns are equal (in the DFA and
    in the look-aheads) share a class.
    """
    from .compiler import _ILL_FORMED

    n, trans = sdfa["num_states"], sdfa["transitions"]
    runs = sdfa["atoms"].runs()
    symbols = sorted({sym for _, sym in runs})
    checks = sdfa.get("checks") or {}
    lookaheads = sdfa.get("lookaheads") or []
    if not checks:
        lookaheads = []
    class_of, columns = _merge_columns(
        n, trans, symbols, tuple(la.transitions for la in lookaheads)
    )
    if lookaheads:
        class_of_la = {**class_of, _ILL_FORMED: len(columns)}
        lookaheads = [
            la._replace(transitions={
                (st, class_of_la[sym]): t
                for (st, sym), t in la.transitions.items()
                if sym in class_of_la
            })
            for la in lookaheads
        ]
    match_back = sdfa["match_back"]
    return CodepointScanDFA(
        num_states=n,
        initial=sdfa["initial"],
        first_terminal=sdfa["first_terminal"],
        num_classes=len(columns),
        transitions=[[col[s] for col in columns] for s in range(n)],
        runs=_relabel(runs, class_of),
        match_back=match_back,
        eoi_back=sdfa["eoi_back"],
        fail_back=[match_back[trans.get((s, _ILL_FORMED), 0)] for s in range(n)],
        checks=checks,
        lookaheads=lookaheads,
        search_start=sdfa.get("search_start", False),
        class_lookaheads=bool(checks),
    )


class ClassRuns(NamedTuple):
    """The code-point classes of a bit-parallel NFA over classes:
    ``(first code point, class)`` runs, as :attr:`CodepointDFA.runs`."""

    num_classes: int
    runs: list[tuple[int, int]]


def atoms_bitnfa(nfa: dict) -> dict:
    """The bit-parallel NFA of *nfa* over code-point classes
    (``compile_nfa(..., codepoint=True)``): the same positions, atoms with
    equal masks at every position share a class.  ``"trans_masks"`` maps
    classes, ``"classes"`` is the :class:`ClassRuns`, ``"cmap"`` its
    :func:`class_map`; an ill-formed
    character (symbol 0xFF) has no class, it never matches."""
    runs = nfa["atoms"].runs()
    masks = nfa["trans_masks"]
    positions = [p for p, m in enumerate(masks) if m]
    index: dict[tuple[int, ...], int] = {}
    class_of: dict[int, int] = {}
    for sym in sorted({sym for _, sym in runs}):
        key = tuple(masks[p].get(sym, 0) for p in positions)
        class_of[sym] = index.setdefault(key, len(index))
    out = {k: v for k, v in nfa.items() if k != "atoms"}
    out["trans_masks"] = [
        {class_of[sym]: v for sym, v in m.items() if v and sym in class_of} for m in masks
    ]
    out["classes"] = ClassRuns(len(index), _relabel(runs, class_of))
    out["cmap"] = class_map(out["classes"])
    return out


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


def _leaf_blocks(
    runs: list[tuple[int, int]], classes: list[int], size: int
) -> tuple[list[int], list[int]]:
    """:func:`_blocks` of *classes* (the classes below some limit, from
    *runs*), but a block inside one run costs one step for the whole run."""
    n = len(classes)
    padded = n + (-n % size)
    index: dict[tuple[int, ...], int] = {}
    refs: list[int] = []
    data: list[int] = []
    starts = [start for start, _ in runs if start < n]
    ends = starts[1:] + [padded]  # the padding repeats the last class
    r = 0
    i = 0
    while i < padded:
        while ends[r] <= i:
            r += 1
        whole = (ends[r] - i) // size
        if whole:
            block = (classes[i],) * size
            k = whole
        else:
            block = tuple(classes[i:i + size])
            if len(block) < size:
                block += (classes[-1],) * (size - len(block))
            k = 1
        ref = index.get(block)
        if ref is None:
            ref = index[block] = len(index)
            data.extend(block)
        refs.extend([ref] * k)
        i += k * size
    return refs, data


def _width(max_val: int) -> int:
    return uint_type(max_val)[1] // 8


def class_map(cdfa: CodepointDFA | CodepointScanDFA | ClassRuns) -> ClassMap:
    """The smallest table for the classes of *cdfa*: direct, two or three
    stages."""
    limit, default = cdfa.runs[-1]
    limit = max(limit, 128)
    classes = _class_of(cdfa.runs, limit)
    class_w = _width(cdfa.num_classes - 1)
    ascii_class = classes[0] if len(set(classes[:128])) == 1 else None
    best = ClassMap(limit, default, (), [classes], None, ascii_class, limit * class_w)
    for leaf_bits in range(1, 12):
        if 1 << leaf_bits >= limit:
            break
        leaf_refs, leaf = _leaf_blocks(cdfa.runs, classes, 1 << leaf_bits)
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
