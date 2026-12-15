"""Leftmost-first scan DFA: the match a backtracking engine reports.

A full-match DFA only answers whether the whole input is in the language.
Searching text the way Oniguruma (Hugging Face tokenizers), PCRE or
Python ``re`` do needs more: of all matches that start at a position, the
one a backtracking search finds first -- the first alternative that
succeeds, greedy repeats as long and lazy repeats as short as the rest of
the pattern allows.

The construction follows RE2's leftmost-first DFA.  A DFA state is an
*ordered* list of NFA threads, highest priority first; the order comes
from the order of the NFA's epsilons (:class:`~.compiler.NFABuilder`
records them preferred-first).  When a thread reaches the accepting state,
every thread after it has lower priority and is dropped; the threads
before it may still find a better match later, which then replaces it.
So, running from a start position, the last match a state reports is the
leftmost-first one.

Look-aheads make a thread that reached the end of the pattern only a
*tentative* match: it keeps the pending checks and is confirmed (or
dropped) when they are decided, some bytes after the match ended.  The
state records how many bytes back the confirmed match ended.

A look-ahead that may stay undecided for longer than ``MAX_SCAN_DELAY``
bytes (``\\d{1,3}(?=(?:\\d{3})*(?!\\d))``: up to the end of a run of
digits) cannot be tracked that way, nor one whose tracking exceeds the
state limit.  Then the DFA is built again with
*checked* look-aheads: a state whose closure enters look-aheads is a
*check state*, which reads no byte.  The search evaluates the look-aheads
at the current position (running each one's DFA over the input that
follows, as a backtracking engine does) and goes on in the successor for
the results.  A match is then never tentative, but a check can read up
to the end of the input: a search costs O(n**3) in the worst case.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from .compiler import (
    _BYTE_CTXS,
    _CTX_EDGE,
    _CTX_OTHER,
    MAX_DFA_STATES,
    DFAStateLimitExceeded,
    _advance_pending,
    _assertion_holds,
    _byte_ctx,
    _prev_ctx_classes,
    _state_bytes,
    check_max_dfa_states,
    parse_to_nfa,
)
from .minimize import _refine_partition

# How far behind the input a tentative match may end before its
# look-aheads are decided (keeps the labels in uint8_t).
MAX_SCAN_DELAY = 254

# Look-aheads one check state may evaluate (it has 2**n successors).
MAX_CHECKS = 6

# Items of a DFA state.  The kernel (the part that identifies a state)
# holds ``(_THREAD, q, pending)`` for NFA state *q* entered on the last
# byte, before its epsilon closure, and ``(_TENTATIVE, d, pending)`` for a
# match that ended *d* bytes ago and waits for its look-aheads.  *pending*
# is a frozenset of (look-ahead index, look-ahead DFA state).
_THREAD = 0
_TENTATIVE = 1
_MATCH = (2,)  # closure item: a confirmed match at the current position


def compile_scan(
    pattern: str,
    flags: str = "",
    encoding: str = "utf8",
    *,
    unicode_classes: bool = False,
    max_dfa_states: int = MAX_DFA_STATES,
    syntax: str = "re2",
    pcre_options: Iterable[str] = (),
    codepoint: bool = False,
) -> dict:
    """Compile *pattern* to a minimised leftmost-first scan DFA.

    Run from a start position *p*, the DFA reports the end of the match a
    backtracking engine finds at *p*.  Returns a dict with

    ``num_states``
        State 0 is the dead state: no match can be found any more.
    ``initial``
        The start state by the byte before *p*: a list indexed by that
        byte, or 256 for *p* = 0.  With ``prev_classes``, the start after
        a non-ASCII character depends on its classes: entry 257 + *m* for
        the class mask *m* (bit *i*: look-ahead ``prev_classes[i]`` holds
        at the character's first byte).
    ``transitions``
        ``{(state, byte): state}``, missing pairs go to the dead state.
    ``match_back``
        Per state: 0, or *k* when the state is entered at position *i*
        and the match ending at *i* - *k* is now the best one.
    ``eoi_back``
        Per state: 0, or *k* when, at the end of the input (position *n*),
        the match ending at *n* + 1 - *k* is the best one.
    ``first_terminal``
        States from here on (up to ``num_states``) are *terminal*: only
        the dead state follows and ``eoi_back`` is 0, so the search can
        stop as soon as one is entered.
    ``checks``
        ``{state: (look-aheads, successors)}`` of the check states, which
        are states 1 .. ``len(checks)``: the look-ahead indices to evaluate
        at the current position and the successor for every combination
        of results (bit *j* of its index: look-ahead *j* holds).  Empty
        unless a look-ahead cannot be decided within ``MAX_SCAN_DELAY``.
    ``lookaheads``
        The look-aheads (:class:`~.compiler._Lookahead`) the checks name.
    ``search_start``
        Only with Oniguruma's ``\\G``: ``initial`` holds a second block of
        start states, of the same layout, for the first position the
        search tries, where ``\\G`` holds.
    ``prev_classes``
        Only with Oniguruma's look-behinds or ``\\b``: the look-aheads
        ``(?=C)`` of the classes *C* they test.

    ``atoms``
        Only with *codepoint*: the code-point classes
        (:class:`~.compiler._Atoms`) the DFA reads instead of bytes, symbol
        0xFF an ill-formed character.  A delay then counts characters,
        which ``match_back`` cannot express: a look-ahead is checked
        unless every match is decided by the character after it.

    Anchors are evaluated against the whole input (``^`` holds at *p*
    only when *p* = 0).  Options are those of
    :func:`~.compiler.compile_regex`.
    """
    check_max_dfa_states(max_dfa_states)
    builder, start, accept = parse_to_nfa(
        pattern,
        flags,
        encoding,
        unicode_classes,
        max_dfa_states,
        full_match=False,
        syntax=syntax,
        pcre_options=pcre_options,
        codepoint=codepoint,
    )
    try:
        dfa = _ScanBuilder(builder, start, accept, max_dfa_states).build()
        if codepoint and max(dfa["match_back"] + dfa["eoi_back"]) > 1:
            raise ValueError("scan: a match decided characters after its end")
        las = []
    except ValueError:  # a look-ahead undecided too long, or too many states
        if not builder.lookaheads:
            raise
        dfa = _ScanBuilder(builder, start, accept, max_dfa_states, checked=True).build()
        las = builder.lookaheads
    out = {**_minimize(dfa), "lookaheads": las}
    if builder.g_starts:
        out["search_start"] = True
    if builder.tag_starts:
        out["prev_classes"] = [builder.lookaheads[i] for i in builder.class_lookaheads]
    if codepoint:
        out["atoms"] = builder.atoms
    return out


class _ScanBuilder:
    def __init__(
        self, builder, start: int, accept: int, max_states: int, checked: bool = False
    ) -> None:
        self.nfa = builder
        self.checked = checked
        self._reach: dict[int, frozenset[int]] = {}
        self.start = start
        self.accept = accept
        self.max_states = max_states
        self.las = builder.lookaheads
        self.prev_class = _prev_ctx_classes(builder.assertion_kinds)
        self.state_bytes = {q: sorted(bs) for q, bs in _state_bytes(builder).items()}
        # Bytes whose context the closure depends on, grouped by context.
        if builder.has_assertions:
            self.groups = [
                (ctx, [b for b in range(256) if _byte_ctx(b) == ctx]) for ctx in _BYTE_CTXS
            ]
        else:
            self.groups = [(_CTX_EDGE, list(range(256)))]  # context unused
        # Look-ahead decided on entry: True / False, None when pending.
        self.la_entry = [la.entry() for la in self.las]

    # -- closure ---------------------------------------------------------

    def closure(self, kernel: tuple, prev: int, nxt: int, results: tuple = ()) -> list:
        """Follow the epsilons of *kernel* in priority order.

        Returns the threads that wait for a byte (``_THREAD``), tentative
        matches, and ``_MATCH`` for a confirmed match; nothing after
        ``_MATCH`` can matter, so the list ends there.  Assertions are
        evaluated between contexts *prev* and *nxt*; with checked
        look-aheads, *results* holds ``(index, holds)`` of each.
        """
        holds = dict(results)
        nfa = self.nfa
        out: list = []
        seen: set = set()
        seen_threads: set = set()
        seen_tentative: set = set()
        for item in kernel:
            if item[0] == _TENTATIVE:
                if item[2] not in seen_tentative:
                    seen_tentative.add(item[2])
                    out.append(item)
                continue
            # Depth-first, preferred epsilon first (a backtracking search's
            # order); a node reached again has lower priority and adds
            # nothing.  A node carries the loops whose current iteration
            # started at this position: ending such an iteration leaves
            # the loop, as in a backtracking engine.
            stack = [(item[1], item[2], frozenset())]
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                q, pending, empty = node
                if q == self.accept:
                    if not pending:
                        out.append(_MATCH)
                        return out
                    # Equal checks share their fate: keep the first.
                    if pending not in seen_tentative:
                        seen_tentative.add(pending)
                        out.append((_TENTATIVE, 0, pending))
                    continue
                if q in self.state_bytes:
                    thread = (_THREAD, q, pending)
                    if thread not in seen_threads:
                        seen_threads.add(thread)
                        out.append(thread)
                    if self.only_reads(q):
                        continue
                end = nfa.loop_ends.get(q)
                if end is not None and end[0] in empty:  # empty iteration
                    stack.append((end[1], pending, empty - {end[0]}))
                    continue
                succ = []
                for t in nfa.epsilon.get(q, ()):
                    loop = nfa.loop_entries.get((q, t))
                    succ.append((t, pending, empty if loop is None else empty | {loop}))
                for t, kind in nfa.assertion_epsilon.get(q, ()):
                    if _assertion_holds(kind, prev, nxt):
                        succ.append((t, pending, empty))
                for t, idx in nfa.lookahead_epsilon.get(q, ()):
                    if self.checked:
                        if holds[idx]:
                            succ.append((t, pending, empty))
                        continue
                    entry = self.la_entry[idx]
                    if entry is None:
                        succ.append((t, pending | {(idx, self.las[idx].initial)}, empty))
                    elif entry:
                        succ.append((t, pending, empty))
                stack.extend(reversed(succ))
        return out

    def only_reads(self, q: int) -> bool:
        """Whether NFA state *q* waits for a byte and has no epsilons; a
        state with both (inside ``\\X``) reads first, the longer cluster,
        then follows its epsilons."""
        nfa = self.nfa
        return q in self.state_bytes and not (
            q in nfa.epsilon or q in nfa.assertion_epsilon or q in nfa.lookahead_epsilon
        )

    def checks(self, kernel: tuple) -> tuple[int, ...]:
        """The checked look-aheads the closure of *kernel* may enter."""
        if not self.checked:
            return ()
        out: set[int] = set()
        for item in kernel:
            out |= self.reach(item[1])
        return tuple(sorted(out))

    def reach(self, q: int) -> frozenset[int]:
        """The look-aheads on the epsilon paths from NFA state *q* up to
        the states that wait for a byte (assertions taken as holding)."""
        if q not in self._reach:
            nfa = self.nfa
            out: set[int] = set()
            seen = {q}
            stack = [q]
            while stack:
                r = stack.pop()
                if self.only_reads(r):
                    continue
                nxt = list(nfa.epsilon.get(r, ()))
                nxt += [t for t, _ in nfa.assertion_epsilon.get(r, ())]
                for t, idx in nfa.lookahead_epsilon.get(r, ()):
                    out.add(idx)
                    nxt.append(t)
                if r in nfa.loop_ends:
                    nxt.append(nfa.loop_ends[r][1])
                for t in nxt:
                    if t not in seen:
                        seen.add(t)
                        stack.append(t)
            self._reach[q] = frozenset(out)
        return self._reach[q]

    def eoi_back(self, kernel: tuple, prev: int, results: tuple = ()) -> int:
        """The ``eoi_back`` label: the best match at the end of the input,
        where a pending check holds when R matches there."""
        for item in self.closure(kernel, prev, _CTX_EDGE, results):
            if item is _MATCH:
                return 1
            if item[0] == _TENTATIVE and all(self.las[i].at_end(st) for i, st in item[2]):
                return item[1] + 1
        return 0

    # -- one step --------------------------------------------------------

    def successors(self, kernel: tuple, prev: int, results: tuple = ()):
        """Yield ``(byte, key)`` for every byte that leads to a live state."""
        las = self.las
        nfa_trans = self.nfa.transitions
        for ctx, group in self.groups:
            items = self.closure(kernel, prev, ctx, results)
            outs: dict[int, dict] = {b: {} for b in group}
            done: dict[int, int] = {}  # byte -> match_back of the target
            for item in items:
                if item is _MATCH:
                    for b in group:
                        done.setdefault(b, 1)
                    break
                if item[0] == _TENTATIVE:
                    _, d, pending = item
                    for b in group:
                        if b in done:
                            continue
                        res = _advance_pending(las, pending, b)
                        if res is None:
                            continue
                        if not res:  # all checks hold: confirmed
                            done[b] = d + 1
                            continue
                        if d + 1 > MAX_SCAN_DELAY:
                            raise ValueError(
                                "scan: a look-ahead is still undecided "
                                f"{MAX_SCAN_DELAY} bytes after the end of a match"
                            )
                        if all(o[0] != _TENTATIVE or o[2] != res for o in outs[b]):
                            outs[b][(_TENTATIVE, d + 1, res)] = None
                    continue
                _, q, pending = item
                for b in self.state_bytes[q]:
                    if b not in outs or b in done:
                        continue
                    res = _advance_pending(las, pending, b) if pending else pending
                    if res is None:
                        continue
                    for t in sorted(nfa_trans[(q, b)]):
                        outs[b].setdefault((_THREAD, t, res))
            nxt_prev = self.prev_class[ctx] if self.nfa.has_assertions else 0
            for b in group:
                back = done.get(b, 0)
                if outs[b] or back:
                    yield b, (tuple(outs[b]), nxt_prev, back, None)

    # -- subset construction ---------------------------------------------

    def build(self) -> dict:
        ids: dict[tuple, int] = {}
        queue: deque[tuple] = deque()
        match_back = [0]  # state 0: dead
        eoi_back = [0]

        # A key is (kernel, prev, back, results): *results* is None for a
        # check state (its closure enters look-aheads not evaluated yet),
        # else the (index, holds) of each look-ahead its closure enters.
        def state(key: tuple) -> int:
            kernel, prev, back, results = key
            if results is None and not self.checks(kernel):
                key = (kernel, prev, back, ())
            sid = ids.get(key)
            if sid is None:
                if len(ids) + 1 >= self.max_states:
                    raise DFAStateLimitExceeded(
                        f"DFA state limit exceeded ({self.max_states})"
                    )
                sid = ids[key] = len(ids) + 1
                queue.append(key)
                match_back.append(back)
                # A check state is left before the end of the input is seen.
                eoi_back.append(0 if key[3] is None else self.eoi_back(kernel, prev, key[3]))
            return sid

        has_assertions = self.nfa.has_assertions
        # With Oniguruma's look-behinds and \b the start also depends on
        # the class mask of the character before it: known for an ASCII
        # byte, entries 257 + mask for a longer character, which the
        # generated code decodes.
        starts = self.nfa.tag_starts or {0: self.start}
        nfa = self.nfa
        befores = [
            (_byte_ctx(b), nfa.mask_of(b) if b < 0x80 and nfa.tag_starts else 0)
            for b in range(256)
        ]
        befores.append((_CTX_EDGE, 0))
        if len(starts) > 1:
            befores += [(_CTX_OTHER, m) for m in range(len(starts))]
        # With \G a second block of the same layout for the position where
        # the search started.
        initial = [
            state((
                ((_THREAD, block[mask], frozenset()),),
                self.prev_class[ctx] if has_assertions else 0,
                0,
                None,
            ))
            for block in (starts, *([nfa.g_starts] if nfa.g_starts else []))
            for ctx, mask in befores
        ]
        trans: dict[tuple[int, int], int] = {}
        checks: dict[int, tuple[tuple[int, ...], list[int]]] = {}
        while queue:
            key = queue.popleft()
            src = ids[key]
            kernel, prev, _, results = key
            if results is None:
                las = self.checks(kernel)
                if len(las) > MAX_CHECKS:
                    raise ValueError(
                        f"scan: more than {MAX_CHECKS} look-aheads to check at one position"
                    )
                checks[src] = (las, [
                    state((kernel, prev, 0, tuple((idx, bool(m >> j & 1))
                                                  for j, idx in enumerate(las))))
                    for m in range(1 << len(las))
                ])
                continue
            for b, nxt in self.successors(kernel, prev, results):
                trans[(src, b)] = state(nxt)
        n = len(ids) + 1
        for s in range(n):
            for b in range(256):
                trans.setdefault((s, b), 0)
        return {
            "num_states": n,
            "initial": initial,
            "transitions": trans,
            "match_back": match_back,
            "eoi_back": eoi_back,
            "checks": checks,
        }


def _minimize(dfa: dict) -> dict:
    """Merge equivalent states; the dead state stays state 0, the check
    states follow it."""
    n = dfa["num_states"]
    checks = dfa.get("checks", {})
    # The per-state labels: those of compile_scan(), and "fail_back" of a
    # code-point scan DFA (codepoint.codepoint_scan_dfa()).
    keys = [k for k in ("match_back", "eoi_back", "fail_back") if k in dfa]
    labels: dict[tuple, set[int]] = {}
    for s in range(n):
        las = checks[s][0] if s in checks else None
        labels.setdefault((tuple(dfa[k][s] for k in keys), las), set()).add(s)
    # The successors of a check state are its transitions on the symbols
    # -1, -2, ... (no byte or class).
    full = dict(dfa["transitions"])
    for s, (_, targets) in checks.items():
        for m, t in enumerate(targets):
            full[(s, -1 - m)] = t
    state_map, num = _refine_partition(n, full, list(labels.values()))
    # Blocks are numbered by their smallest state, so the dead state's
    # block is block 0.
    label = {k: [0] * num for k in keys}
    for s in range(n):
        for k in keys:
            label[k][state_map[s]] = dfa[k][s]
    eoi_back = label["eoi_back"]
    trans = {
        (state_map[s], b): state_map[t]
        for (s, b), t in dfa["transitions"].items()
        if state_map[t] != 0
    }
    new_checks = {state_map[s]: (las, [state_map[t] for t in targets])
                  for s, (las, targets) in checks.items()}
    # Number the check states first and the terminal states last (after
    # the others, keeping their order).
    live = {s for s, _ in trans} | set(new_checks)
    terminal = [s for s in range(1, num) if s not in live and not eoi_back[s]]
    first = [s for s in range(1, num) if s in new_checks]
    order = [0, *first]
    order += [s for s in range(1, num) if s not in new_checks and (s in live or eoi_back[s])]
    order += terminal
    new = [0] * num
    for i, s in enumerate(order):
        new[s] = i
    return {
        "num_states": num,
        "initial": [new[state_map[s]] for s in dfa["initial"]],
        "transitions": {(new[s], b): new[t] for (s, b), t in trans.items()},
        **{k: [label[k][s] for s in order] for k in keys},
        "first_terminal": num - len(terminal),
        "checks": {new[s]: (las, [new[t] for t in targets])
                   for s, (las, targets) in sorted(new_checks.items(), key=lambda x: new[x[0]])},
    }
