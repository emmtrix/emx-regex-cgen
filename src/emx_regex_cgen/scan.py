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
"""

from __future__ import annotations

from collections import deque

from .compiler import (
    _ALL_CTXS,
    _BYTE_CTXS,
    _CTX_EDGE,
    MAX_DFA_STATES,
    DFAStateLimitExceeded,
    _advance_pending,
    _assertion_holds,
    _byte_ctx,
    _prev_ctx_classes,
    _refine_partition,
    _state_bytes,
    check_max_dfa_states,
    parse_to_nfa,
)

# How far behind the input a tentative match may end before its
# look-aheads are decided (keeps the labels in uint8_t).
MAX_SCAN_DELAY = 254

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
) -> dict:
    """Compile *pattern* to a minimised leftmost-first scan DFA.

    Run from a start position *p*, the DFA reports the end of the match a
    backtracking engine finds at *p*.  Returns a dict with

    ``num_states``
        State 0 is the dead state: no match can be found any more.
    ``initial``
        The start state per context of the byte before *p*: a list indexed
        by ``_CTX_EDGE`` (*p* = 0), ``_CTX_NL``, ``_CTX_WORD``, ``_CTX_OTHER``.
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
    )
    return _minimize(_ScanBuilder(builder, start, accept, max_dfa_states).build())


class _ScanBuilder:
    def __init__(self, builder, start: int, accept: int, max_states: int) -> None:
        self.nfa = builder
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
        self.la_entry: list[bool | None] = []
        for la in self.las:
            if la.initial in la.accept:
                self.la_entry.append(not la.negate)
            elif la.initial == la.dead:
                self.la_entry.append(la.negate)
            else:
                self.la_entry.append(None)

    # -- closure ---------------------------------------------------------

    def closure(self, kernel: tuple, prev: int, nxt: int) -> list:
        """Follow the epsilons of *kernel* in priority order.

        Returns the threads that wait for a byte (``_THREAD``), tentative
        matches, and ``_MATCH`` for a confirmed match; nothing after
        ``_MATCH`` can matter, so the list ends there.  Assertions are
        evaluated between contexts *prev* and *nxt*.
        """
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
                    entry = self.la_entry[idx]
                    if entry is None:
                        succ.append((t, pending | {(idx, self.las[idx].initial)}, empty))
                    elif entry:
                        succ.append((t, pending, empty))
                stack.extend(reversed(succ))
        return out

    def eoi_back(self, kernel: tuple, prev: int) -> int:
        """The ``eoi_back`` label: the best match at the end of the input,
        where a pending ``(?!R)`` holds and a pending ``(?=R)`` fails."""
        for item in self.closure(kernel, prev, _CTX_EDGE):
            if item is _MATCH:
                return 1
            if item[0] == _TENTATIVE and all(self.las[i].negate for i, _ in item[2]):
                return item[1] + 1
        return 0

    # -- one step --------------------------------------------------------

    def successors(self, kernel: tuple, prev: int):
        """Yield ``(byte, key)`` for every byte that leads to a live state."""
        las = self.las
        nfa_trans = self.nfa.transitions
        for ctx, group in self.groups:
            items = self.closure(kernel, prev, ctx)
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
                    yield b, (tuple(outs[b]), nxt_prev, back)

    # -- subset construction ---------------------------------------------

    def build(self) -> dict:
        ids: dict[tuple, int] = {}
        queue: deque[tuple] = deque()
        match_back = [0]  # state 0: dead
        eoi_back = [0]

        def state(key: tuple) -> int:
            sid = ids.get(key)
            if sid is None:
                if len(ids) + 1 >= self.max_states:
                    raise DFAStateLimitExceeded(
                        f"DFA state limit exceeded ({self.max_states})"
                    )
                sid = ids[key] = len(ids) + 1
                queue.append(key)
                kernel, prev, back = key
                match_back.append(back)
                eoi_back.append(self.eoi_back(kernel, prev))
            return sid

        has_assertions = self.nfa.has_assertions
        start = ((_THREAD, self.start, frozenset()),)
        initial = [
            state((start, self.prev_class[ctx] if has_assertions else 0, 0))
            for ctx in _ALL_CTXS
        ]
        trans: dict[tuple[int, int], int] = {}
        while queue:
            key = queue.popleft()
            src = ids[key]
            for b, nxt in self.successors(key[0], key[1]):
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
        }


def _minimize(dfa: dict) -> dict:
    """Merge equivalent states; the dead state stays state 0."""
    n = dfa["num_states"]
    # The per-state labels: those of compile_scan(), and "fail_back" of a
    # code-point scan DFA (codepoint.codepoint_scan_dfa()).
    keys = [k for k in ("match_back", "eoi_back", "fail_back") if k in dfa]
    labels: dict[tuple[int, ...], set[int]] = {}
    for s in range(n):
        labels.setdefault(tuple(dfa[k][s] for k in keys), set()).add(s)
    state_map, num = _refine_partition(n, dfa["transitions"], list(labels.values()))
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
    # Number the terminal states last (after the dead state 0 and the
    # others, keeping their order).
    live = {s for s, _ in trans}
    terminal = [s for s in range(1, num) if s not in live and not eoi_back[s]]
    order = [s for s in range(num) if s == 0 or s in live or eoi_back[s]] + terminal
    new = [0] * num
    for i, s in enumerate(order):
        new[s] = i
    return {
        "num_states": num,
        "initial": [new[state_map[s]] for s in dfa["initial"]],
        "transitions": {(new[s], b): new[t] for (s, b), t in trans.items()},
        **{k: [label[k][s] for s in order] for k in keys},
        "first_terminal": num - len(terminal),
    }
