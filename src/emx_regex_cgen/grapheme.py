r"""PCRE's ``\X``, one extended grapheme cluster: PCRE2's break table, the
cluster as a minimal DFA over Grapheme_Cluster_Break values, and the
backtracking of a greedy ``\X`` repeat.  :class:`~.compiler.NFABuilder`
builds the NFA (``_mark_graphemes``, ``_grapheme``)."""

from __future__ import annotations

from functools import cache

from .ast_nodes import (
    ANY,
    BRANCH,
    DOTALL,
    FLAGS,
    GRAPHEME,
    LOOKAHEAD,
    LOOKBEHIND,
    MAXREPEAT,
    REPEAT,
    REPEATED,
)
from .intervals import _normalize, _remove_surrogates
from .unicode_data import pcre_grapheme_breaks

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
