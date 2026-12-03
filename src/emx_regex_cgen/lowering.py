"""Analyses and rewrites of parsed AST items (:mod:`.ast_nodes`) that the
parser uses to lower PCRE and Oniguruma constructs: the widths of items,
back-references, group conditions, look-behind sequences and the
assertions at the start of a look-ahead.
"""

from __future__ import annotations

from .ast_nodes import (
    _LOOKAHEAD_ANCHORS,
    ANY,
    AT,
    AT_BEGINNING,
    AT_BEGINNING_LINE,
    AT_BEGINNING_STRING,
    AT_END_STRING,
    BACKREF,
    BRANCH,
    CATEGORY,
    FLAGS,
    FOLD_SEQUENCES,
    GRAPHEME,
    GROUP_SET,
    GROUP_TEST,
    IGNORECASE,
    IN,
    LITERAL,
    LOOKAHEAD,
    LOOKBEHIND,
    MAXREPEAT,
    RANGE,
    REPEAT,
    UNICODE_PROPERTY,
)


def _char_width(items: list, ignorecase: bool, multi_folds: bool = True) -> int | None:
    """The number of characters every match of *items* has; ``None`` when
    it varies or may vary.

    Under (?i) Oniguruma folds literals and bracket classes to several
    characters ("ss" matches "\u00df"), so their width is not known; without
    *multi_folds* (PCRE) a character folds to one.
    """
    if not multi_folds:
        ignorecase = False
    width = 0
    for op, val in items:
        if op in (AT, LOOKAHEAD, LOOKBEHIND, GROUP_SET, GROUP_TEST):
            continue
        if op in (LITERAL, IN) and ignorecase:
            return None
        if op in (LITERAL, IN, ANY, CATEGORY, UNICODE_PROPERTY):
            width += 1
        elif op is FLAGS:
            add, delete, sub = val
            w = _char_width(sub, (ignorecase or bool(add & IGNORECASE))
                            and not delete & IGNORECASE, multi_folds)
            if w is None:
                return None
            width += w
        elif op is BRANCH:
            ws = {_char_width(b, ignorecase, multi_folds) for b in val[1]}
            w = ws.pop() if len(ws) == 1 else None
            if w is None:
                return None
            width += w
        elif op is REPEAT:
            lo, hi, sub, _ = val
            w = _char_width(sub, ignorecase, multi_folds)
            if w is None or (w and lo != hi):
                return None
            width += w * lo
        else:  # BYTE: a part of a character
            return None
    return width


def _one_end(items: list) -> bool:
    """Whether every match of *items* from one position ends at one place:
    they have one length, or are PCRE's ``\\X`` (one cluster, no less)
    and fixed repeats of such items."""
    if _char_width(items, False, multi_folds=False) is not None:
        return True
    for op, val in items:
        if op is GRAPHEME or _char_width([(op, val)], False, multi_folds=False) is not None:
            continue
        if op is FLAGS and _one_end(val[2]):
            continue
        if op is REPEAT and val[0] == val[1] and _one_end(val[2]):
            continue
        return False
    return True


# Characters a group a back-reference names may match (its alternatives).
_MAX_BACKREF_CHARS = 64


def _char_set(items: list) -> set[int] | None:
    """The characters of *items* when it matches one of a few characters
    (a literal, a bracket class of literals and ranges or an alternation
    of those, not under (?i)); else ``None``."""
    while len(items) == 1 and items[0][0] is FLAGS and not items[0][1][0] & IGNORECASE:
        items = items[0][1][2]
    if len(items) != 1:
        return None
    op, val = items[0]
    if op is LITERAL:
        return {val}
    chars: set[int] = set()
    if op is BRANCH:
        for branch in val[1]:
            sub = _char_set(branch)
            if sub is None:
                return None
            chars |= sub
        return chars if len(chars) <= _MAX_BACKREF_CHARS else None
    if op is not IN:
        return None
    for sub_op, sub_val in val:
        if sub_op is FOLD_SEQUENCES:  # only under (?i)
            continue
        if sub_op is LITERAL:
            chars.add(sub_val)
        elif sub_op is RANGE and sub_val[1] - sub_val[0] < _MAX_BACKREF_CHARS:
            chars.update(range(sub_val[0], sub_val[1] + 1))
        else:
            return None
    return chars if 0 < len(chars) <= _MAX_BACKREF_CHARS else None


def _map_items(node: tuple, fn) -> tuple:
    """*node* with *fn* applied to each item list it contains; *node*
    itself when *fn* returns every list unchanged (the same object), so
    that a capture group keeps its identity."""
    op, val = node
    if op is BRANCH:
        branches = [fn(b) for b in val[1]]
        if all(new is old for new, old in zip(branches, val[1])):
            return node
        return (op, (val[0], branches))
    index = {FLAGS: 2, REPEAT: 2, LOOKAHEAD: 1, LOOKBEHIND: 1}.get(op)
    if index is None:
        return node
    sub = fn(val[index])
    if sub is val[index]:
        return node
    return (op, (*val[:index], sub, *val[index + 1 :]))


def _replace_backref(items: list, n: int, char: int) -> list:
    """*items* with back-reference *n* replaced by the literal *char*
    (*items* itself when it has none)."""
    out = [
        (LITERAL, char) if node[0] is BACKREF and node[1][0] == n
        else _map_items(node, lambda sub: _replace_backref(sub, n, char))
        for node in items
    ]
    return items if all(new is old for new, old in zip(out, items)) else out


def _expand_backrefs(items: list, nodes: dict[int, int]) -> list:
    """Expand the groups of *nodes* (``id`` of a capture node -> its
    number) in *items*: see :meth:`_Parser._resolve_backrefs`."""
    for i, node in enumerate(items):
        n = nodes.get(id(node))
        if n is not None:
            rest = items[i + 1 :]
            branches = [
                _expand_backrefs([(LITERAL, c), *_replace_backref(rest, n, c)], nodes)
                for c in sorted(_char_set(node[1][2]) or ())
            ]
            head = [_map_items(x, lambda sub: _expand_backrefs(sub, nodes)) for x in items[:i]]
            return [*head, (BRANCH, (None, branches))]
    out = [_map_items(x, lambda sub: _expand_backrefs(sub, nodes)) for x in items]
    return items if all(new is old for new, old in zip(out, items)) else out


def _strip_sets(items: list, found: set[int]) -> list:
    """*items* without their GROUP_SET marks (*items* itself when it has
    none); the groups of the marks go to *found*."""
    out = []
    for node in items:
        if node[0] is GROUP_SET:
            found.add(node[1])
        else:
            out.append(_map_items(node, lambda sub: _strip_sets(sub, found)))
    if len(out) == len(items) and all(new is old for new, old in zip(out, items)):
        return items
    return out


# A group condition may at most expand to this many alternatives
# (_Conditions), and a repeat that sets a group it tests to this count.
_MAX_CONDITION_OUTCOMES = 4096
_MAX_CONDITION_UNROLL = 64


class _Conditions:
    """Resolve PCRE's group conditions ``(?(n)Y|N)`` (GROUP_TEST) of a
    pattern: whether group n is set depends on the path to the condition,
    which ends groups (GROUP_SET).  Captures stay set (PCRE keeps the
    capture of an earlier iteration), so the groups set on a path only
    grow: every item list is rewritten for each set S of groups it may
    start with into alternatives, one per S it may end with
    (:meth:`seq`), and a condition keeps the branch S decides:
    ``(a)?(?(1)b|c)`` becomes ``ab|c``.  The alternatives keep their order, as a
    backtracking engine tries them, but for a repeat of a group whose
    iterations set groups or not (``(?:(a)|b)*``): its iterations that set
    none come first (:attr:`reordered`)."""

    def __init__(self, tracked: frozenset[int], resolve) -> None:
        self.tracked = tracked  # the groups a condition tests
        self.resolve = resolve  # GROUP_TEST value -> its groups
        self.reordered = False
        self._outcomes = 0
        self._marked: dict[int, bool] = {}

    def marked(self, node: tuple) -> bool:
        """Whether *node* holds a GROUP_SET or GROUP_TEST."""
        op, val = node
        if op in (GROUP_SET, GROUP_TEST):
            return True
        key = id(node)
        if key not in self._marked:
            found: list[bool] = []
            _map_items(node, lambda sub: found.append(any(map(self.marked, sub))) or sub)
            self._marked[key] = any(found)
        return self._marked[key]

    def _count(self, outcomes: list) -> list:
        self._outcomes += len(outcomes)
        if self._outcomes > _MAX_CONDITION_OUTCOMES:
            raise ValueError("group conditions expand to too many alternatives")
        return outcomes

    @staticmethod
    def merge(outcomes: list[tuple[list, frozenset]]) -> list[tuple[list, frozenset]]:
        """*outcomes* with neighbours of one end set as one alternation."""
        groups: list[tuple[list[list], frozenset]] = []
        for items, end in outcomes:
            if groups and groups[-1][1] == end:
                groups[-1][0].append(items)
            else:
                groups.append(([items], end))
        return [
            (alts[0] if len(alts) == 1 else [(BRANCH, (None, alts))], end)
            for alts, end in groups
        ]

    def seq(self, items: list, state: frozenset) -> list[tuple[list, frozenset]]:
        """The alternatives of *items* from *state*: ``(items', end)``."""
        for j, node in enumerate(items):
            if self.marked(node):
                break
        else:
            return [(items, state)]
        rest = items[j + 1 :]
        tails: dict[frozenset, list] = {}
        out = []
        for head, mid in self.elem(items[j], state):
            if mid not in tails:
                tails[mid] = self.seq(rest, mid)
            out += [(head + tail, end) for tail, end in tails[mid]]
        return [(items[:j] + alt, end) for alt, end in self._count(self.merge(out))]

    def elem(self, node: tuple, state: frozenset) -> list[tuple[list, frozenset]]:
        op, val = node
        if op is GROUP_SET:
            return [([], state | {val} if val in self.tracked else state)]
        if op is GROUP_TEST:
            holds = bool(self.resolve(val) & state)
            return [([], state)] if holds == val[1] else []
        if op is BRANCH:
            return self.merge([alt for branch in val[1] for alt in self.seq(branch, state)])
        if op is FLAGS:
            add, delete, sub = val
            return [([(FLAGS, (add, delete, alt))], end) for alt, end in self.seq(sub, state)]
        if op in (LOOKAHEAD, LOOKBEHIND):
            # Their groups are not tracked (_Parser._untracked): only tests.
            negate, sub = val
            alts = [alt for alt, _ in self.seq(sub, state)]
            if not alts:
                return [([], state)] if negate else []
            body = alts[0] if len(alts) == 1 else [(BRANCH, (None, alts))]
            return [([(op, (negate, body))], state)]
        assert op is REPEAT
        lo, hi, body, lazy = val
        return self.repeat(lo, None if hi == MAXREPEAT else hi, body, lazy, state)

    def repeat(
        self, lo: int, hi: int | None, body: list, lazy: bool, state: frozenset
    ) -> list[tuple[list, frozenset]]:
        """The alternatives of ``body{lo,hi}`` (*hi* None: unbounded)."""
        if hi == 0:
            return [([], state)]
        alts = self.seq(body, state)
        changes = [(alt, end) for alt, end in alts if end != state]
        same = [alt for alt, end in alts if end == state]
        same_body = same[0] if len(same) == 1 else [(BRANCH, (None, same))]
        if not changes:  # no group to set any more
            if not same:
                return [] if lo else [([], state)]
            return [([(REPEAT, (lo, MAXREPEAT if hi is None else hi, same_body, lazy))], state)]
        if max(lo, hi or 0) > _MAX_CONDITION_UNROLL:
            raise ValueError("a repeat of a group a condition tests is too large")
        if hi is None and lo == 0:
            # body* is S* (iterations that set no group) and then maybe a
            # change: body*  =  S* (C body* | ).
            self.reordered = self.reordered or bool(same)
            more = [
                (alt + tail, end)
                for alt, mid in changes
                for tail, end in self.repeat(0, None, body, lazy, mid)
            ]
            exits = [([], state), *more] if lazy else [*more, ([], state)]
            loop = [(REPEAT, (0, MAXREPEAT, same_body, lazy))] if same else []
            return [(loop + alt, end) for alt, end in self._count(self.merge(exits))]
        lo_next, hi_next = max(lo - 1, 0), None if hi is None else hi - 1
        more = [
            (alt + tail, end)
            for alt, mid in alts
            for tail, end in self.repeat(lo_next, hi_next, body, lazy, mid)
        ]
        if not lo:
            more = [([], state), *more] if lazy else [*more, ([], state)]
        return self._count(self.merge(more))


def _first_backref(items: list) -> int | None:
    """The position of the first back-reference left in *items*."""
    for op, val in items:
        if op is BACKREF:
            return val[1]
        found: list[int] = []

        def visit(sub: list) -> list:
            pos = _first_backref(sub)
            if pos is not None:
                found.append(pos)
            return sub

        _map_items((op, val), visit)
        if found:
            return found[0]
    return None


def _has_start_anchor(items: list) -> bool:
    """True when *items* contain an anchor a look-ahead may not contain.

    The bodies of nested look-aheads were checked when they were parsed.
    """
    for op, val in items:
        if op == AT and val not in _LOOKAHEAD_ANCHORS:
            return True
        if op == LOOKBEHIND and val[1][0][0] == AT:
            return True
        if op == BRANCH and any(_has_start_anchor(b) for b in val[1]):
            return True
        if op == FLAGS and _has_start_anchor(val[2]):
            return True
        if op == REPEAT and _has_start_anchor(val[2]):
            return True
    return False


def _hoisted_lookahead(negate: bool, items: list) -> list | None:
    """``(?=items)`` / ``(?!items)`` (PCRE) with the start anchors of
    *items* moved out of look-aheads, or ``None``: each branch must start
    with its assertions, and none may follow its first character."""
    if not _has_start_anchor(items):
        return [(LOOKAHEAD, (negate, items))]
    if len(items) == 1 and items[0][0] is FLAGS:
        add, delete, inner = items[0][1]
        nodes = _hoisted_lookahead(negate, inner)
        return None if nodes is None else [(FLAGS, (add, delete, nodes))]
    if len(items) == 1 and items[0][0] is BRANCH:
        # "(?=A|B)" is "(?=A)|(?=B)", "(?!A|B)" is "(?!A)(?!B)".
        parts = []
        for branch in items[0][1][1]:
            part = _hoisted_lookahead(negate, branch)
            if part is None:
                return None
            parts.append(part)
        return [node for part in parts for node in part] if negate else [(BRANCH, (None, parts))]
    count = 0
    while count < len(items) and _zero_width(items[count]):
        count += 1
    head, rest = items[:count], items[count:]
    if not head or _has_start_anchor(rest):
        return None
    tail = [(LOOKAHEAD, (negate, rest))] if rest else []
    if not negate:
        return [*head, *tail]
    # "(?!AB)" is "(?!A)|A(?!B)" for assertions A and B.
    negated = _negated_assertions(head)
    if negated is None:
        return None
    return [(BRANCH, (None, [*negated[0][1][1], *([[*head, *tail]] if tail else [])]))]


def _negated_assertions(items: list) -> list | None:
    """The negation of the assertions *items* as one BRANCH node (outside
    look-aheads), or ``None``."""
    branches = []
    for i, node in enumerate(items):
        op, val = node
        if op is AT:
            look = LOOKAHEAD if val in _LOOKAHEAD_ANCHORS else LOOKBEHIND
            negated = [(look, (True, [node]))]
        elif op is LOOKBEHIND and val[1][0][0] is AT:
            # "(?<!A)" of an anchor A (only the negated form exists).
            negated = [val[1][0]] if val[0] else [(LOOKBEHIND, (True, val[1]))]
        elif op in (LOOKAHEAD, LOOKBEHIND):
            negated = [(op, (not val[0], val[1]))]
        elif op is FLAGS:
            inner = _negated_assertions(val[2])
            if inner is None:
                return None
            negated = [(FLAGS, (val[0], val[1], inner))]
        elif op is BRANCH:
            # Not A and not B.
            parts = []
            for branch in val[1]:
                part = _negated_assertions(branch)
                if part is None:
                    return None
                parts.append(part)
            negated = [node for part in parts for node in part]
        else:
            return None
        branches.append([*items[:i], *negated])
    if not branches:  # the empty sequence always holds
        branches.append([(LOOKAHEAD, (True, []))])
    return [(BRANCH, (None, branches))]


def _zero_width(node: tuple) -> bool:
    """Whether *node* is an assertion: an anchor, a look-around, or a
    group or alternatives of assertions."""
    op, val = node
    if op in (AT, LOOKAHEAD, LOOKBEHIND, GROUP_SET, GROUP_TEST):
        return True
    if op is FLAGS:
        return all(_zero_width(n) for n in val[2])
    if op is BRANCH:
        return all(_zero_width(n) for alt in val[1] for n in alt)
    return False


# PCRE look-behind of more than one character: at most this many
# alternatives (after expanding "b?", "x{2,3}", ...), each this long.
_MAX_LOOKBEHIND_ALTERNATIVES = 512
_MAX_LOOKBEHIND_LENGTH = 255
_NOT_AT_END = (LOOKAHEAD, (True, [(AT, AT_END_STRING)]))
# The start anchors a look-behind alternative may begin with.
_LOOKBEHIND_ANCHORS = (AT_BEGINNING, AT_BEGINNING_STRING, AT_BEGINNING_LINE)


def _lookbehind_sequences(items: list) -> list[list[tuple]] | None:
    """The alternatives of a PCRE look-behind body *items* as sequences of
    one-character nodes (each under the flags of its group), maybe led by
    a start anchor (``^``, ``\\A``); ``None`` when the body is not such a
    bounded set (``a+``, a nested assertion, too many alternatives).
    ``ab?c`` becomes ``abc`` and ``ac``."""
    def length(seq: list[tuple]) -> int:
        return sum(n[0] is not AT and n != _NOT_AT_END for n in seq)

    def bounded(seqs: list[list[tuple]]) -> bool:
        return len(seqs) <= _MAX_LOOKBEHIND_ALTERNATIVES and all(
            length(seq) <= _MAX_LOOKBEHIND_LENGTH for seq in seqs
        )

    def expand(seq: list) -> list[list[tuple]] | None:
        out: list[list[tuple]] = [[]]
        for node in seq:
            alts = expand_node(node)
            if alts is None:
                return None
            out = [a + b for a in out for b in alts]
            if not bounded(out):
                return None
        return out

    def expand_node(node: tuple) -> list[list[tuple]] | None:
        op, val = node
        if _one_character(node) and op is not FLAGS and op is not BRANCH:
            return [[node]]
        if op is AT:
            return [[node]] if val in _LOOKBEHIND_ANCHORS else None
        if node == _NOT_AT_END:  # of multi-line "^": "^(?!\\z)"
            return [[node]]
        if op is FLAGS:
            add, delete, body = val
            alts = expand(body)
            return None if alts is None else [
                [n if n[0] is AT or n == _NOT_AT_END else (FLAGS, (add, delete, [n])) for n in alt]
                for alt in alts
            ]
        if op is BRANCH:
            out = []
            for branch in val[1]:
                alts = expand(branch)
                if alts is None:
                    return None
                out += alts
            return out
        if op is REPEAT:
            lo, hi, body, _lazy = val
            if hi > _MAX_LOOKBEHIND_LENGTH:
                return None
            once = expand(body)
            if once is None:
                return None
            out, power = [], [[]]
            for n in range(hi + 1):
                if n >= lo:
                    out += power
                if n < hi:
                    power = [a + b for a in power for b in once]
                if not bounded(out + power):
                    return None
            return out
        return None

    sequences = expand(items)
    if sequences is None:
        return None
    unique: dict[str, list[tuple]] = {}
    for seq in sequences:
        if _NOT_AT_END in seq:
            # "(?!\\z)" after a multi-line "^" holds when a character follows.
            i = seq.index(_NOT_AT_END)
            if not (i == 1 and seq[0] == (AT, AT_BEGINNING_LINE) and len(seq) > 2):
                return None
            seq = [seq[0], *seq[2:]]
        # A start anchor only leads an alternative.
        if any(n[0] is AT for n in seq[1:]):
            return None
        unique.setdefault(repr(seq), seq)
    return list(unique.values())


def _one_character(node: tuple) -> bool:
    """Whether *node* matches exactly one character: a character, a class,
    ``.``, or a group or alternatives of these (``a|[bc]``)."""
    op, val = node
    if op in (LITERAL, IN, ANY):
        return True
    if op is FLAGS:
        return len(val[2]) == 1 and _one_character(val[2][0])
    if op is BRANCH:
        return all(len(alt) == 1 and _one_character(alt[0]) for alt in val[1])
    return False
