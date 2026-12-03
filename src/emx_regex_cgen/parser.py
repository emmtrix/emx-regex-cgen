"""Regex parser for emx-regex-cgen.

A self-contained recursive-descent parser that turns a pattern into the
AST consumed by ``NFABuilder``.  Groups are inlined (there are no capture
semantics in a fullmatch automaton); the only scoping node is ``FLAGS``,
which applies a flag change to the items it wraps (an Oniguruma capture
is a ``FLAGS`` node without a change, see ``_Parser._capture``).

The grammar handled is a subset of PCRE / Python ``re`` syntax — enough
for all features the code-generator already supports (literals, character
classes, alternation, groups, repetition, anchors, boundaries, and the
common escape sequences ``\\d``, ``\\w``, ``\\s``, etc.).
"""

from __future__ import annotations

import re as _re
import sys as _sys
import unicodedata as _unicodedata

from .unicode_data import UNICODE_VERSIONS, onig_property_name, pcre_property_name
from .unicode_data import resolve_property as _resolve_property

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Upper bound of a repetition; also the "unbounded" marker of ``*``/``+``.
MAXREPEAT: int = 4294967295  # 2**32 - 1

# Flag bits tracked by the parser (also passed in by the compiler).
IGNORECASE = 1
MULTILINE = 2
DOTALL = 4
VERBOSE = 8
# Unicode \d / \s (HF tokenizers, Oniguruma); \w, \b and POSIX classes
# are rejected under it because their Unicode meaning differs between engines
# (Oniguruma syntax knows its \w and \b).
UNICODE_CLASSES = 16
# (?U): quantifiers are lazy unless followed by "?" (parser only).
UNGREEDY = 32
# Oniguruma syntax, as Hugging Face tokenizers compile their regexes
# (parser only; implies UNICODE_CLASSES).  See :func:`parse`.
ONIGURUMA = 64
# PCRE2 syntax (parser only; ``syntax="pcre"``).  See :func:`parse`.
PCRE = 128
# A search (``scan``), not a full match (parser only): PCRE's ``\K``, which
# moves the reported start of the match, is rejected.
SEARCH = 256
# PCRE's "(*UCP)" (PCRE2_UCP; parser only): \d, \s, \w, \b and the POSIX
# classes take their Unicode meaning, unless one of the ASCII restrictions
# "(?aD)" (\d), "(?aS)" (\s), "(?aW)" (\w, \b), "(?aP)" (POSIX classes),
# "(?aT)" ([:digit:], [:xdigit:]) holds ("(?a)": all of them).
UCP = 512
ASCII_D = 1024
ASCII_S = 2048
ASCII_W = 4096
ASCII_P = 8192
ASCII_T = 16384
# PCRE's "(?n)" (PCRE2_NO_AUTO_CAPTURE; parser only): "(...)" does not
# capture, so it gets no number for subroutine calls.
NO_AUTO_CAPTURE = 32768
# PCRE's "(?r)" (PCRE2_EXTRA_CASELESS_RESTRICT; compiler): under (?i) an
# ASCII and a non-ASCII character never match each other ("k" and U+212A).
CASELESS_RESTRICT = 65536
# PCRE's "(?xx)" (PCRE2_EXTENDED_MORE; parser only): VERBOSE, and a
# character class skips unescaped spaces and tabs.
VERBOSE_MORE = 131072
_ASCII_ALL = ASCII_D | ASCII_S | ASCII_W | ASCII_P | ASCII_T
_ASCII_LETTERS = {"D": ASCII_D, "S": ASCII_S, "W": ASCII_W, "P": ASCII_P, "T": ASCII_T}

# ``\h``: a hex digit in Oniguruma.
_HEX_DIGIT = [(0x30, 0x39), (0x41, 0x46), (0x61, 0x66)]

# PCRE's ``\s`` (with VT), ``\h`` (horizontal space) and ``\v``
# (vertical space).
_PCRE_SPACE = [(0x09, 0x0D), (0x20, 0x20)]
_PCRE_HSPACE = [
    (0x09, 0x09), (0x20, 0x20), (0xA0, 0xA0), (0x1680, 0x1680), (0x180E, 0x180E),
    (0x2000, 0x200A), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000),
]
_PCRE_VSPACE = [(0x0A, 0x0D), (0x85, 0x85), (0x2028, 0x2029)]
# PCRE's newline conventions "(*LF)" (the default), "(*CR)", "(*CRLF)",
# "(*ANYCRLF)", "(*ANY)" and "(*NUL)": the characters that are a newline on
# their own (None: only "\r\n" is one).  With ANYCRLF and ANY, "\r\n" is
# one newline too.
_PCRE_NEWLINES: dict[str, list[tuple[int, int]] | None] = {
    "LF": [(0x0A, 0x0A)],
    "CR": [(0x0D, 0x0D)],
    "CRLF": None,
    "ANYCRLF": [(0x0A, 0x0A), (0x0D, 0x0D)],
    "ANY": _PCRE_VSPACE,
    "NUL": [(0, 0)],
}
# White space of PCRE's extended mode (UTF): Pattern_White_Space.
_PCRE_VERBOSE_SPACE = " \t\n\r\v\f\x85\u200e\u200f\u2028\u2029"


# POSIX bracket classes ``[:name:]`` (ASCII only, as in re2).
_POSIX_CLASSES: dict[str, list[tuple[int, int]]] = {
    "alnum": [(0x30, 0x39), (0x41, 0x5A), (0x61, 0x7A)],
    "alpha": [(0x41, 0x5A), (0x61, 0x7A)],
    "ascii": [(0x00, 0x7F)],
    "blank": [(0x09, 0x09), (0x20, 0x20)],
    "cntrl": [(0x00, 0x1F), (0x7F, 0x7F)],
    "digit": [(0x30, 0x39)],
    "graph": [(0x21, 0x7E)],
    "lower": [(0x61, 0x7A)],
    "print": [(0x20, 0x7E)],
    "punct": [(0x21, 0x2F), (0x3A, 0x40), (0x5B, 0x60), (0x7B, 0x7E)],
    "space": [(0x09, 0x0D), (0x20, 0x20)],
    "upper": [(0x41, 0x5A)],
    "word": [(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)],
    "xdigit": [(0x30, 0x39), (0x41, 0x46), (0x61, 0x66)],
}
_POSIX_RE = _re.compile(r"\[:(\^?)([A-Za-z]+):\]")


def _pcre_posix_end(source: str, pos: int) -> int | None:
    """PCRE's check_posix_syntax: the end of a ``[:...:]``, ``[.....]`` or
    ``[=...=]`` at *pos* (no ``]`` and no other ``[:`` inside, ``\\]`` and
    ``\\\\`` skipped), or ``None``.  PCRE reads one as a POSIX class (an
    unknown name is an error) wherever :data:`_POSIX_RE` does not match."""
    if not source.startswith(("[:", "[.", "[="), pos):
        return None
    term = source[pos + 1]
    i = pos + 2
    while len(source) - i >= 2:
        if source[i] == "\\" and source[i + 1] in "]\\":
            i += 2
            continue
        if source[i] == "]" or (source[i] == "[" and source[i + 1] == term):
            return None
        if source[i] == term and source[i + 1] == "]":
            return i + 2
        i += 1
    return None
# The POSIX classes of PCRE2_UCP: a property (``\p{..}`` name), or None
# for those that stay as they are.
_UCP_POSIX: dict[str, str | None] = {
    "alnum": "pcre=Xan",
    "alpha": "L",
    "ascii": None,
    "blank": None,  # \h
    "cntrl": "Cc",
    "digit": "Nd",
    "graph": "pcre=[:graph:]",
    "lower": "pcre=[:lower:]",
    "print": "pcre=[:print:]",
    "punct": "pcre=[:punct:]",
    "space": "pcre=Xps",
    "upper": "pcre=[:upper:]",
    "word": "pcre=Xwd",
    "xdigit": "pcre=[:xdigit:]",
}
# \d, \s and \w of PCRE2_UCP, and the restriction that keeps each ASCII.
_UCP_ESCAPES = {"d": ("Nd", ASCII_D), "s": ("pcre=Xsp", ASCII_S), "w": ("pcre=Xwd", ASCII_W)}


def _is_hex(text: str) -> bool:
    """True for a non-empty string of ASCII hex digits (``int(x, 16)`` would
    also take a sign, spaces and underscores)."""
    return bool(text) and all(c in "0123456789abcdefABCDEF" for c in text)


# Characters re2 allows in a capture group name: letters, marks, decimal
# digits and connector punctuation ("_").
_NAME_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Nd", "Pc"})


def _is_group_name(name: str) -> bool:
    """True for a valid (non-empty) capture group name."""
    return bool(name) and all(
        _unicodedata.category(c) in _NAME_CATEGORIES for c in name
    )


class PatternError(_re.error):
    """Raised for an invalid or unsupported pattern.

    Subclasses :class:`re.error`, so ``except re.error`` keeps working.
    """


class _Const:
    """Lightweight sentinel for AST-node opcodes with a human-readable repr."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name

    def __hash__(self) -> int:
        return hash(self._name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _Const):
            return self._name == other._name
        return NotImplemented


# -- Node opcodes -----------------------------------------------------------

LITERAL = _Const("LITERAL")
ANY = _Const("ANY")
BYTE = _Const("BYTE")
IN = _Const("IN")
BRANCH = _Const("BRANCH")
FLAGS = _Const("FLAGS")  # (add_flags, del_flags, items)
# (min, max, items, lazy); max == MAXREPEAT: unbounded.  *lazy* only
# changes which match a search reports, not the language.
REPEAT = _Const("REPEAT")
AT = _Const("AT")
NEGATE = _Const("NEGATE")
RANGE = _Const("RANGE")
CATEGORY = _Const("CATEGORY")
UNICODE_PROPERTY = _Const("UNICODE_PROPERTY")
LOOKAHEAD = _Const("LOOKAHEAD")  # (negate, items): (?=items) / (?!items)
# (negate, [item]): Oniguruma's (?<=X) / (?<!X) of one character X (a
# LITERAL, IN or ANY, maybe inside FLAGS), or (?<!A) of an anchor A.
LOOKBEHIND = _Const("LOOKBEHIND")
# (BACKREF, (n, position)): Oniguruma's back-reference \n, only between
# _escape() and _resolve_backrefs(), which replaces it.
BACKREF = _Const("BACKREF")
# (GRAPHEME, None): PCRE's ``\X``, an extended grapheme cluster; the
# compiler marks it (NFABuilder._mark_graphemes).  (GRAPHEME, REPEATED) is
# the body of a quantifier of a bare \X, which backtracks differently from
# a group's ("\X*" vs "(?:\X)*").
GRAPHEME = _Const("GRAPHEME")
REPEATED = "repeated"
# A possessive quantifier, only between _quantifier() and _piece().
_POSSESSIVE = _Const("POSSESSIVE")
# PCRE's group conditions "(?(1)Y|N)", only between the parser and
# _Conditions, which resolves them: (GROUP_SET, n) where capture group n
# ends (is set), (GROUP_TEST, (group, holds, position)) where a condition
# tests a group (a number or name) and continues when it is set == holds.
GROUP_SET = _Const("GROUP_SET")
GROUP_TEST = _Const("GROUP_TEST")
# (FOLD_SEQUENCES, None) in an ``IN`` list: under (?i) the class also
# matches the multi-character case folds of its members ("[ß]" matches
# "ss"), as an Oniguruma bracket class does.
FOLD_SEQUENCES = _Const("FOLD_SEQUENCES")
# (FULL_FOLD, None) in an ``IN`` list: an operand or operation of PCRE's
# extended class "(?[...])"; under (?i) its nested classes fold in full
# (each operand before the operation), not within ASCII as \s or
# [:alpha:] do.  (FULL_FOLD, SYMMETRIC): the list is [marker, A, B], the
# symmetric difference of the nested classes A and B.
FULL_FOLD = _Const("FULL_FOLD")
SYMMETRIC = "symmetric"

# Word characters of a bare Oniguruma ``\w`` that its Unicode table lacks.
_ONIG_LATIN1_WORD = ((RANGE, (0xB2, 0xB3)), (LITERAL, 0xB9), (RANGE, (0xBC, 0xBE)))

# -- AT sub-types -----------------------------------------------------------

AT_BEGINNING = _Const("AT_BEGINNING")
AT_BEGINNING_STRING = _Const("AT_BEGINNING_STRING")
AT_END = _Const("AT_END")
AT_END_STRING = _Const("AT_END_STRING")
AT_BEGINNING_LINE = _Const("AT_BEGINNING_LINE")
# Oniguruma's ``^``: start of input, or after a "\n" that is not the last byte.
AT_BEGINNING_LINE_ONIG = _Const("AT_BEGINNING_LINE_ONIG")
AT_END_LINE = _Const("AT_END_LINE")
AT_BOUNDARY = _Const("AT_BOUNDARY")
AT_NON_BOUNDARY = _Const("AT_NON_BOUNDARY")
# Oniguruma's ``\b`` / ``\B``: between a Unicode word character (its ``\w``)
# and a character that is not one, or the edge of the input.
AT_UNI_BOUNDARY = _Const("AT_UNI_BOUNDARY")
AT_UNI_NON_BOUNDARY = _Const("AT_UNI_NON_BOUNDARY")
# Oniguruma's ``\G``: the position where the search started.
AT_SEARCH_START = _Const("AT_SEARCH_START")

# -- CATEGORY sub-types -----------------------------------------------------

CATEGORY_DIGIT = _Const("CATEGORY_DIGIT")
CATEGORY_NOT_DIGIT = _Const("CATEGORY_NOT_DIGIT")
CATEGORY_WORD = _Const("CATEGORY_WORD")
CATEGORY_NOT_WORD = _Const("CATEGORY_NOT_WORD")
CATEGORY_SPACE = _Const("CATEGORY_SPACE")
CATEGORY_NOT_SPACE = _Const("CATEGORY_NOT_SPACE")


class _Quoted(list):
    """The literals of a ``\\Q...\\E`` run of two or more characters (or
    none); only lives inside the parser.  A quantifier after it repeats the
    last character only, as in re2."""


class _Keep(_Quoted):
    r"""PCRE's ``\K``: in a full match it changes nothing (only the start
    of the match that a search reports); it cannot be repeated."""


class _RawByte(int):
    """An Oniguruma byte escape >= 0x80 that starts no UTF-8 character
    (``\\x80``, ``\\xff``); only lives inside the parser.  Oniguruma reads
    the escapes as bytes of the UTF-8 pattern, so such a byte never matches
    a character: in a class it adds nothing, as the end of a range of bytes
    it stops at 0x7F."""


class _FlagDirective:
    """A parsed ``(?flags)`` directive; only lives inside the parser."""

    __slots__ = ("add", "delete")

    def __init__(self, add: int, delete: int) -> None:
        self.add = add
        self.delete = delete


# ---------------------------------------------------------------------------
# Recursive-descent parser
# ---------------------------------------------------------------------------

# Anchors a look-ahead may contain.  The end anchors only look at what
# follows them: a look-ahead's DFA can check them.  ``^``, ``\A`` and the
# ASCII ``\b`` / ``\B`` depend on the character before the look-ahead,
# which its DFA does not see; for Oniguruma's ``\b`` / ``\B`` the compiler
# builds one DFA per kind of that character (word or not).
_END_ANCHORS = frozenset({AT_END, AT_END_STRING, AT_END_LINE})
_LOOKAHEAD_ANCHORS = _END_ANCHORS | {AT_UNI_BOUNDARY, AT_UNI_NON_BOUNDARY}
_NEGATED_BOUNDARY = {
    AT_UNI_BOUNDARY: AT_UNI_NON_BOUNDARY,
    AT_UNI_NON_BOUNDARY: AT_UNI_BOUNDARY,
}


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
            if len(ws) != 1 or None in ws:
                return None
            width += ws.pop()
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


_BACKREF_UNSUPPORTED = (
    "back-reference is only supported after its group of one character "
    "of at most 64 listed ones"
)
# Characters a group a back-reference names may match (its alternatives).
_MAX_BACKREF_CHARS = 64
# Alternatives all back-referenced groups together may expand to.
_MAX_BACKREF_EXPANSION = 4096
# PCRE's subroutine calls "(?1)", "(?&name)", "\\g<1>": at most this many
# characters of group content are parsed again for all calls together.
_MAX_CALL_EXPANSION = 100_000
# A PCRE subroutine call: "(?n)", "(?+n)", "(?-n)" (after "(?").
_PCRE_CALL_NUMBER = _re.compile(r"[+-]?\d+\)")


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


def _xc_or(a: tuple, b: tuple) -> tuple:
    """The union of two classes of an extended class."""
    return (IN, [(FULL_FOLD, None), a, b])


def _xc_not(a: tuple) -> tuple:
    """The complement of a class of an extended class."""
    return (IN, [(NEGATE, None), (FULL_FOLD, None), a])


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
        parts = [_hoisted_lookahead(negate, branch) for branch in items[0][1][1]]
        if any(part is None for part in parts):
            return None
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
            parts = [_negated_assertions(branch) for branch in val[1]]
            if any(part is None for part in parts):
                return None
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
_CRLF = [(LITERAL, 13), (LITERAL, 10)]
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


def _pcre_class(ch: str, unicode_classes: bool) -> tuple | None:
    """PCRE's ``\\s``, ``\\h``, ``\\v`` (*ch* lower case) or their
    complements (upper case) as an ``IN`` node, or ``None`` (also for
    ``\\s`` under *unicode_classes*: the White_Space category, with VT)."""
    if unicode_classes and ch in "sS":
        return None
    ranges = {"s": _PCRE_SPACE, "h": _PCRE_HSPACE, "v": _PCRE_VSPACE}.get(ch.lower())
    if ranges is None:
        return None
    items = [(RANGE, r) for r in ranges]
    return (IN, items if ch.islower() else [(NEGATE, None), *items])


# PCRE's quantifier "{m}", "{m,}", "{m,n}" or "{,n}": blanks around the
# numbers are allowed.
_PCRE_BRACES = _re.compile(r"\{[ \t]*([0-9]*)[ \t]*(?:(,)[ \t]*([0-9]*)[ \t]*)?\}")
# PCRE's start-of-pattern options: UTF mode, UCP, the newline convention,
# what \R matches (BSR_...), optimizations and limits.
_PCRE_START_OPTION = _re.compile(
    r"\(\*(?:UTF8?|UCP|CR|LF|CRLF|ANYCRLF|ANY|NUL|BSR_UNICODE|BSR_ANYCRLF|NO_AUTO_POSSESS"
    r"|NO_DOTSTAR_ANCHOR|NO_JIT|NO_START_OPT|NOTEMPTY|NOTEMPTY_ATSTART"
    r"|LIMIT_(?:HEAP|MATCH|DEPTH|RECURSION)=([0-9]+))\)"
)
# PCRE's backtracking verbs "(*NAME)" / "(*NAME:arg)" ("(*:arg)" is a mark).
_PCRE_VERB = _re.compile(r"\(\*([A-Za-z0-9_=]*)(?::([^)]*))?\)")
# PCRE's largest (*LIMIT_...=n).
_PCRE_LIMIT_MAX = 4294967289
# The start of PCRE's alpha assertions and other groups "(*name:...)".
_PCRE_ALPHA = _re.compile(r"\(\*([a-z_]+):")
# Alpha assertions → (kind, negate): "(*pla:X)" is "(?=X)", ...
_PCRE_ALPHA_GROUPS = {
    "pla": ("ahead", False), "positive_lookahead": ("ahead", False),
    "nla": ("ahead", True), "negative_lookahead": ("ahead", True),
    "plb": ("behind", False), "positive_lookbehind": ("behind", False),
    "nlb": ("behind", True), "negative_lookbehind": ("behind", True),
    "atomic": ("atomic", False),
}
# PCRE2's version, for "(?(VERSION>=10.4)...)": the corpus oracle's.
_PCRE_VERSION = (10, 46)
# The condition "VERSION>=n.m)" / "VERSION=n.m)" (at most two decimals).
# A group condition: "(?(n)", "(?(+n)", "(?(-n)", "(?(<name>)", "(?('name')",
# "(?(name)" (after "(?"); "(?(R...)" (recursion) is not one.
_PCRE_GROUP_COND = _re.compile(r"\((?:([+-]?)(\d+)|<(\w+)>|'(\w+)'|(?!R(?:\d*|&\w*)\))(\w+))\)")
# Whether a pattern may have a group condition: then capture groups mark
# where they end (GROUP_SET).
_PCRE_HAS_GROUP_COND = _re.compile(r"\(\?\((?:[+-]?\d|<|'|\w)")
_PCRE_VERSION_COND = _re.compile(r"VERSION(>?=)(\d+)(?:\.(\d\d?))?\)")
# The start of PCRE's "\N{U+hh}" (blanks allowed inside the braces).
_PCRE_CODE_POINT = _re.compile(r"\{[ \t]*U\+")


class _Parser:
    """Parse a regex string into an AST list compatible with *NFABuilder*."""

    def __init__(self, source: str, flags: int = 0) -> None:
        self.source = source
        self.pos = 0
        self.flags = flags
        # Capture groups by number: their node and whether (?i) was on.
        self._captures: dict[int, tuple[tuple, bool]] = {}
        self._ncaptures = 0
        self._named = False
        self._backrefs: list[tuple[int, int, bool]] = []  # number, position, (?i)
        # PCRE: the nodes that already are the first match of what they
        # replace (an atomic group, a possessive repeat), by id.
        self._first_nodes: dict[int, tuple] = {}
        self._cc_quoted = False  # PCRE: inside "\Q...\E" in a class
        self._cc_blanks = False  # PCRE: a class in "(?[...])" skips blanks
        self._group_numbers: dict[int, str] = {}  # PCRE: number -> name
        self._lookaround = 0  # PCRE: depth of look-around bodies (for \K)
        self._newline = "LF"  # PCRE's newline convention ("(*CRLF)", ...)
        self._bsr_anycrlf = False  # PCRE's "(*BSR_ANYCRLF)": \R is \r, \n or \r\n
        # PCRE's "(*NOTEMPTY)" / "(*NOTEMPTY_ATSTART)": its name, or None.
        self._not_empty: str | None = None
        # PCRE subroutine calls: the first group of each number (where its
        # content starts and the flags there), the groups being parsed, the
        # calls (number or name, position) and the groups of the first pass
        # (whose calls parse nothing: later groups are not known yet).
        self._group_starts: dict[int, tuple[int, int]] = {}
        self._group_ends: dict[int, int] = {}
        self._open_groups: list[int] = []
        self._calls: list[tuple[int | str, int]] = []
        self._known: _Parser | None = None
        self._expanded = 0
        self._in_define = 0  # depth of "(?(DEFINE)...)" bodies
        self._start_flags = flags
        # PCRE's group conditions (_Conditions): whether capture groups
        # mark where they end, the depth of subroutine calls (whose
        # captures PCRE resets after the call), the groups set in an atomic
        # group, possessive repeat or positive look-around (not tracked),
        # and the conditions' positions.
        self._marks = bool(flags & PCRE) and bool(_PCRE_HAS_GROUP_COND.search(source))
        self._calling = 0
        self._untracked: set[int] = set()
        self._group_tests: list[int] = []

    # -- helpers -------------------------------------------------------------

    @property
    def _at_end(self) -> bool:
        return self.pos >= len(self.source)

    def _peek(self) -> str | None:
        if self._at_end:
            return None
        return self.source[self.pos]

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        return ch

    def _error(self, msg: str, pos: int | None = None) -> PatternError:
        if pos is None:
            pos = self.pos
        return PatternError(msg, self.source, pos)

    # -- top-level -----------------------------------------------------------

    def parse(self) -> list:
        if self._pcre:
            # Start-of-pattern options (the last newline convention wins).
            newline_pos = 0
            while match := _PCRE_START_OPTION.match(self.source, self.pos):
                limit = match.group(1)
                if limit is not None and int(limit) > _PCRE_LIMIT_MAX:
                    raise self._error("number in (*LIMIT_...) is too big", self.pos)
                name = match.group()[2:-1]
                if name == "UCP":
                    self.flags |= UCP
                elif name in _PCRE_NEWLINES:
                    self._newline, newline_pos = name, self.pos
                elif name.startswith("BSR_"):
                    self._bsr_anycrlf = name == "BSR_ANYCRLF"
                elif name.startswith("NOTEMPTY"):
                    if self.flags & SEARCH:
                        raise self._error(f"(*{name}) is not supported in a search")
                    if self._not_empty != "NOTEMPTY":  # the stricter one stays
                        self._not_empty = name
                self.pos = match.end()
            if self.flags & SEARCH and self._newline in ("CRLF", "ANYCRLF", "ANY"):
                # A search does not start a match between "\r" and "\n"
                # unless the pattern names one of them (PCRE2_HASCRORLF),
                # which is not modelled.
                raise self._error(
                    f"newline (*{self._newline}) is not supported in a search", newline_pos
                )
        result = self._regex()
        if not self._at_end:
            raise self._error("unbalanced parenthesis")
        if self._calls and self._known is None:
            for target, pos in self._calls:
                self._call_number(target, pos)  # checks that the group exists
            second = _Parser(self.source, self._start_flags)
            second._known = self
            return second.parse()
        if self._backrefs:
            result = self._resolve_backrefs(result)
        if self._marks:
            result = self._resolve_conditions(result)
        if self._not_empty:
            # A full match is empty only for the empty input ("\K" is
            # refused with (*NOTEMPTY); (*NOTEMPTY_ATSTART) allows an empty
            # match after the start).
            anything = (FLAGS, (DOTALL, 0, [(ANY, None)]))
            result = [(LOOKAHEAD, (False, [anything])), *result]
        return result

    def _resolve_conditions(self, items: list) -> list:
        """Resolve the group conditions (and drop the GROUP_SET marks) of
        *items*, see :class:`_Conditions`."""
        names: dict[str, set[int]] = {}
        for number, name in self._group_numbers.items():
            names.setdefault(name, set()).add(number)
        tests: dict[tuple, frozenset[int]] = {}

        def resolve(test: tuple) -> frozenset[int]:
            group, _, pos = test
            if test not in tests:
                if isinstance(group, str):
                    groups = names.get(group)
                elif group in self._group_starts:
                    groups = {group}
                else:
                    groups = None
                if not groups or not groups <= set(self._group_starts):
                    raise self._error("reference to non-existent subpattern", pos)
                if groups & self._untracked:
                    raise self._error(
                        "conditional group is not supported of a group in an atomic group, "
                        "a possessive repeat or a look-around",
                        pos,
                    )
                tests[test] = frozenset(groups)
            return tests[test]

        tracked: set[int] = set()

        def collect(sub: list) -> list:
            for node in sub:
                if node[0] is GROUP_TEST:
                    tracked.update(resolve(node[1]))
                else:
                    _map_items(node, collect)
            return sub

        collect(items)
        conditions = _Conditions(frozenset(tracked), resolve)
        try:
            alts = [alt for alt, _ in conditions.seq(items, frozenset())]
        except ValueError as exc:
            raise self._error(str(exc), self._group_tests[0] if self._group_tests else 0) from None
        if conditions.reordered and self.flags & SEARCH:
            raise self._error(
                "a group condition after a repeat that may set the group or not is not "
                "supported in a search",
                self._group_tests[0],
            )
        if not alts:
            return [(LOOKAHEAD, (True, []))]  # no path can match
        return alts[0] if len(alts) == 1 else [(BRANCH, (None, alts))]

    def _call_number(self, target: int | str, pos: int) -> int:
        """The group number a subroutine call of *target* (a number, or a
        name: its first group) calls, from the groups of the first pass."""
        known = self._known or self
        if isinstance(target, str):
            numbers = [n for n, name in known._group_numbers.items() if name == target]
            if not numbers:
                raise self._error("reference to non-existent subpattern", pos)
            return min(numbers)
        if target not in known._group_starts:
            raise self._error("reference to non-existent subpattern", pos)
        return target

    def _subroutine_call(self, target: int | str, pos: int) -> list:
        """PCRE's subroutine call of group *target* (a number or name) at
        *pos*: the group's content, parsed again at the call under the
        flags of the group (``(?i:(a))(?1)`` matches ``aA``).  A call of a
        group that is open (recursion, ``(a(?1))``) raises PatternError.
        In the first pass the call is empty; the second inlines it."""
        if target == 0:
            raise self._error("recursive subroutine call is not supported", pos)
        if self._known is None:
            self._calls.append((target, pos))
            return []
        number = self._call_number(target, pos)
        if self._in_define:
            return []  # the DEFINE group is dropped: only its calls count
        if number in self._open_groups:
            raise self._error("recursive subroutine call is not supported", pos)
        start, flags = self._known._group_starts[number]
        self._expanded += self._known._group_ends[number] - start
        if self._expanded > _MAX_CALL_EXPANSION:
            raise self._error("subroutine calls expand to a too long pattern", pos)
        saved = (
            self.pos, self.flags, self._ncaptures, self._named, dict(self._group_numbers),
            self._lookaround,
        )
        # A "\K" of the group is allowed in a call from a look-around.
        self.pos, self.flags, self._lookaround = start, flags, 0
        self._ncaptures = number  # the content's groups are numbered from number + 1
        self._open_groups.append(number)
        self._calling += 1
        try:
            items = self._regex()
        finally:
            self._calling -= 1
            self._open_groups.pop()
            (
                self.pos, self.flags, self._ncaptures, self._named, self._group_numbers,
                self._lookaround,
            ) = saved
        runtime = IGNORECASE | DOTALL | CASELESS_RESTRICT
        return [(FLAGS, (flags & runtime, runtime & ~flags, items))]

    def _resolve_backrefs(self, items: list) -> list:
        """Replace Oniguruma's back-references ``\\n``.

        Supported is a back-reference to a group that matches one character
        of a few (a literal, a bracket class of literals and ranges or an
        alternation of those), not under (?i), that comes after the group
        in the same sequence (maybe nested): ``(C)R`` becomes the
        alternation of ``c R'`` over the characters c of C, where R' is R
        with ``\\n`` replaced by c.  All groups together expand to at most
        :data:`_MAX_BACKREF_EXPANSION` alternatives.
        """
        for n, pos, ignorecase in self._backrefs:
            if self._named:
                raise self._error("numbered backref/call is not allowed (use name)", pos)
            if n > self._ncaptures:
                raise self._error("invalid backref number/name", pos)
            node, group_ignorecase = self._captures[n]
            if ignorecase or group_ignorecase or _char_set(node[1][2]) is None:
                raise self._error(_BACKREF_UNSUPPORTED, pos)
        refs = {n for n, _, _ in self._backrefs}
        expansion = 1
        for n in refs:
            expansion *= len(_char_set(self._captures[n][0][1][2]) or ())
        if expansion > _MAX_BACKREF_EXPANSION:
            raise self._error(
                f"back-references expand to more than {_MAX_BACKREF_EXPANSION} alternatives",
                self._backrefs[0][1],
            )
        nodes = {id(self._captures[n][0]): n for n in refs}
        result = _expand_backrefs(items, nodes)
        left = _first_backref(result)
        if left is not None:
            raise self._error(_BACKREF_UNSUPPORTED, left)
        return result

    # -- verbose-mode helpers ------------------------------------------------

    @property
    def _onig(self) -> bool:
        return bool(self.flags & ONIGURUMA)

    @property
    def _pcre(self) -> bool:
        return bool(self.flags & PCRE)

    @property
    def _unicode_classes(self) -> bool:
        return bool(self.flags & UNICODE_CLASSES)

    @property
    def _syntax(self) -> str:
        return "oniguruma" if self._onig else "pcre" if self._pcre else "re2"

    def _skip_verbose(self) -> None:
        """When VERBOSE is active, skip whitespace and ``#`` comments; in
        Oniguruma and PCRE syntax skip ``(?#...)`` comments."""
        while (self._onig or self._pcre) and self.source.startswith("(?#", self.pos):
            # The comment ends at the first ")" (Oniguruma: that is not
            # escaped; PCRE: "\\" is no escape here).
            start = self.pos
            self.pos += 3
            while not self._at_end and self._peek() != ")":
                if self._advance() == "\\" and self._onig and not self._at_end:
                    self._advance()
            if self._at_end:
                raise self._error("end pattern in group", start)
            self._advance()
        if not (self.flags & VERBOSE):
            return
        while not self._at_end:
            ch = self._peek()
            if (self._onig or self._pcre) and self.source.startswith("(?#", self.pos):
                self._skip_verbose()
            elif ch is not None and ch in (
                _PCRE_VERBOSE_SPACE if self._pcre else " \t\n\r\v\f"
            ):
                self._advance()
            elif ch == "#":
                # The comment ends after a newline (PCRE: of its convention).
                chars = _PCRE_NEWLINES[self._newline] if self._pcre else [(0x0A, 0x0A)]
                while not self._at_end:
                    if chars is None and self.source.startswith("\r\n", self.pos):
                        self.pos += 2
                        break
                    code = ord(self._advance())
                    if chars and any(lo <= code <= hi for lo, hi in chars):
                        break
            else:
                break

    # -- grammar -------------------------------------------------------------

    def _regex(self, branch_reset: bool = False, split: bool = False) -> list:
        """``regex → branch ('|' branch)*``

        An inline ``(?flags)`` directive applies up to the end of the
        enclosing group, including the alternatives that follow it (as in
        re2 and PCRE).  The parser resolves this scoping itself: every
        flag change is emitted as a ``FLAGS`` node that wraps exactly the
        items it applies to, so the AST carries no free-standing flag nodes.
        """
        entry_flags = self.flags
        first_capture = self._ncaptures
        branches = [self._branch()]
        last_capture = self._ncaptures
        while self._peek() == "|":
            self._advance()
            branch_flags = self.flags
            if branch_reset:  # PCRE's "(?|...)"
                last_capture = max(last_capture, self._ncaptures)
                self._ncaptures = first_capture
            branch = self._branch()
            if branch_flags != entry_flags:
                add = branch_flags & ~entry_flags
                delete = entry_flags & ~branch_flags
                branch = [(FLAGS, (add, delete, branch))]
            branches.append(branch)
        self.flags = entry_flags
        self._ncaptures = max(last_capture, self._ncaptures)
        if split:  # the alternatives themselves
            return branches
        if len(branches) == 1:
            return branches[0]
        return [(BRANCH, (None, branches))]

    def _branch(self) -> list:
        """``branch → piece*``"""
        items: list = []
        self._skip_verbose()
        while not self._at_end and self._peek() not in ("|", ")"):
            result = self._piece()
            if isinstance(result, _FlagDirective):
                # The directive covers the rest of this branch.
                rest = self._branch()
                items.append((FLAGS, (result.add, result.delete, rest)))
                break
            if isinstance(result, list):
                items.extend(result)
            else:
                items.append(result)
            self._skip_verbose()
        return items

    def _piece(self):
        """``piece → atom quantifier?``

        Returns a single ``tuple`` or a ``list`` of tuples when a
        non-capturing group is inlined.
        """
        atom_pos = self.pos
        atom_result = self._atom()
        if isinstance(atom_result, _FlagDirective):
            pos = self.pos
            if self._quantifier() is not None:
                raise self._error("nothing to repeat", pos)
            return atom_result
        if isinstance(atom_result, _Keep):
            pos = self.pos
            if self._quantifier() is not None:
                raise self._error("quantifier does not follow a repeatable item", pos)
            return atom_result
        if isinstance(atom_result, _Quoted) and not atom_result:
            # An empty "\Q\E" is no atom: "\Q\E*" has nothing to repeat.
            pos = self.pos
            if self._quantifier() is not None:
                raise self._error("nothing to repeat", pos)
            return atom_result
        # Free-spacing mode allows blanks and comments before a quantifier
        # ("(?x)a *" is "a*", as in PCRE and Python).
        self._skip_verbose()
        while self.source.startswith("\\Q\\E", self.pos) or (
            self._pcre and self.source.startswith("\\E", self.pos)
        ):
            self.pos += 4 if self.source[self.pos + 1] == "Q" else 2  # "a\Q\E{2}" is "a{2}"
            self._skip_verbose()
        quant = self._quantifier()
        if quant is None:
            return atom_result
        self._skip_verbose()
        op, lo, hi, lazy = quant
        if self._onig:
            # Oniguruma repeats a repeat: "a**" is "(?:a*)*", "a{2}?" is
            # "(?:a{2})?" (not lazy), "a{2,3}+" is "(?:a{2,3})+".
            items = atom_result if isinstance(atom_result, list) else [atom_result]
            if len(items) == 1 and items[0][0] in (AT, LOOKAHEAD, LOOKBEHIND):
                raise self._error("target of repeat operator is invalid", self.pos - 1)
            node = self._onig_repeat(quant, items)
            while (quant := self._quantifier()) is not None:
                node = self._onig_repeat(quant, node if isinstance(node, list) else [node])
                self._skip_verbose()
            return node
        if self._pcre and (
            self.source[atom_pos] in "^$"
            or self.source.startswith("\\Z", atom_pos)
            or (
                self.source.startswith("(*", atom_pos)
                and not self._pcre_alpha_group(atom_pos)
            )
            or (isinstance(atom_result, tuple) and atom_result[0] is AT)
        ):
            # PCRE repeats a look-around but no other assertion ("$*").
            raise self._error("quantifier does not follow a repeatable item", atom_pos)
        pos = self.pos
        if self._quantifier() is not None:
            # re2 rejects a repeat of a repeat ("a**", "a*{2}"); taking
            # "{2}" as literal text would silently change the pattern.
            raise self._error("bad repetition operator", pos)
        head: list = []
        if isinstance(atom_result, _Quoted):
            # "\Qab\E*" repeats the "b" only.
            *head, last = atom_result
            body = [last]
        elif atom_result == (GRAPHEME, None) and op is not _POSSESSIVE:
            body = [(GRAPHEME, REPEATED)]  # a possessive one gives nothing back
        else:
            body = atom_result if isinstance(atom_result, list) else [atom_result]
        if op is _POSSESSIVE:  # PCRE
            body = self._untracked_sets(body, True)
            return [*head, self._first_node(self._possessive(lo, hi, body, lazy))]
        node = (op, (lo, hi, body, lazy))
        return [*head, node] if head else node

    def _possessive(self, lo: int, hi: int, body: list, pos: int) -> list:
        """PCRE's possessive repeat ``X{lo,hi}+`` of *body* X.

        Supported when all matches of X from one position end at one place
        (:func:`_one_end`: one length, or ``\\X``): then every iteration
        ends at the same place, so the repeat takes all
        it can and then no X follows: ``X*+`` is ``X*(?!X)``, ``X{lo,hi}+``
        is ``X{hi}`` or fewer and then no X.  A fixed count, or an X that
        matches the empty string only, gives nothing back to take: there
        the repeat is a greedy one.
        """
        width = _char_width(body, False, multi_folds=False)
        if not _one_end(body):
            raise self._error(
                "possessive quantifier is only supported of a group whose matches "
                "have one length (or of \\X)",
                pos,
            )
        if lo == hi or width == 0:
            return [(REPEAT, (lo, hi, body, False))]
        if _has_start_anchor(body):
            raise self._error(
                "start anchor or word boundary inside a possessive repeat is not supported",
                pos,
            )
        one = body
        while len(one) == 1 and one[0][0] is FLAGS:
            one = one[0][1][2]
        # \X matches where any character follows (no look-behind inside).
        not_x = (LOOKAHEAD, (True, [(FLAGS, (DOTALL, 0, [(ANY, None)]))]
                             if len(one) == 1 and one[0][0] is GRAPHEME else body))
        if hi == MAXREPEAT:
            return [(REPEAT, (lo, hi, body, False)), not_x]
        return [(BRANCH, (None, [
            [(REPEAT, (hi, hi, body, False))],
            [(REPEAT, (lo, hi - 1, body, False)), not_x],
        ]))]

    def _onig_repeat(self, quant: tuple, items: list):
        """The repeat of *items* by an Oniguruma quantifier.

        A possessive quantifier of one character X is a greedy one that
        ends where X cannot go on: ``X*+`` is ``X*(?!X)``, ``X++`` is
        ``X+(?!X)`` and ``X?+`` is ``(?:X|(?!X))``."""
        op, lo, hi, last = quant  # last: lazy, or the position of a possessive
        if op is not _POSSESSIVE:
            return (op, (lo, hi, items, last))
        one = items
        while len(one) == 1 and one[0][0] is FLAGS:  # "\p{L}", a capture
            one = one[0][1][2]
        if not (len(one) == 1 and one[0][0] in (LITERAL, IN, CATEGORY, UNICODE_PROPERTY, ANY)):
            raise self._error(
                "possessive quantifier is only supported on one character or class", last
            )
        not_x = (LOOKAHEAD, (True, items))
        if hi == 1:
            return [(BRANCH, (None, [items, [not_x]]))]
        return [(REPEAT, (lo, hi, items, False)), not_x]

    def _atom(self):
        """Parse a single atom.

        Returns a ``tuple`` (normal node) or a ``list`` of tuples (inlined
        non-capturing group content).
        """
        ch = self._peek()
        if ch is None:
            raise self._error("unexpected end of pattern")
        if ch == "(":
            if self._pcre and self.source.startswith("(*", self.pos):
                if self._pcre_alpha_group(self.pos):
                    return self._pcre_alpha()
                return self._pcre_verb()
            return self._group()
        if ch == "[":
            if self._pcre and self.source.startswith(("[[:<:]]", "[[:>:]]"), self.pos):
                return self._word_edge()
            return self._char_class()
        if ch == ".":
            self._advance()
            if self._newline != "LF" and not self.flags & DOTALL:
                return self._not_newline()
            return (ANY, None)
        if ch == "^":
            self._advance()
            if self._onig:
                return (AT, AT_BEGINNING_LINE_ONIG)
            if self.flags & MULTILINE:
                if self._pcre:
                    # PCRE: not after a newline that ends the input.
                    at_end = (LOOKAHEAD, (True, [(AT, AT_END_STRING)]))
                    line = [(AT, AT_BEGINNING_LINE), at_end]
                    if self._newline != "LF":  # after a newline
                        after = [(BRANCH, (None, [self._newline_char()]))]
                        line = [(LOOKBEHIND, (False, after)), at_end]
                    return (BRANCH, (None, [[(AT, AT_BEGINNING_STRING)], line]))
                return (AT, AT_BEGINNING_LINE)
            return (AT, AT_BEGINNING)
        if ch == "$":
            self._advance()
            if self._newline != "LF":
                if self.flags & MULTILINE:  # before a newline or at the end
                    branches = [self._newline_char(), [(AT, AT_END_STRING)]]
                    return (LOOKAHEAD, (False, [(BRANCH, (None, branches))]))
                return self._pcre_end()
            if self.flags & (MULTILINE | ONIGURUMA):
                return (AT, AT_END_LINE)
            if self._pcre:
                return self._pcre_end()
            return (AT, AT_END)
        if ch == "\\":
            return self._escape()
        if ch in "*+?":
            raise self._error("nothing to repeat")
        # Literal character (includes ``{``, ``}``, and anything else).
        self._advance()
        return (LITERAL, ord(ch))

    # -- groups --------------------------------------------------------------

    def _group(self):
        start_pos = self.pos
        self._advance()  # consume '('

        if self._peek() == "?":
            self._advance()  # consume '?'
            ch = self._peek()

            if ch == ":":
                self._advance()
                items = self._regex()
                if self._peek() != ")":
                    raise self._error(
                        "missing ), unterminated subpattern", start_pos
                    )
                self._advance()
                return items  # inline the content

            if self._pcre and _PCRE_CALL_NUMBER.match(self.source, self.pos):
                return self._call_group(")", start_pos)
            if self._pcre and self.source.startswith("R)", self.pos):
                raise self._error("recursive subroutine call is not supported", start_pos)

            if ch == "&" and self._pcre:
                self._advance()
                return self._call_group(")", start_pos, name_only=True)

            if ch == "P" and not self._onig:
                self._advance()
                return self._named_group_P(start_pos)

            if ch == "C" and self._pcre:
                self._advance()
                return self._callout(start_pos)

            if ch == "'" and (self._onig or self._pcre):
                self._advance()
                return self._named_group_common(start_pos, "'")

            if ch == "|" and self._pcre:
                # Branch reset: each alternative numbers its captures from
                # the same number on (a non-capturing group otherwise).
                self._advance()
                items = self._regex(branch_reset=True)
                if self._peek() != ")":
                    raise self._error("missing ), unterminated subpattern", start_pos)
                self._advance()
                return items

            if ch in ("=", "!"):
                self._advance()
                return self._lookahead(ch == "!", start_pos)

            if ch == ">" and (self._onig or self._pcre):
                self._advance()
                return self._atomic(start_pos)

            if ch == "<":
                self._advance()
                if self._peek() in ("=", "!"):
                    if not (self._onig or self._pcre):
                        raise self._error("look-behind is not supported", start_pos)
                    negate = self._peek() == "!"
                    self._advance()
                    return self._lookbehind(negate, start_pos)
                return self._named_group_angle(start_pos)

            if ch is not None and ch in self._flag_chars + ("-^" if self._pcre else "-"):
                return self._flag_group(start_pos)
            if ch == ")" and not self._onig:
                # "(?)" is an empty flag group in re2.
                self._advance()
                return _FlagDirective(0, 0)

            if ch == "(" and self._pcre:
                return self._conditional(start_pos)
            if ch == "[" and self._pcre:
                self._advance()
                return self._extended_class(start_pos)

            # Unknown extension — e.g. ``(?<...)``, ``(?U)``
            raise self._error(
                f"unknown extension ?{ch if ch is not None else ''}", start_pos + 1
            )

        # Capturing group: captures do not exist in the automaton, so the
        # content is inlined like a non-capturing group.
        if self._pcre and self.flags & NO_AUTO_CAPTURE:
            items = self._regex()
            if self._peek() != ")":
                raise self._error("missing ), unterminated subpattern", start_pos)
            self._advance()
            return items
        self._ncaptures += 1
        number = self._ncaptures
        ignorecase = bool(self.flags & IGNORECASE)
        items = self._group_content(number)
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        node = self._capture(self._group_end(items, number))
        if self._onig:
            self._captures[number] = (node, ignorecase)
        return node

    def _group_end(self, items: list, number: int) -> list:
        """The content *items* of capture group *number*, followed by the
        mark that it is set when a condition may test it (not in a
        subroutine call: PCRE resets its captures after the call)."""
        if self._marks and not self._calling:
            return [*items, (GROUP_SET, number)]
        return items

    def _untracked_sets(self, items: list, keep: bool) -> list:
        """*items* (an atomic group, a possessive repeat, a look-around)
        without the marks of the groups they set; a condition on these
        groups is not supported when *keep* (they stay set: not after a
        negative look-around)."""
        found: set[int] = set()
        items = _strip_sets(items, found)
        if keep:
            self._untracked |= found
        return items

    def _group_content(self, number: int) -> list:
        """The content of capture group *number*, up to its ``)``; records
        where it starts and ends, for subroutine calls of the group."""
        self._group_starts.setdefault(number, (self.pos, self.flags))
        self._open_groups.append(number)
        items = self._regex()
        self._open_groups.pop()
        self._group_ends.setdefault(number, self.pos)
        return items

    def _call_target(self, text: str, pos: int, name_only: bool = False) -> int | str:
        """The group a subroutine call names by *text*: a number, relative
        with a sign (``-1`` is the last group opened before the call, ``+1``
        the next one), or a name (only a name with *name_only*: ``(?&``,
        ``(?P>``)."""
        if not name_only and (match := _re.fullmatch(r"([+-]?)(\d+)", text)):
            sign, number = match.group(1), int(match.group(2))
            if sign and number == 0:
                raise self._error("a relative value of zero is not allowed", pos)
            if sign == "-":
                number = self._ncaptures + 1 - number
                if number <= 0:
                    raise self._error("reference to non-existent subpattern", pos)
            elif sign == "+":
                number += self._ncaptures
            return number
        if not _is_group_name(text) or text[0].isdigit():
            raise self._error("subpattern name expected", pos)
        return text

    def _call_group(self, close: str, start_pos: int, name_only: bool = False) -> list:
        """A subroutine call up to *close* (``(?&name)``, ``\\g<1>``), the
        name or number at :attr:`pos`."""
        end = self.source.find(close, self.pos)
        if end < 0:
            raise self._error(f"missing {close}, unterminated name", self.pos)
        target = self._call_target(self.source[self.pos : end], self.pos, name_only)
        self.pos = end + 1
        return self._subroutine_call(target, start_pos)

    def _capture(self, items: list):
        """The content of a capturing group.

        Oniguruma folds a run of literals ("ss" matches "ß" under (?i)) but
        not across a capture's edge, so there the content stays a node of
        its own; elsewhere it is inlined.
        """
        return (FLAGS, (0, 0, items)) if self._onig else items

    def _lookahead(self, negate: bool, start_pos: int):
        """Parse the body of ``(?=...)`` / ``(?!...)``."""
        return self._lookahead_node(negate, self._lookahead_body(start_pos), start_pos, not negate)

    def _lookahead_body(self, start_pos: int) -> list:
        """The items of a look-ahead's body, up to and over its ``)``."""
        self._lookaround += 1
        items = self._regex()
        self._lookaround -= 1
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        return items

    def _lookahead_node(self, negate: bool, items: list, start_pos: int, keep: bool):
        """The node of ``(?=items)`` / ``(?!items)`` (*keep*: see
        :meth:`_untracked_sets`).  PCRE: assertions at the start of the
        body look at this position and move out of the look-ahead
        (``(?=^a)`` is ``^(?=a)``, ``(?!^a)`` is ``(?<!^)|^(?!a)``)."""
        items = self._untracked_sets(items, keep)
        if not _has_start_anchor(items):
            return (LOOKAHEAD, (negate, items))
        nodes = _hoisted_lookahead(negate, items) if self._pcre else None
        if nodes is None:
            raise self._error(
                "start anchor or word boundary inside look-ahead is not supported", start_pos
            )
        return (FLAGS, (0, 0, nodes))

    def _atomic(self, start_pos: int):
        """Parse the body of an atomic group ``(?>X)``: PCRE's goes to
        :meth:`_pcre_atomic`, Oniguruma's is lowered here.

        Supported where it needs no backtracking control: when all matches
        of X have the same number of characters, the one end it can have
        is the end of any match, so it is ``(?:X)``; a greedy repeat of
        one character takes all it can (``(?>X*)`` is ``X*+``); and a lazy
        repeat of a group of one length stops after ``X{n}`` (any group
        with n = 0: the empty string).
        """
        ignorecase = bool(self.flags & IGNORECASE)
        items = self._regex()
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        if self._pcre:
            return self._pcre_atomic(items, start_pos)
        if _char_width(items, ignorecase) is not None:
            return self._capture(items)
        one = items
        while len(one) == 1 and one[0][0] is FLAGS and one[0][1][:2] == (0, 0):  # a capture
            one = one[0][1][2]
        if len(one) == 1 and one[0][0] is REPEAT:
            lo, hi, body, lazy = one[0][1]
            width = _char_width(body, ignorecase)
            if lazy and (width is not None or lo == 0):
                # Its first match: X{lo}, of one length (none for lo 0).
                return [(REPEAT, (lo, lo, body, False))] if lo else []
            if not lazy and width == 1:
                # As many as there are, up to hi: X{lo,} is X*+ (then no X
                # follows), X{lo,hi} is hi of them or fewer and then no X.
                not_x = (LOOKAHEAD, (True, body))
                if hi == MAXREPEAT:
                    return [(REPEAT, (lo, hi, body, False)), not_x]
                return [(BRANCH, (None, [
                    [(REPEAT, (hi, hi, body, False))],
                    [(REPEAT, (lo, hi - 1, body, False)), not_x],
                ]))]
        raise self._error(
            "atomic group is only supported of matches of one length "
            "or of one repeated character",
            start_pos,
        )

    def _pcre_atomic(self, items: list, start_pos: int) -> list:
        """PCRE's atomic group ``(?>X)``: the first match of X, where that
        needs no backtracking control (PCRE2 has no folds to several
        characters):

        * all matches of X have one length, or end at one place
          (:func:`_one_end`): ``(?:X)``;
        * a greedy repeat of a group of one length: the possessive repeat
          (:meth:`_possessive`);
        * a lazy repeat of a group of one length, or with minimum 0: its
          first match, ``X{lo}``;
        * alternatives, each of them one of these: the first that matches,
          ``(?>A|B)`` is ``(?>A)|(?!A)(?>B)``.
        """
        lowered = self._first_match(self._untracked_sets(items, True), start_pos)
        if lowered is None:
            raise self._error(
                "atomic group is only supported of matches of one length (or \\X), "
                "of a repeat of these or of alternatives of these",
                start_pos,
            )
        return [self._first_node(lowered)]

    def _first_node(self, items: list) -> tuple:
        """*items*, the first match of what they replace, as one node that
        :meth:`_first_match` keeps as it is (``(?>(?>a+)|b)``)."""
        node = (FLAGS, (0, 0, items))
        self._first_nodes[id(node)] = node
        return node

    def _first_match(self, items: list, pos: int) -> list | None:
        """The first match of *items* as :meth:`_pcre_atomic` lowers it,
        or None."""
        if _one_end(items):
            return items
        one, flags = items, []
        while len(one) == 1 and one[0][0] is FLAGS and id(one[0]) not in self._first_nodes:
            add, delete, one = one[0][1]
            flags.append((add, delete))
        result = self._first_match_one(one, pos)
        if result is None:
            return None
        for add, delete in reversed(flags):  # inline flags: "(?i)a+|b"
            result = [(FLAGS, (add, delete, result))]
        return result

    def _first_match_one(self, one: list, pos: int) -> list | None:
        fixed = _one_end
        if len(one) != 1:
            return None
        op, val = one[0]
        if id(one[0]) in self._first_nodes:
            return one
        if op is REPEAT:
            lo, hi, body, lazy = val
            if lazy and (fixed(body) or lo == 0):
                return [(REPEAT, (lo, lo, body, False))] if lo else []
            if not lazy and fixed(body):
                if lo != hi and _has_start_anchor(body):
                    raise self._error(
                        "start anchor or word boundary inside an atomic group is not supported",
                        pos,
                    )
                return self._possessive(lo, hi, body, pos)
        if op is BRANCH:
            branches = val[1]
            firsts = [self._first_match(b, pos) for b in branches]
            if any(f is None for f in firsts):
                return None
            if any(_has_start_anchor(b) for b in branches[:-1]):
                raise self._error(
                    "start anchor or word boundary inside an atomic group is not supported",
                    pos,
                )
            return [(BRANCH, (None, [
                [*((LOOKAHEAD, (True, prev)) for prev in branches[:i]), *first]
                for i, first in enumerate(firsts)
            ]))]
        return None

    def _lookbehind(self, negate: bool, start_pos: int):
        """Parse the body of ``(?<=...)`` / ``(?<!...)`` (Oniguruma, PCRE).

        Only one character (also alternatives of one character each) or
        one anchor is supported.  A look-behind of an anchor is the anchor
        itself, and ``(?<!\\b)`` is ``\\B``.  In PCRE an empty look-behind
        always holds, a negative one never; ``(?<=X)`` of another assertion
        *X* (``$``, ``\\Z``, multi-line ``^``) is *X*, ``(?<!X)`` is
        ``(?!X)``.
        """
        self._lookaround += 1
        items = self._regex()
        self._lookaround -= 1
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        items = self._untracked_sets(items, not negate)
        one = items
        while len(one) == 1 and one[0][0] is FLAGS:  # "\p{L}", a capture
            one = one[0][1][2]
        if self._pcre and not one:  # "(?<=)" always holds, "(?<!)" never
            return (LOOKAHEAD, (True, [])) if negate else []
        if len(one) == 1 and one[0][0] is AT:
            anchor = one[0][1]
            if not negate:
                return one[0]
            if anchor in _NEGATED_BOUNDARY:
                return (AT, _NEGATED_BOUNDARY[anchor])
            return (LOOKBEHIND, (True, one))
        if self._pcre and all(_zero_width(node) for node in one):
            # An assertion X looks at this position: "(?<=X)" is X, and
            # "(?<!X)" is "(?!X)".
            if not negate:
                return items
            nodes = _hoisted_lookahead(True, items)
            if nodes is None:
                raise self._error(
                    "start anchor or word boundary inside look-ahead is not supported",
                    start_pos,
                )
            return (FLAGS, (0, 0, nodes))
        if not (len(one) == 1 and _one_character(one[0])):
            sequences = _lookbehind_sequences(items) if self._pcre else None
            if sequences is None:
                raise self._error(
                    "look-behind is only supported of one character or anchor"
                    + (", or of bounded alternatives of characters" if self._pcre else ""),
                    start_pos,
                )
            return (LOOKBEHIND, (negate, [(BRANCH, (None, sequences))]))
        return (LOOKBEHIND, (negate, items))

    def _named_group_P(self, start_pos: int):
        """Parse ``(?P<name>...)`` and PCRE's call ``(?P>name)``."""
        if self._peek() == ">" and self._pcre:
            self._advance()
            return self._call_group(")", start_pos, name_only=True)
        if self._peek() != "<":
            c = self._peek() or ""
            raise self._error(f"unknown extension ?P{c}", start_pos + 1)
        self._advance()  # consume '<'
        return self._named_group_common(start_pos)

    def _named_group_angle(self, start_pos: int):
        """Parse ``(?<name>...)``."""
        return self._named_group_common(start_pos)

    def _named_group_common(self, start_pos: int, close: str = ">"):
        """Parse the common ``<name>...`` part of a named group (after the
        opening ``<``, or ``'`` for ``(?'name'...)`` of Oniguruma and PCRE)."""

        name_start = self.pos
        while not self._at_end and self._peek() != close:
            self._advance()
        if self._at_end:
            raise self._error(f"missing {close}, unterminated name", name_start)
        name = self.source[name_start : self.pos]
        if not _is_group_name(name):
            raise self._error("bad capture group name", name_start)
        if self._pcre:
            self._pcre_group_name(name, name_start)
        self._named = True
        self._advance()  # consume '>'

        if self._pcre:
            number = self._ncaptures
            items = self._group_end(self._group_content(number), number)
        else:
            items = self._regex()
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        return self._capture(items)

    def _pcre_group_name(self, name: str, pos: int) -> None:
        """Number PCRE's capture *name* (a named group is numbered too) and
        check it: a name starts with a non-digit, and groups of one number
        (``(?|(?<a>x)|(?<a>y))``) have one name.  Groups of other numbers
        may always share a name: PCRE2 allows that only with its DUPNAMES
        option or ``(?J)``, but a shared name does not change what matches
        (and the generator has no DUPNAMES option)."""
        if name[0].isdigit():
            raise self._error("subpattern name must start with a non-digit", pos)
        self._ncaptures += 1
        number = self._ncaptures
        if self._group_numbers.setdefault(number, name) != name:
            raise self._error(
                "different names for subpatterns of the same number are not allowed", pos
            )

    def _pcre_verb(self):
        """PCRE's ``(*FAIL)`` / ``(*F)`` (never matches) and
        ``(*MARK:name)`` / ``(*:name)`` (matches the empty string; the name
        is for the application).  Other verbs control backtracking and raise
        a :class:`PatternError`."""
        start = self.pos
        match = _PCRE_VERB.match(self.source, start)
        if match is None:
            raise self._error("(*VERB) not terminated", start)
        name, arg = match.groups()
        if name in ("FAIL", "F"):
            node = (LOOKAHEAD, (True, []))  # "(*F:name)" is "(*MARK:name)(*F)"
        elif name in ("MARK", "") and arg:
            node = []
        else:
            raise self._error(f"verb (*{name or ':'}) is not supported", start)
        self.pos = match.end()
        return node

    def _pcre_alpha_group(self, pos: int) -> str | None:
        """The name of PCRE's ``(*name:...)`` group at *pos* (an alpha
        assertion such as ``(*pla:``, or ``(*sr:``, ...), else ``None``
        (a verb ``(*NAME)`` / ``(*NAME:arg)``)."""
        match = _PCRE_ALPHA.match(self.source, pos)
        return match.group(1) if match else None

    def _conditional(self, start_pos: int) -> list:
        """PCRE's conditional group ``(?(C)Y|N)`` (``N`` may be left out:
        empty), the ``(`` of the condition *C* at :attr:`pos`.

        Supported conditions are a look-around assertion (also an alpha
        assertion ``(*pla:...)``, maybe after a callout): the group is
        ``C Y | C' N`` with *C'* the negated assertion, of which exactly one
        holds; and ``VERSION>=n.m`` / ``VERSION=n.m``, decided against
        :data:`_PCRE_VERSION` (``n.4`` is ``n.40``).  A group number or
        name, ``R`` or ``DEFINE`` raises :class:`PatternError`.
        """
        src = self.source
        cond_pos = self.pos
        if src.startswith("(DEFINE)", cond_pos):
            # Groups for subroutine calls only: matches the empty string.
            self.pos = cond_pos + len("(DEFINE)")
            self._in_define += 1
            branches = self._regex(split=True)
            self._in_define -= 1
            if len(branches) > 1:
                raise self._error("DEFINE subpattern contains more than one branch", start_pos)
            if self._peek() != ")":
                raise self._error("missing ), unterminated subpattern", start_pos)
            self._advance()
            return []
        if src.startswith(("(VERSION>", "(VERSION="), cond_pos):  # else a group name
            match = _PCRE_VERSION_COND.match(src, cond_pos + 1)
            if match is None:
                raise self._error("bad (?(VERSION...) condition", cond_pos)
            op, major, minor = match.groups()
            minor = minor or "0"
            version = (int(major), int(minor) * (10 if len(minor) == 1 else 1))
            holds = _PCRE_VERSION >= version if op == ">=" else _PCRE_VERSION == version
            self.pos = match.end()
            yes, no = self._conditional_branches(start_pos)
            return yes if holds else no
        if self._pcre and (match := _PCRE_GROUP_COND.match(src, cond_pos)):
            sign, number, *names = match.groups()
            group: int | str
            if number is None:
                group = next(name for name in names if name is not None)
            elif int(number) == 0:
                raise self._error(
                    "a relative value of zero is not allowed" if sign
                    else "invalid condition (?(0)",
                    cond_pos,
                )
            elif not sign:
                group = int(number)
            else:  # relative to the groups opened so far: -1 is the last
                group = (
                    self._ncaptures + int(number) if sign == "+"
                    else self._ncaptures - int(number) + 1
                )
            self.pos = match.end()
            self._group_tests.append(cond_pos)
            yes, no = self._conditional_branches(start_pos)
            return [(BRANCH, (None, [
                [(GROUP_TEST, (group, True, cond_pos)), *yes],
                [(GROUP_TEST, (group, False, cond_pos)), *no],
            ]))]
        if src.startswith("(?C", cond_pos):
            # A callout before the assertion: it only calls the application.
            self.pos = cond_pos + 3
            self._callout(cond_pos)
            cond_pos = self.pos
        opener = self._condition_assertion(cond_pos)
        if opener is None:
            raise self._error(
                "conditional group is only supported with a look-around, group or VERSION "
                "condition",
                start_pos,
            )
        kind, negate, body_pos = opener
        self.pos = body_pos
        if kind == "ahead":
            items = self._lookahead_body(cond_pos)
            conditions = [
                [self._lookahead_node(neg, items, cond_pos, not negate)]
                for neg in (negate, not negate)
            ]
        else:
            # A look-behind lowers to several forms: parse it again negated,
            # from the same state (group numbers and names).
            ncaptures, named = self._ncaptures, self._named
            group_numbers = dict(self._group_numbers)
            conditions = []
            for flip in (False, True):
                self._ncaptures, self._named = ncaptures, named
                self._group_numbers = dict(group_numbers)
                self.pos = body_pos
                node = self._lookbehind(negate ^ flip, cond_pos)
                conditions.append(node if isinstance(node, list) else [node])
        yes, no = self._conditional_branches(start_pos)
        return [(BRANCH, (None, [conditions[0] + yes, conditions[1] + no]))]

    def _condition_assertion(self, pos: int) -> tuple[str, bool, int] | None:
        """The look-around that starts at *pos*: ``(kind, negate, start
        of its body)`` with kind ``"ahead"`` or ``"behind"``, else None."""
        src = self.source
        for opener, kind, negate in (
            ("(?=", "ahead", False), ("(?!", "ahead", True),
            ("(?<=", "behind", False), ("(?<!", "behind", True),
        ):
            if src.startswith(opener, pos):
                return kind, negate, pos + len(opener)
        name = self._pcre_alpha_group(pos)
        if name is not None and _PCRE_ALPHA_GROUPS.get(name, ("atomic",))[0] != "atomic":
            kind, negate = _PCRE_ALPHA_GROUPS[name]
            return kind, negate, pos + len(name) + 3
        return None

    def _conditional_branches(self, start_pos: int) -> tuple[list, list]:
        """The yes and no branch of a conditional group, up to its ``)``."""
        branches = self._regex(split=True)
        if len(branches) > 2:
            raise self._error("conditional group contains more than two branches", start_pos)
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        return branches[0], branches[1] if len(branches) == 2 else []

    def _pcre_alpha(self):
        """PCRE's alpha assertions: ``(*pla:X)`` / ``(*positive_lookahead:X)``
        is ``(?=X)``, ``(*nla:X)`` ``(?!X)``, ``(*plb:X)`` ``(?<=X)``,
        ``(*nlb:X)`` ``(?<!X)``, ``(*atomic:X)`` ``(?>X)``.  Non-atomic
        assertions, script runs and ``(*scan_substring:`` raise a
        :class:`PatternError`."""
        start = self.pos
        name = self._pcre_alpha_group(start)
        if name not in _PCRE_ALPHA_GROUPS:
            raise self._error(f"group (*{name}:...) is not supported", start)
        kind, negate = _PCRE_ALPHA_GROUPS[name]
        self.pos += len(name) + 3
        if kind == "ahead":
            return self._lookahead(negate, start)
        if kind == "behind":
            return self._lookbehind(negate, start)
        return self._atomic(start)

    def _callout(self, start_pos: int) -> _Quoted:
        """PCRE's callout ``(?C)``, ``(?Cn)`` (n up to 255) or ``(?C"text")``
        (or the delimiters `` ` ' ^ % # $ ``, doubled inside; or ``{text}``).  It
        calls the application and matches the empty string; nothing follows
        it as a quantifier ("(?C1)+" has nothing to repeat)."""
        src = self.source
        ch = self._peek()
        if ch is not None and "0" <= ch <= "9":
            start = self.pos
            while not self._at_end and "0" <= self._peek() <= "9":
                self._advance()
            if int(src[start : self.pos]) > 255:
                raise self._error("number after (?C is greater than 255", start)
        elif ch is not None and ch in "`'\"^%#${":
            close = "}" if ch == "{" else ch
            self._advance()
            while True:
                if self._at_end:
                    raise self._error("missing terminating delimiter for callout", start_pos)
                if self._advance() == close:
                    if close == "}" or self._peek() != close:
                        break
                    self._advance()  # a doubled delimiter
        if self._peek() != ")":
            raise self._error("missing ) after (?C", start_pos)
        self._advance()
        return _Quoted([])

    def _flag_group(self, start_pos: int):
        """Parse ``(?flags)``, ``(?flags:...)`` and ``(?-flags:...)``."""
        add_flags, del_flags = self._parse_flag_spec()

        if self._peek() == ":":
            self._advance()
            old_flags = self.flags
            self._apply_parse_flags(add_flags, del_flags)
            items = self._regex()
            self.flags = old_flags
            if self._peek() != ")":
                raise self._error(
                    "missing ), unterminated subpattern", start_pos
                )
            self._advance()
            return (FLAGS, (add_flags, del_flags, items))

        if self._peek() == ")":
            self._advance()
            self._apply_parse_flags(add_flags, del_flags)
            return _FlagDirective(add_flags, del_flags)

        raise self._error("missing :", self.pos)

    def _parse_flag_spec(self) -> tuple[int, int]:
        """Parse the flag payload after ``(?`` and return ``(add, del)``."""
        add_flags = 0
        del_flags = 0
        removing = False
        saw_any = False
        saw_removed = False
        single_x = False
        caret = self._pcre and self._peek() == "^"
        if caret:
            # PCRE's "(?^...)" first unsets i, m, n, r, s and x.
            self._advance()
            del_flags = (
                IGNORECASE | MULTILINE | DOTALL | VERBOSE | VERBOSE_MORE | NO_AUTO_CAPTURE
                | CASELESS_RESTRICT
            )
            saw_any = True
        while not self._at_end:
            ch = self._peek()
            if ch == "-":
                if caret:
                    raise self._error("bad inline flags: - after ^", self.pos)
                if removing:
                    raise self._error("bad inline flags: repeated -", self.pos)
                removing = True
                self._advance()
                continue
            if ch is None or ch not in self._flag_chars:
                break
            self._advance()
            saw_any = True
            saw_removed = saw_removed or removing
            if ch == "a":  # PCRE: "(?a)", or one restriction "(?aD)"
                letter = self._peek()
                flag = _ASCII_LETTERS.get(letter or "", _ASCII_ALL)
                if letter in _ASCII_LETTERS:
                    self._advance()
            else:
                flag = self._flag_bit(ch)
            if self._pcre and ch == "x":
                more = self._peek() == "x"
                while self._peek() == "x":  # "(?xxx)" is "(?xx)"
                    self._advance()
                # "(?xx)" sets both, "(?-x)" and "(?-xx)" unset both, and a
                # group that sets x but no xx unsets xx (decided at its end).
                flag = VERBOSE | VERBOSE_MORE
                if not (more or removing):
                    single_x = True
                    flag = VERBOSE
            if removing:
                del_flags |= flag
                add_flags &= ~flag
            else:
                add_flags |= flag
                del_flags &= ~flag
        if single_x and not add_flags & VERBOSE_MORE:
            del_flags |= VERBOSE_MORE
        if not saw_any:
            raise self._error("missing flag", self.pos)
        if removing and not saw_removed and not self._pcre:
            # PCRE takes a trailing "-": "(?i-)" is "(?i)".
            raise self._error("bad inline flags: nothing after -", self.pos)
        return add_flags, del_flags

    @property
    def _flag_chars(self) -> str:
        """The inline flag letters: Oniguruma (Ruby) has no ``s`` and ``U``;
        PCRE also has ``J``, ``n``, ``a`` and ``r`` (and ``^`` first)."""
        return "imx" if self._onig else "imsxUJnar" if self._pcre else "imsxU"

    def _flag_bit(self, ch: str) -> int:
        """Map one inline flag character to its parser/compiler bit."""
        if ch == "i":
            return IGNORECASE
        if ch == "m":
            # Oniguruma's (Ruby's) "m" is dot-all; ^ and $ always see lines.
            return DOTALL if self._onig else MULTILINE
        if ch == "s":
            return DOTALL
        if ch == "x":
            return VERBOSE
        if ch == "U":
            return UNGREEDY
        if ch == "n":
            return NO_AUTO_CAPTURE
        if ch == "r":
            return CASELESS_RESTRICT
        if ch == "J":
            # PCRE: duplicate names (allowed anyway): changes nothing.
            return 0
        raise ValueError(f"unsupported flag: {ch}")

    def _newline_char(self) -> list:
        """A character that is a newline on its own (``"\\r\\n"`` with CRLF):
        what PCRE's multi-line ``^`` looks behind and ``$`` ahead for."""
        chars = _PCRE_NEWLINES[self._newline]
        return _CRLF if chars is None else [(IN, [(RANGE, r) for r in chars])]

    def _pcre_end(self) -> tuple:
        """PCRE's ``$`` (not multi-line) and ``\\Z``: the end of the input or
        before a final newline, ``(?=\\n?\\z)``."""
        if self._newline == "LF":
            newline = [(LITERAL, 10)]
        elif self._newline.startswith("ANY"):  # "\r\n" or one character
            newline = [(BRANCH, (None, [_CRLF, self._newline_char()]))]
        else:
            newline = self._newline_char()
        return (LOOKAHEAD, (False, [(REPEAT, (0, 1, newline, False)), (AT, AT_END_STRING)]))

    def _not_newline(self) -> tuple:
        """PCRE's ``.`` (not dot-all) and ``\\N``: a character that does not
        start a newline (with CRLF, a ``"\\r"`` not before ``"\\n"``)."""
        chars = _PCRE_NEWLINES[self._newline]
        if chars is None:
            not_cr = [(IN, [(NEGATE, None), (LITERAL, 13)])]
            lone_cr = [(LITERAL, 13), (LOOKAHEAD, (True, [(LITERAL, 10)]))]
            return (BRANCH, (None, [not_cr, lone_cr]))
        return (IN, [(NEGATE, None), *[(RANGE, r) for r in chars]])

    def _apply_parse_flags(self, add_flags: int, del_flags: int) -> None:
        """Apply parser-visible flags so later tokens parse under the new mode."""
        self.flags = (self.flags | add_flags) & ~del_flags

    # -- quantifiers ---------------------------------------------------------

    def _quantifier(self):
        """Parse a quantifier: ``(REPEAT, min, max, lazy)``, a possessive
        ``(_POSSESSIVE, min, max, position)`` (Oniguruma and PCRE) or
        ``None``."""
        ch = self._peek()
        if ch is not None and ch in "*+?":
            pos = self.pos
            self._advance()
            lo, hi = {"*": (0, MAXREPEAT), "+": (1, MAXREPEAT), "?": (0, 1)}[ch]
            marked = self._lazy_mark()
            if (self._onig or self._pcre) and not marked and self._peek() == "+":
                self._advance()  # "a++" is possessive, also under "(?U)"
                return (_POSSESSIVE, lo, hi, pos)
            return (REPEAT, lo, hi, marked != bool(self.flags & UNGREEDY))
        if ch == "{":
            return self._bounded_quantifier()
        return None

    def _lazy(self) -> bool:
        """Consume an optional ``?`` after a quantifier; return laziness.

        ``(?U)`` swaps the meaning: quantifiers are lazy unless marked.
        """
        return self._lazy_mark() != bool(self.flags & UNGREEDY)

    def _lazy_mark(self) -> bool:
        """Consume an optional ``?`` after a quantifier; whether there was one."""
        if self._pcre:
            self._skip_verbose()  # PCRE: "(?x)a+ ?" is "a+?"
        marked = self._peek() == "?"
        if marked:
            self._advance()
        return marked

    def _bounded_quantifier(self):
        """Try to parse ``{m}``, ``{m,}``, ``{m,n}``.

        Returns ``None`` (and backtracks) when the braces do not form a
        valid quantifier.
        """
        if self._pcre:
            return self._pcre_bounded_quantifier()
        saved = self.pos
        self._advance()  # consume '{'

        m_str = ""
        while not self._at_end and self._peek().isdigit():
            m_str += self._advance()

        # Oniguruma: "{,n}" is "{0,n}" ("{,}" stays literal text).
        if not m_str and not (self._onig and self._peek() == ","):
            self.pos = saved
            return None

        m = int(m_str or "0")
        if m >= MAXREPEAT:
            raise self._error("the repetition number is too large", saved)

        if self._peek() == "}":
            self._advance()
            if self._onig:
                # "a{2}?" is "(?:a{2})?" and "a{2}+" is "(?:a{2})+": the
                # caller parses the "?" / "+" as a repeat of this repeat.
                return (REPEAT, m, m, False)
            return (REPEAT, m, m, self._lazy())

        if self._peek() == ",":
            self._advance()
            n_str = ""
            while not self._at_end and self._peek().isdigit():
                n_str += self._advance()

            if self._peek() == "}" and (m_str or n_str):
                self._advance()
                n = MAXREPEAT
                if n_str:
                    n = int(n_str)
                    if n >= MAXREPEAT:
                        raise self._error("the repetition number is too large", saved)
                    if n < m:
                        raise self._error("bad repetition operator: min greater than max", saved)
                return (REPEAT, m, n, self._lazy())

        # Not a valid quantifier — backtrack.
        self.pos = saved
        return None

    def _pcre_bounded_quantifier_at(self) -> bool:
        """True when a PCRE ``{m,n}`` quantifier starts at the current
        position (nothing consumed)."""
        match = _PCRE_BRACES.match(self.source, self.pos)
        return match is not None and bool(match.group(1) or match.group(3))

    def _pcre_bounded_quantifier(self):
        """PCRE's ``{m}``, ``{m,}``, ``{m,n}`` and ``{,n}`` (blanks around the
        numbers allowed), or ``None`` (literal text)."""
        if not self._pcre_bounded_quantifier_at():
            return None
        match = _PCRE_BRACES.match(self.source, self.pos)
        m_str, comma, n_str = match.groups()
        m = int(m_str or "0")
        n = m if not comma else int(n_str) if n_str else MAXREPEAT
        if max(m, n if n_str else 0) >= MAXREPEAT:
            raise self._error("the repetition number is too large", self.pos)
        if n < m:
            raise self._error("bad repetition operator: min greater than max", self.pos)
        self.pos = match.end()
        marked = self._lazy_mark()
        if not marked and self._peek() == "+":
            self._advance()
            return (_POSSESSIVE, m, n, match.start())
        return (REPEAT, m, n, marked != bool(self.flags & UNGREEDY))

    # -- character class -----------------------------------------------------

    def _word_edge(self) -> _Quoted:
        """PCRE's ``[[:<:]]`` (start of a word) is ``\\b(?=\\w)`` and
        ``[[:>:]]`` (end of a word) ``\\b(?<=\\w)``; a quantifier repeats
        the look-around only (``[[:<:]]?`` still needs the ``\\b``)."""
        start = self.source[self.pos + 3] == "<"
        self.pos += len("[[:<:]]")
        sub = _Parser(r"\b(?=\w)" if start else r"\b(?<=\w)", self.flags)
        return _Quoted(sub.parse())

    def _char_class(self):
        """Parse ``[...]`` character class.

        In Oniguruma a ``[`` in a class opens a nested class (a union:
        ``[a[bc]]``) and ``&&`` intersects (``[a-z&&[^aeiou]]``).  An
        intersection becomes ``¬(¬A ∪ ¬B)`` in a nested ``IN``: the
        compiler resolves a nested class before case folding, as
        Oniguruma folds the whole class once."""
        blanks = self._cc_blanks
        if self._pcre and self.flags & VERBOSE_MORE:  # "(?xx)": skip blanks
            self._cc_blanks = True
        try:
            return self._char_class_body()
        finally:
            self._cc_blanks = blanks

    def _char_class_body(self):
        """The rest of :meth:`_char_class`, from the ``[``."""
        if self._pcre and _pcre_posix_end(self.source, self.pos) is not None:
            if self.source[self.pos + 1] != ":":  # "[.a.]", "[=a=]"
                raise self._error("POSIX collating elements are not supported")
            raise self._error("POSIX named classes are supported only within a class")
        self._advance()  # consume '['
        negate = False
        while True:
            self._skip_class_quotes()  # PCRE: "[\E^\Q\E]]" is "[^]]"
            if negate or self._cc_quoted or self._peek() != "^":
                break
            negate = True
            self._advance()
        operands: list[list] = [[]]  # the operands of "&&"
        items = operands[0]

        # ``]`` immediately after ``[`` or ``[^`` is a literal.
        if self._peek() == "]" and not self._cc_quoted:
            items.append((LITERAL, ord("]")))
            self._advance()

        while True:
            self._skip_class_quotes()
            if self._at_end or (self._peek() == "]" and not self._cc_quoted):
                break
            posix = None if self._cc_quoted else self._posix_match()
            if posix:
                items.append(self._posix_class(posix))
                continue
            if self._onig and self.source.startswith("&&", self.pos):
                self.pos += 2
                items = []
                operands.append(items)
                continue
            if self._onig and self._peek() == "[":
                items.append(self._char_class())
                continue
            range_pos = self.pos
            atom = self._cc_atom()
            self._skip_class_quotes()

            # Look-ahead for a range ``a-z``.
            if (
                self._peek() == "-"
                and not self._cc_quoted
                and self.pos + 1 < len(self.source)
                and not self._dash_ends_class()
                and not (self._onig and self.source.startswith("&&", self.pos + 1))
            ):
                self._advance()  # consume '-'
                self._skip_class_quotes()
                if self._at_end:  # "[a-\\E"
                    raise self._error("unterminated character set")
                if not self._cc_quoted and (
                    _POSIX_RE.match(self.source, self.pos)
                    or (self._pcre and _pcre_posix_end(self.source, self.pos) is not None)
                ):
                    raise self._error("bad character class range")
                if self._onig and self._peek() == "[":
                    # "[a-[x]]": Oniguruma's reading is not a range either.
                    raise self._error("bad character class range", range_pos)
                hi_atom = self._cc_atom()
                if self._pcre and not atom[0] is hi_atom[0] is LITERAL:
                    # PCRE: "[\d-z]" and "[a-\d]" are invalid ranges.
                    raise self._error("bad character class range", range_pos)
                if atom[0] is LITERAL and hi_atom[0] is not LITERAL:
                    # "[a-\d]": a class cannot end a range (re2); after a
                    # class ("[\d-z]") the "-" is a literal.
                    raise self._error("bad character class range", range_pos)
                if atom[0] is LITERAL:
                    lo, hi = atom[1], hi_atom[1]
                    if hi < lo:
                        raise self._error("bad character class range", range_pos)
                    if isinstance(hi, _RawByte) and all(
                        isinstance(x, _RawByte) or x <= 0x7F for x in (lo, hi)
                    ):
                        # A range of bytes: only its ASCII part matches.
                        # (With a character beyond ASCII at the other end,
                        # Oniguruma reads the byte as a code point.)
                        hi = min(hi, 0x7F)
                    if lo <= hi:
                        items.append((RANGE, (int(lo), int(hi))))
                elif self._onig:
                    raise self._error("bad character class range", range_pos)
                else:
                    items.append(atom)
                    items.append((LITERAL, ord("-")))
                    items.append(hi_atom)
            elif not (atom[0] is LITERAL and isinstance(atom[1], _RawByte)):
                items.append(atom)

        if self._at_end:
            raise self._error("unterminated character set")
        self._advance()  # consume ']'

        if len(operands) > 1:
            items = [(IN, [(NEGATE, None), *((IN, [(NEGATE, None), *o]) for o in operands)])]
        else:
            items = operands[0]
        if negate:
            items.insert(0, (NEGATE, None))
        if self._onig and not negate:
            items.append((FOLD_SEQUENCES, None))

        # A class holding one plain literal is that literal.
        if len(items) == 1 and items[0][0] is LITERAL:
            return items[0]

        return (IN, items)

    # -- PCRE's extended class "(?[...])" -------------------------------------

    def _extended_class(self, start_pos: int) -> tuple:
        """PCRE's extended (Perl) class ``(?[...])`` after the ``(?[``: set
        operations on classes, ``A + B`` or ``A | B`` (union), ``A - B``,
        ``A ^ B`` (symmetric difference), ``A & B`` (binds tighter) and
        ``!A``, left to right, with parentheses; spaces and tabs are
        skipped, in its bracket classes too.  An operand is a bracket
        class, a POSIX class or a class escape (``\\d``, ``\\p{L}``,
        ``\\n``).  The result is a nested ``IN`` (``¬(¬A ∪ ¬B)`` for
        ``A & B``) marked FULL_FOLD: under (?i) each operand folds before
        the operations, ``(?i)(?[![k]])`` matches neither "k" nor "K"."""
        node = self._xc_union()
        if not self.source.startswith("])", self.pos):
            raise self._error("missing terminating ]) of extended class", start_pos)
        self.pos += 2
        return node

    def _xc_skip(self) -> None:
        """Step over spaces, tabs and empty quotes (``\\Q\\E``, ``\\E``)
        between the operands of an extended class."""
        src = self.source
        while True:
            if self._peek() in (" ", "\t"):
                self.pos += 1
            elif src.startswith("\\E", self.pos):
                self.pos += 2
            elif src.startswith("\\Q\\E", self.pos):
                self.pos += 4
            else:
                return

    def _xc_union(self) -> tuple:
        node = self._xc_intersection()
        while True:
            self._xc_skip()
            op = self._peek()
            if op is None or op not in "+|-^":
                return node
            self._advance()
            other = self._xc_intersection()
            if op == "-":
                node = _xc_not(_xc_or(_xc_not(node), other))
            elif op == "^":
                node = (IN, [(FULL_FOLD, SYMMETRIC), node, other])
            else:
                node = _xc_or(node, other)

    def _xc_intersection(self) -> tuple:
        node = self._xc_factor()
        while True:
            self._xc_skip()
            if self._peek() != "&":
                return node
            self._advance()
            node = _xc_not(_xc_or(_xc_not(node), _xc_not(self._xc_factor())))

    def _xc_factor(self) -> tuple:
        self._xc_skip()
        pos = self.pos
        ch = self._peek()
        if ch == "!":
            self._advance()
            return _xc_not(self._xc_factor())
        if ch == "(":
            self._advance()
            node = self._xc_union()
            if self._peek() != ")":
                raise self._error("missing ) in extended class", pos)
            self._advance()
            return node
        if ch == "[" and (posix := self._posix_match()):
            return (IN, [(FULL_FOLD, None), self._posix_class(posix)])
        if ch == "[":
            self._cc_blanks = True
            try:
                node = self._char_class()
            finally:
                self._cc_blanks = False
            if node[0] is IN:
                return (IN, [*node[1], (FULL_FOLD, None)])
            return (IN, [(FULL_FOLD, None), node])
        if ch == "\\" and not self.source.startswith("\\Q", pos):
            return (IN, [(FULL_FOLD, None), self._cc_escape()])
        raise self._error("bad operand in extended class", pos)

    def _posix_class(self, match: _re.Match) -> tuple:
        """Turn a matched ``[:name:]`` / ``[:^name:]`` into a nested ``IN``."""
        negate, name = match.group(1), match.group(2)
        ranges = _POSIX_CLASSES.get(name)
        if ranges is None:
            raise self._error(f"unknown POSIX class [:{name}:]", match.start())
        items: list = [(NEGATE, None)] if negate else []
        restrict = ASCII_P | (ASCII_T if name in ("digit", "xdigit") else 0)
        if self._pcre and self.flags & UCP and not self.flags & restrict:
            self.pos = match.end()
            if (prop := _UCP_POSIX[name]) is not None:
                return (IN, [*items, (UNICODE_PROPERTY, (prop, False))])
            if name == "blank":
                ranges = _PCRE_HSPACE
        else:
            self._check_ascii_only(f"[:{name}:]", match.start())
            self.pos = match.end()
        items.extend((RANGE, r) for r in ranges)
        return (IN, items)

    def _posix_match(self) -> _re.Match | None:
        """The POSIX class ``[:name:]`` at the current position, or ``None``;
        PCRE: an error for what it reads as one that is not
        (``[:al pha:]``, ``[.a.]``)."""
        match = _POSIX_RE.match(self.source, self.pos)
        if match is None and self._pcre:
            end = _pcre_posix_end(self.source, self.pos)
            if end is not None:
                text = self.source[self.pos : end]
                if text[1] != ":":
                    raise self._error("POSIX collating elements are not supported")
                raise self._error(f"unknown POSIX class {text}")
        return match

    def _skip_class_quotes(self) -> None:
        r"""PCRE: step over the ``\Q`` and ``\E`` marks at the current
        position of a class.  Between them (:attr:`_cc_quoted`) every
        character is a literal, ``-`` and ``]`` too: ``[\Qa-z\E]`` is
        ``[az-]``, while ``[\Qa\E-z]`` is the range ``a-z``; a ``\E``
        alone is ignored.  In ``(?[...])`` (:attr:`_cc_blanks`) it steps
        over spaces and tabs too."""
        if not self._pcre:
            return
        src = self.source
        while True:
            if src.startswith("\\E", self.pos) or (
                not self._cc_quoted and src.startswith("\\Q", self.pos)
            ):
                self._cc_quoted = src[self.pos + 1] == "Q"
                self.pos += 2
            elif self._cc_blanks and not self._cc_quoted and self._peek() in (" ", "\t"):
                self.pos += 1
            else:
                return

    def _dash_ends_class(self) -> bool:
        """True when the ``-`` at the current position is the last character
        of the class (a literal ``-``), the ``\\Q``/``\\E`` marks after it
        stepped over."""
        pos, quoted = self.pos, self._cc_quoted
        self.pos += 1
        self._skip_class_quotes()
        ends = self._peek() == "]" and not self._cc_quoted
        self.pos, self._cc_quoted = pos, quoted
        return ends

    def _cc_atom(self):
        """Parse one atom inside a character class."""
        if self._cc_quoted:
            return (LITERAL, ord(self._advance()))
        if self._peek() == "\\":
            return self._cc_escape()
        return (LITERAL, ord(self._advance()))

    def _cc_escape(self):
        r"""Handle ``\`` escape inside a character class."""
        esc_pos = self.pos
        self._advance()  # consume '\'
        if self._at_end:
            raise self._error("bad escape (end of pattern)", esc_pos)
        ch = self._advance()

        if (ucp := self._ucp_escape(ch)) is not None:
            return (UNICODE_PROPERTY, ucp)
        if self._pcre and (cls := _pcre_class(ch, self._unicode_classes)) is not None:
            return cls  # a nested class
        if ch == "d":
            return (CATEGORY, CATEGORY_DIGIT)
        if ch == "D":
            return (CATEGORY, CATEGORY_NOT_DIGIT)
        if ch in "wW":
            if not self._onig:  # Oniguruma: Unicode \w
                self._check_ascii_only(f"\\{ch}", esc_pos)
            return (CATEGORY, CATEGORY_WORD if ch == "w" else CATEGORY_NOT_WORD)
        if ch == "s":
            return (CATEGORY, CATEGORY_SPACE)
        if ch == "S":
            return (CATEGORY, CATEGORY_NOT_SPACE)
        if ch in "hH" and self._onig:
            items = [(RANGE, r) for r in _HEX_DIGIT]
            return (IN, items if ch == "h" else [(NEGATE, None), *items])

        if self._pcre and ch == "b":
            return (LITERAL, 8)  # backspace
        literal = self._char_escape(ch, esc_pos, in_class=True)
        if literal is not None:
            return (LITERAL, literal)

        if ch in "pP":
            name, negate = self._unicode_property(ch, esc_pos)
            negate = negate ^ (ch == "P")
            return (UNICODE_PROPERTY, (name, negate))

        if self._pcre and ch in "89gk":
            return (LITERAL, ord(ch))  # "[\8]" is "8", "[\g<1>]" is "[g<1>]"
        return self._punct_escape(ch, esc_pos)

    def _char_escape(self, ch: str, esc_pos: int, in_class: bool = False) -> int | None:
        """The code point of a character escape ``\\<ch>...`` (``\\n``,
        ``\\x41``, ``\\101``, ...; *ch* consumed), or ``None``.  In a
        PCRE class (*in_class*) a lone ``\\1`` to ``\\7`` is octal too."""
        simple = {"n": 10, "t": 9, "r": 13, "f": 12, "v": 11, "a": 7}
        if self._onig or self._pcre:
            simple["e"] = 27
        if ch in simple:
            return simple[ch]
        if self._pcre and ch == "N" and (start := _PCRE_CODE_POINT.match(self.source, self.pos)):
            # "\N{U+hh}": a code point (a bare "\N" is "[^\n]").
            end = self.source.find("}", self.pos)
            digits = self.source[start.end() : end].rstrip(" \t") if end >= 0 else ""
            if not _is_hex(digits) or not self._code_point_ok(int(digits, 16)):
                raise self._error(f"bad escape \\N{{U+{digits}}}", esc_pos)
            self.pos = end + 1
            return int(digits, 16)
        octal = "1" <= ch <= "7" and (self._octal_follows() or (self._pcre and in_class))
        if ch == "x" or ch == "0" or octal:
            braced = ch == "x" and self._peek() == "{"
            if ch == "x":
                value = self._hex_escape(esc_pos)
            else:
                value = self._octal_escape(ch, esc_pos)
            if self._onig and not braced and value > 0xFF:
                # Oniguruma keeps the low byte ("\\400" matches "\\0").
                raise self._error(
                    f"bad escape {self.source[esc_pos : self.pos]}: octal value above 0377",
                    esc_pos,
                )
            if self._onig and not braced and value >= 0x80:
                # Oniguruma reads "\xHH" and "\OOO" as bytes of the UTF-8
                # pattern, not code points: "\xc3\xa9" is "é".
                return self._utf8_escape(value, esc_pos)
            return value
        if self._pcre:
            if ch == "o" and self._peek() == "{":
                return self._braced_number(8, "o", esc_pos)
            if ch == "c":
                # Control character: "\cA" / "\ca" is 0x01, "\c?" is 0x7F,
                # "\c:" is "z" (the upper case letter XOR 0x40).
                if self._at_end or not 0x20 <= ord(self._peek()) <= 0x7E:
                    raise self._error("bad escape \\c", esc_pos)
                return ord(self._advance().upper()) ^ 0x40
            return None
        if not self._onig:
            return None
        if ch == "u":
            # Exactly four hex digits ("\u00e9"); no braces.
            digits = self.source[self.pos : self.pos + 4]
            if len(digits) < 4 or not _is_hex(digits):
                raise self._error(f"bad escape \\u{digits}: invalid code point value", esc_pos)
            self.pos += 4
            return int(digits, 16)
        if ch == "o" and self._peek() == "{":
            return self._braced_number(8, "o", esc_pos)
        if ch == "c" or (ch == "C" and self._peek() == "-"):
            # Control character: "\cA" / "\C-A" is 0x01, "\c?" is 0x7F.
            if ch == "C":
                self._advance()
            if self._at_end or not 0x20 < ord(self._peek()) < 0x7F:
                raise self._error(f"bad escape \\{ch}", esc_pos)
            c = self._advance()
            return 0x7F if c == "?" else ord(c) & 0x1F
        return None

    def _utf8_escape(self, lead: int, esc_pos: int) -> int:
        """The character whose UTF-8 bytes are byte escapes, from *lead* (a
        byte >= 0x80, consumed) on.  A :class:`_RawByte` when they make no
        character: *lead* is a continuation byte or 0xF5 to 0xFF, or the
        sequence is overlong, a surrogate or beyond U+10FFFF (Oniguruma
        takes 0xC0 and 0xC1 as two-byte leads)."""
        n = 1 if 0xC0 <= lead <= 0xDF else 2 if 0xE0 <= lead <= 0xEF else 3 if lead <= 0xF4 else 0
        if lead < 0xC0 or n == 0:
            return _RawByte(lead)
        data = bytearray([lead])
        for _ in range(n):
            byte = self._byte_escape()
            if byte is None:
                raise self._error(
                    f"bad escape {self.source[esc_pos : self.pos]}: too short multibyte "
                    "code string",
                    esc_pos,
                )
            data.append(byte)
        if any(b & 0xC0 != 0x80 for b in data[1:]):
            raise self._error(
                f"bad escape {self.source[esc_pos : self.pos]}: invalid code point value",
                esc_pos,
            )
        try:
            return ord(bytes(data).decode("utf-8"))
        except UnicodeDecodeError:
            # Overlong, a surrogate or beyond U+10FFFF: never matches.
            return _RawByte(lead)

    def _byte_escape(self) -> int | None:
        """The value of an unbraced ``\\xHH`` or octal escape at the current
        position (consumed), or ``None`` (nothing consumed)."""
        src, pos = self.source, self.pos
        if src.startswith("\\x", pos) and _is_hex(src[pos + 2 : pos + 3]):
            self.pos += 2
            return self._hex_escape(pos)
        if src.startswith("\\", pos) and "0" <= src[pos + 1 : pos + 2] <= "7":
            first = src[pos + 1]
            if first == "0" or "0" <= src[pos + 2 : pos + 3] <= "7":
                self.pos += 2
                return self._octal_escape(first, pos)
        return None

    # -- escape outside character class --------------------------------------

    def _escape(self):
        r"""Handle ``\`` escape outside a character class."""
        esc_pos = self.pos
        self._advance()  # consume '\'
        if self._at_end:
            raise self._error("bad escape (end of pattern)", esc_pos)
        ch = self._advance()

        # Character-class shorthands (wrapped in IN).
        if (ucp := self._ucp_escape(ch)) is not None:
            name, negate = ucp
            return (IN, [*([(NEGATE, None)] if negate else []), (UNICODE_PROPERTY, (name, False))])
        if self._pcre and (cls := _pcre_class(ch, self._unicode_classes)) is not None:
            return cls
        if self._pcre and ch == "X":
            return (GRAPHEME, None)
        if ch == "d":
            return (IN, [(CATEGORY, CATEGORY_DIGIT)])
        if ch == "D":
            return (IN, [(CATEGORY, CATEGORY_NOT_DIGIT)])
        if ch in "wW":
            if self._onig:
                # A bare \w also matches "²³¹¼½¾" (Oniguruma's Latin-1
                # table), the \w of a bracket class does not.
                items = [(CATEGORY, CATEGORY_WORD), *_ONIG_LATIN1_WORD]
                return (IN, items if ch == "w" else [(NEGATE, None), *items])
            self._check_ascii_only(f"\\{ch}", esc_pos)
            return (IN, [(CATEGORY, CATEGORY_WORD if ch == "w" else CATEGORY_NOT_WORD)])
        if ch == "s":
            return (IN, [(CATEGORY, CATEGORY_SPACE)])
        if ch == "S":
            return (IN, [(CATEGORY, CATEGORY_NOT_SPACE)])

        # Anchors / boundaries.
        if ch in "bB":
            if self._onig or self._pcre and self.flags & UCP and not self.flags & ASCII_W:
                # Unicode \b: Oniguruma's \w, PCRE2_UCP's \p{Xwd}.
                return (AT, AT_UNI_BOUNDARY if ch == "b" else AT_UNI_NON_BOUNDARY)
            self._check_ascii_only(f"\\{ch}", esc_pos)
            return (AT, AT_BOUNDARY if ch == "b" else AT_NON_BOUNDARY)
        if ch == "A":
            return (AT, AT_BEGINNING_STRING)
        if ch == "z":
            return (AT, AT_END_STRING)
        if ch == "C" and not self._onig:
            return (BYTE, None)
        if ch == "Q" and not self._onig:
            return self._quoted_literal()

        if self._pcre:
            if ch == "E":  # a "\E" without "\Q" is ignored
                return _Quoted([])
            if ch == "G":
                return (AT, AT_SEARCH_START)
            if ch == "K":
                if self._lookaround:
                    raise self._error("\\K is not allowed in a look-around assertion", esc_pos)
                if self.flags & SEARCH:
                    raise self._error(
                        "\\K is not supported in a search (it moves the start of the match)",
                        esc_pos,
                    )
                if self._not_empty == "NOTEMPTY":
                    # The reported match (after the last "\K") must not be empty.
                    raise self._error("\\K is not supported with (*NOTEMPTY)", esc_pos)
                return _Keep()
            if ch == "Z":
                return self._pcre_end()
            if ch == "N" and not _PCRE_CODE_POINT.match(self.source, self.pos):
                if self._peek() == "{" and not self._pcre_bounded_quantifier_at():
                    # "\N{name}": PCRE2 knows no character names.
                    raise self._error("bad escape \\N{...} (only \\N{U+hh})", esc_pos)
                return self._not_newline()  # whatever the flags
            if ch == "R":
                # A line break: "(?>\r\n|\v)" ("(?>\r\n|\r|\n)" with
                # BSR_ANYCRLF), "\r\n" taken whole.
                breaks = [(0x0A, 0x0A), (0x0D, 0x0D)] if self._bsr_anycrlf else _PCRE_VSPACE
                vspace = (IN, [(RANGE, r) for r in breaks])
                branches = [_CRLF, [(LOOKAHEAD, (True, _CRLF)), vspace]]
                return (BRANCH, (None, branches))

        if self._onig:
            if ch == "G":
                return (AT, AT_SEARCH_START)
            if ch in "hH":
                items = [(RANGE, r) for r in _HEX_DIGIT]
                return (IN, items if ch == "h" else [(NEGATE, None), *items])
            if ch == "N":  # any character but "\n", whatever the flags
                return (IN, [(NEGATE, None), (LITERAL, 10)])
            if ch == "O":  # any character
                return (FLAGS, (DOTALL, 0, [(ANY, None)]))
            if ch == "Z":
                # End of input, or before a final "\n": not followed by
                # a character other than "\n", nor by "\n" and anything.
                newline = (LITERAL, 10)
                not_newline = (IN, [(NEGATE, None), newline])
                anything = (FLAGS, (DOTALL, 0, [(ANY, None)]))
                branches = [[not_newline], [newline, anything]]
                return (LOOKAHEAD, (True, [(BRANCH, (None, branches))]))

        # PCRE's subroutine call "\g<1>", "\g'name'" ("\g1" and "\g{1}"
        # are back-references).
        if self._pcre and ch == "g" and self._peek() in ("<", "'"):
            close = ">" if self._advance() == "<" else "'"
            return self._call_group(close, esc_pos)

        # Oniguruma's back-reference: a single digit "\1" to "\9" (with
        # more digits it may be an octal escape).
        if self._onig and "1" <= ch <= "9" and not "0" <= (self._peek() or "") <= "9":
            self._backrefs.append((int(ch), esc_pos, bool(self.flags & IGNORECASE)))
            return (BACKREF, (int(ch), esc_pos))

        # Character escapes: "\n", "\x41", octal "\101" (a single "\1" to
        # "\9" would be a back-reference), ...
        literal = self._char_escape(ch, esc_pos)
        if isinstance(literal, _RawByte):
            if literal <= 0xBF:
                raise self._error(
                    f"bad escape {self.source[esc_pos : self.pos]}: invalid code point value "
                    "(a byte >= 0x80 in syntax 'oniguruma'; use \\x{...} for a code point)",
                    esc_pos,
                )
            # 0xF5 to 0xFF, or bytes that decode to no character: Oniguruma
            # accepts them and they never match.
            return (IN, [])
        if literal is not None:
            return (LITERAL, literal)

        # Unicode property escapes.
        if ch in "pP":
            name, negate = self._unicode_property(ch, esc_pos)
            negate = negate ^ (ch == "P")
            items: list = []
            if negate:
                items.append((NEGATE, None))
            items.append((UNICODE_PROPERTY, (name, False)))
            if self._onig:
                # Oniguruma folds the case of a bracket class only:
                # "(?i)\p{Lu}" does not match "a", "(?i)[\p{Lu}]" does.
                return (FLAGS, (0, IGNORECASE, [(IN, items)]))
            return (IN, items)

        return self._punct_escape(ch, esc_pos)

    def _ucp_escape(self, ch: str) -> tuple[str, bool] | None:
        """``\\d``, ``\\s``, ``\\w`` (*ch* lower case) or their complements
        under PCRE2_UCP as ``(property, negate)``, else ``None``."""
        if not (self._pcre and self.flags & UCP):
            return None
        entry = _UCP_ESCAPES.get(ch.lower()) if ch.isalpha() else None
        if entry is None or self.flags & entry[1]:
            return None
        return entry[0], ch.isupper()

    def _check_ascii_only(self, what: str, pos: int) -> None:
        """Reject an ASCII-only construct under :data:`UNICODE_CLASSES`."""
        if self._onig:
            raise self._error(
                f"{what} is not supported with syntax 'oniguruma' (Unicode meaning)", pos
            )
        if self.flags & UNICODE_CLASSES:
            raise self._error(f"{what} is not supported with unicode_classes", pos)

    def _octal_follows(self) -> bool:
        """True when an octal digit follows (``\\1``–``\\7`` start an octal
        escape only then; alone they would be back-references)."""
        return not self._at_end and "0" <= self._peek() <= "7"

    def _punct_escape(self, ch: str, esc_pos: int) -> tuple:
        """An escaped character that has no special meaning.

        As in re2, only ASCII punctuation may be escaped to stand for itself;
        an unknown letter, digit or non-ASCII escape is an error rather than
        a silent literal (``\\h`` is not ``h``).  PCRE also takes a non-ASCII
        character (``\\é`` is ``é``).
        """
        if self._pcre and not ch.isascii():
            return (LITERAL, ord(ch))
        if not ch.isascii() or ch.isalnum():
            raise self._error(f"bad escape \\{ch}", esc_pos)
        return (LITERAL, ord(ch))

    # -- shared escape helpers -----------------------------------------------

    def _hex_escape(self, esc_pos: int) -> int:
        r"""Parse ``\xNN`` or ``\x{NNNN}`` (Oniguruma, PCRE: also ``\xN``)."""
        if not self._at_end and self._peek() == "{":
            return self._braced_number(16, "x", esc_pos)
        hex_str = self.source[self.pos : self.pos + 2]
        short = self._onig or self._pcre
        if short and hex_str[:1] and _is_hex(hex_str[0]) and not _is_hex(hex_str):
            hex_str = hex_str[0]
        if len(hex_str) < 2 and not (short and hex_str):
            raise self._error("incomplete escape \\x", esc_pos)
        if not _is_hex(hex_str):
            raise self._error(f"bad escape \\x{hex_str}", esc_pos)
        self.pos += len(hex_str)
        return int(hex_str, 16)

    def _braced_number(self, base: int, esc_ch: str, esc_pos: int) -> int:
        r"""Parse the ``{N}`` of ``\x{N}`` (hex) or ``\o{N}`` (octal); PCRE
        allows blanks around N."""
        self._advance()  # consume '{'
        start = self.pos
        while not self._at_end and self._peek() != "}":
            self._advance()
        if self._at_end:
            raise self._error(f"incomplete escape \\{esc_ch}{{...", esc_pos)
        digits = self.source[start : self.pos]
        self._advance()
        if self._pcre:
            digits = digits.strip(" \t")
        valid = _is_hex(digits) if base == 16 else bool(digits) and set(digits) <= set("01234567")
        if not valid or not self._code_point_ok(int(digits, base)):
            raise self._error(f"bad escape \\{esc_ch}{{{digits}}}", esc_pos)
        return int(digits, base)

    def _code_point_ok(self, value: int) -> bool:
        """True for a code point an escape may name: up to U+10FFFF, and in
        PCRE (UTF mode) no surrogate."""
        return value <= 0x10FFFF and not (self._pcre and 0xD800 <= value <= 0xDFFF)

    def _quoted_literal(self):
        r"""Parse ``\Q...\E`` into literal AST items."""
        items: list = []
        while not self._at_end:
            if self.source[self.pos : self.pos + 2] == "\\E":
                self.pos += 2
                break
            items.append((LITERAL, ord(self._advance())))
        return items[0] if len(items) == 1 else _Quoted(items)

    def _octal_escape(self, first_digit: str, esc_pos: int) -> int:
        r"""Parse an octal escape.

        *first_digit* has already been consumed.  Up to two more octal
        digits (``0``–``7``) are read.
        """
        digits = first_digit
        for _ in range(2):
            if not self._at_end and "0" <= self._peek() <= "7":
                digits += self._advance()
            else:
                break
        return int(digits, 8)

    def _unicode_property(self, esc_ch: str, esc_pos: int) -> tuple[str, bool]:
        r"""Parse Unicode property name after ``\p`` or ``\P``.

        Accepts both ``\p{Name}`` (braced) and ``\pX`` (single-letter) forms.
        Returns ``(resolved_name, negate)``.
        """
        if self._at_end:
            raise self._error(f"bad escape \\{esc_ch}", esc_pos)
        if self._peek() == "{":
            self._advance()  # consume '{'
            start = self.pos
            while not self._at_end and self._peek() != "}":
                self._advance()
            if self._at_end:
                raise self._error(
                    f"incomplete Unicode property \\{esc_ch}{{...", esc_pos,
                )
            name = self.source[start : self.pos]
            self._advance()  # consume '}'
        elif self._onig:
            # Oniguruma reads "\pL" as the text "pL".
            raise self._error(f"bad escape \\{esc_ch} (use \\{esc_ch}{{...}})", esc_pos)
        else:
            # Single-letter form: \pL, \pN, etc.
            name = self._advance()
        if not name:
            raise self._error("empty Unicode property name", esc_pos)
        negate = False
        if self._pcre and name.lstrip(" \t_-").startswith("^"):
            name = name.lstrip(" \t_-")  # PCRE2 skips blanks, "_", "-" before it
        if name.startswith("^"):
            negate = True
            name = name[1:]
            if not name:
                raise self._error("empty Unicode property name", esc_pos)
        try:
            if self._onig:
                name = onig_property_name(name)
            elif self._pcre:
                name = pcre_property_name(name)
            elif "=" in name:  # "sc=" / "scx=" are PCRE2's
                raise ValueError(name)
            _resolve_property(name, UNICODE_VERSIONS[self._syntax])
        except ValueError:
            raise self._error(
                f"unknown Unicode property name: {name!r}", esc_pos,
            ) from None
        return name, negate


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse(pattern: str, flags: int = 0) -> list:
    """Parse *pattern* into an AST list compatible with ``NFABuilder``.

    *flags* is a combination of :data:`IGNORECASE`, :data:`MULTILINE`,
    :data:`DOTALL`, :data:`VERBOSE` and :data:`UNICODE_CLASSES`: the flags
    the pattern starts with.  The parser itself uses MULTILINE (to choose
    the ``^``/``$`` variant), VERBOSE and UNICODE_CLASSES (which rejects
    ``\\w``, ``\\b`` and POSIX classes); the compiler applies IGNORECASE
    and DOTALL, and gives ``\\d`` / ``\\s`` their Unicode meaning when
    ``NFABuilder(unicode_classes=True)``.  :data:`ONIGURUMA` reads the
    pattern in Oniguruma (Ruby) syntax instead of re2 syntax; it is used
    together with UNICODE_CLASSES, and its ``m`` flag is DOTALL.

    Nodes are ``(opcode, value)`` pairs; ``(?=R)`` / ``(?!R)`` become
    ``(LOOKAHEAD, (negate, items))``, where *items* contain no anchors but
    end anchors (and further look-aheads).  Oniguruma's ``(?<=X)`` /
    ``(?<!X)`` become ``(LOOKBEHIND, (negate, [X]))`` (see
    :data:`LOOKBEHIND`).
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a str, not {type(pattern).__name__}")
    # Temporarily raise the recursion limit so that deeply nested groups
    # (e.g. 200+ levels) don't hit Python's default ceiling.
    old_limit = _sys.getrecursionlimit()
    try:
        _sys.setrecursionlimit(max(old_limit, 10_000))
        return _Parser(pattern, flags).parse()
    finally:
        _sys.setrecursionlimit(old_limit)
