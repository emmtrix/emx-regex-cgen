"""The AST of emx-regex-cgen: the flag bits, node opcodes and anchor
kinds that :mod:`.parser` produces and :mod:`.compiler` consumes.

Nodes are ``(opcode, value)`` pairs; see :func:`.parser.parse`.
"""

from __future__ import annotations

import re as _re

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
# (parser only; implies UNICODE_CLASSES).  See :func:`.parser.parse`.
ONIGURUMA = 64
# PCRE2 syntax (parser only; ``syntax="pcre"``).  See :func:`.parser.parse`.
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
# PCRE2's compile options (``generate(pcre_options=...)``; parser only).
# PCRE2_ALT_BSUX: "\uhhhh" (exactly four hex digits) and "\xhh" (exactly
# two) are code points, else "\u" and "\x" are the letters; "\U" is "U".
ALT_BSUX = 262144
# PCRE2_ALLOW_EMPTY_CLASS: "]" right after "[" or "[^" ends the class, so
# "[]" never matches and "[^]" matches any character.
ALLOW_EMPTY_CLASS = 524288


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
# _Parser._escape() and _Parser._resolve_backrefs() (:mod:`.parser`), which replaces it.
BACKREF = _Const("BACKREF")
# (GRAPHEME, None): PCRE's ``\X``, an extended grapheme cluster; the
# compiler marks it (NFABuilder._mark_graphemes).  (GRAPHEME, REPEATED) is
# the body of a quantifier of a bare \X, which backtracks differently from
# a group's ("\X*" vs "(?:\X)*").
GRAPHEME = _Const("GRAPHEME")
REPEATED = "repeated"
# A possessive quantifier, only between _Parser._quantifier() and
# _Parser._piece() (:mod:`.parser`).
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
