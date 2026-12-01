"""Regex parser for emx-regex-cgen.

A self-contained recursive-descent parser that turns a pattern into the
AST consumed by ``NFABuilder``.  Groups are inlined (there are no capture
semantics in a fullmatch automaton); the only scoping node is ``FLAGS``,
which applies a flag change to the items it wraps.

The grammar handled is a subset of PCRE / Python ``re`` syntax — enough
for all features the code-generator already supports (literals, character
classes, alternation, groups, repetition, anchors, boundaries, and the
common escape sequences ``\\d``, ``\\w``, ``\\s``, etc.).
"""

from __future__ import annotations

import re as _re
import sys as _sys
import unicodedata as _unicodedata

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
# are rejected under it because their Unicode meaning differs between engines.
UNICODE_CLASSES = 16
# (?U): quantifiers are lazy unless followed by "?" (parser only).
UNGREEDY = 32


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

# -- AT sub-types -----------------------------------------------------------

AT_BEGINNING = _Const("AT_BEGINNING")
AT_BEGINNING_STRING = _Const("AT_BEGINNING_STRING")
AT_END = _Const("AT_END")
AT_END_STRING = _Const("AT_END_STRING")
AT_BEGINNING_LINE = _Const("AT_BEGINNING_LINE")
AT_END_LINE = _Const("AT_END_LINE")
AT_BOUNDARY = _Const("AT_BOUNDARY")
AT_NON_BOUNDARY = _Const("AT_NON_BOUNDARY")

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


class _FlagDirective:
    """A parsed ``(?flags)`` directive; only lives inside the parser."""

    __slots__ = ("add", "delete")

    def __init__(self, add: int, delete: int) -> None:
        self.add = add
        self.delete = delete


# ---------------------------------------------------------------------------
# Recursive-descent parser
# ---------------------------------------------------------------------------

def _has_zero_width(items: list) -> bool:
    """True when *items* contain an anchor or a look-around."""
    for op, val in items:
        if op in (AT, LOOKAHEAD):
            return True
        if op == BRANCH and any(_has_zero_width(b) for b in val[1]):
            return True
        if op == FLAGS and _has_zero_width(val[2]):
            return True
        if op == REPEAT and _has_zero_width(val[2]):
            return True
    return False


class _Parser:
    """Parse a regex string into an AST list compatible with *NFABuilder*."""

    def __init__(self, source: str, flags: int = 0) -> None:
        self.source = source
        self.pos = 0
        self.flags = flags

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
        result = self._regex()
        if not self._at_end:
            raise self._error("unbalanced parenthesis")
        return result

    # -- verbose-mode helpers ------------------------------------------------

    def _skip_verbose(self) -> None:
        """When VERBOSE is active, skip whitespace and ``#`` comments."""
        if not (self.flags & VERBOSE):
            return
        while not self._at_end:
            ch = self._peek()
            if ch is not None and ch in " \t\n\r\v\f":
                self._advance()
            elif ch == "#":
                while not self._at_end and self._peek() != "\n":
                    self._advance()
                if not self._at_end:
                    self._advance()  # consume '\n'
            else:
                break

    # -- grammar -------------------------------------------------------------

    def _regex(self) -> list:
        """``regex → branch ('|' branch)*``

        An inline ``(?flags)`` directive applies up to the end of the
        enclosing group, including the alternatives that follow it (as in
        re2 and PCRE).  The parser resolves this scoping itself: every
        flag change is emitted as a ``FLAGS`` node that wraps exactly the
        items it applies to, so the AST carries no free-standing flag nodes.
        """
        entry_flags = self.flags
        branches = [self._branch()]
        while self._peek() == "|":
            self._advance()
            branch_flags = self.flags
            branch = self._branch()
            if branch_flags != entry_flags:
                add = branch_flags & ~entry_flags
                delete = entry_flags & ~branch_flags
                branch = [(FLAGS, (add, delete, branch))]
            branches.append(branch)
        self.flags = entry_flags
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
        atom_result = self._atom()
        if isinstance(atom_result, _FlagDirective):
            pos = self.pos
            if self._quantifier() is not None:
                raise self._error("nothing to repeat", pos)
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
        while self.source.startswith("\\Q\\E", self.pos):
            self.pos += 4  # "a\Q\E{2}" is "a{2}"
            self._skip_verbose()
        quant = self._quantifier()
        if quant is None:
            return atom_result
        self._skip_verbose()
        pos = self.pos
        if self._quantifier() is not None:
            # re2 rejects a repeat of a repeat ("a**", "a*{2}"); taking
            # "{2}" as literal text would silently change the pattern.
            raise self._error("bad repetition operator", pos)
        op, lo, hi, lazy = quant
        if isinstance(atom_result, _Quoted):
            # "\Qab\E*" repeats the "b" only.
            *head, last = atom_result
            return [*head, (op, (lo, hi, [last], lazy))]
        if isinstance(atom_result, list):
            return (op, (lo, hi, atom_result, lazy))
        return (op, (lo, hi, [atom_result], lazy))

    def _atom(self):
        """Parse a single atom.

        Returns a ``tuple`` (normal node) or a ``list`` of tuples (inlined
        non-capturing group content).
        """
        ch = self._peek()
        if ch is None:
            raise self._error("unexpected end of pattern")
        if ch == "(":
            return self._group()
        if ch == "[":
            return self._char_class()
        if ch == ".":
            self._advance()
            return (ANY, None)
        if ch == "^":
            self._advance()
            if self.flags & MULTILINE:
                return (AT, AT_BEGINNING_LINE)
            return (AT, AT_BEGINNING)
        if ch == "$":
            self._advance()
            if self.flags & MULTILINE:
                return (AT, AT_END_LINE)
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

            if ch == "P":
                self._advance()
                return self._named_group_P(start_pos)

            if ch in ("=", "!"):
                self._advance()
                return self._lookahead(ch == "!", start_pos)

            if ch == "<":
                self._advance()
                if self._peek() in ("=", "!"):
                    raise self._error("look-behind is not supported", start_pos)
                return self._named_group_angle(start_pos)

            if ch is not None and ch in "imsxU-":
                return self._flag_group(start_pos)
            if ch == ")":
                # "(?)" is an empty flag group in re2.
                self._advance()
                return _FlagDirective(0, 0)

            # Unknown extension — e.g. ``(?<...)``, ``(?U)``
            raise self._error(
                f"unknown extension ?{ch if ch is not None else ''}", start_pos + 1
            )

        # Capturing group: captures do not exist in the automaton, so the
        # content is inlined like a non-capturing group.
        items = self._regex()
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        return items

    def _lookahead(self, negate: bool, start_pos: int):
        """Parse the body of ``(?=...)`` / ``(?!...)``."""
        items = self._regex()
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        if _has_zero_width(items):
            raise self._error(
                "anchor or look-around inside look-ahead is not supported", start_pos
            )
        return (LOOKAHEAD, (negate, items))

    def _named_group_P(self, start_pos: int):
        """Parse ``(?P<name>...)``."""
        if self._peek() != "<":
            c = self._peek() or ""
            raise self._error(f"unknown extension ?P{c}", start_pos + 1)
        self._advance()  # consume '<'
        return self._named_group_common(start_pos)

    def _named_group_angle(self, start_pos: int):
        """Parse ``(?<name>...)``."""
        return self._named_group_common(start_pos)

    def _named_group_common(self, start_pos: int):
        """Parse the common ``<name>...`` part of a named group."""

        name_start = self.pos
        while not self._at_end and self._peek() != ">":
            self._advance()
        if self._at_end:
            raise self._error("missing >, unterminated name", name_start)
        if not _is_group_name(self.source[name_start : self.pos]):
            raise self._error("bad capture group name", name_start)
        self._advance()  # consume '>'

        items = self._regex()
        if self._peek() != ")":
            raise self._error("missing ), unterminated subpattern", start_pos)
        self._advance()
        return items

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
        while not self._at_end:
            ch = self._peek()
            if ch == "-":
                if removing:
                    raise self._error("bad inline flags: repeated -", self.pos)
                removing = True
                self._advance()
                continue
            if ch not in "imsxU":
                break
            self._advance()
            saw_any = True
            saw_removed = saw_removed or removing
            flag = self._flag_bit(ch)
            if removing:
                del_flags |= flag
            else:
                add_flags |= flag
        if not saw_any:
            raise self._error("missing flag", self.pos)
        if removing and not saw_removed:
            raise self._error("bad inline flags: nothing after -", self.pos)
        return add_flags, del_flags

    @staticmethod
    def _flag_bit(ch: str) -> int:
        """Map one inline flag character to its parser/compiler bit."""
        if ch == "i":
            return IGNORECASE
        if ch == "m":
            return MULTILINE
        if ch == "s":
            return DOTALL
        if ch == "x":
            return VERBOSE
        if ch == "U":
            return UNGREEDY
        raise ValueError(f"unsupported flag: {ch}")

    def _apply_parse_flags(self, add_flags: int, del_flags: int) -> None:
        """Apply parser-visible flags so later tokens parse under the new mode."""
        self.flags = (self.flags | add_flags) & ~del_flags

    # -- quantifiers ---------------------------------------------------------

    def _quantifier(self):
        """Parse a quantifier: ``(REPEAT, min, max, lazy)`` or ``None``."""
        ch = self._peek()
        if ch == "*":
            self._advance()
            return (REPEAT, 0, MAXREPEAT, self._lazy())
        if ch == "+":
            self._advance()
            return (REPEAT, 1, MAXREPEAT, self._lazy())
        if ch == "?":
            self._advance()
            return (REPEAT, 0, 1, self._lazy())
        if ch == "{":
            return self._bounded_quantifier()
        return None

    def _lazy(self) -> bool:
        """Consume an optional ``?`` after a quantifier; return laziness.

        ``(?U)`` swaps the meaning: quantifiers are lazy unless marked.
        """
        marked = self._peek() == "?"
        if marked:
            self._advance()
        return marked != bool(self.flags & UNGREEDY)

    def _bounded_quantifier(self):
        """Try to parse ``{m}``, ``{m,}``, ``{m,n}``.

        Returns ``None`` (and backtracks) when the braces do not form a
        valid quantifier.
        """
        saved = self.pos
        self._advance()  # consume '{'

        m_str = ""
        while not self._at_end and self._peek().isdigit():
            m_str += self._advance()

        if not m_str:
            self.pos = saved
            return None

        m = int(m_str)
        if m >= MAXREPEAT:
            raise self._error("the repetition number is too large", saved)

        if self._peek() == "}":
            self._advance()
            return (REPEAT, m, m, self._lazy())

        if self._peek() == ",":
            self._advance()
            n_str = ""
            while not self._at_end and self._peek().isdigit():
                n_str += self._advance()

            if self._peek() == "}":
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

    # -- character class -----------------------------------------------------

    def _char_class(self):
        """Parse ``[...]`` character class."""
        self._advance()  # consume '['
        items: list = []

        if self._peek() == "^":
            self._advance()
            items.append((NEGATE, None))

        # ``]`` immediately after ``[`` or ``[^`` is a literal.
        if self._peek() == "]":
            items.append((LITERAL, ord("]")))
            self._advance()

        while not self._at_end and self._peek() != "]":
            posix = _POSIX_RE.match(self.source, self.pos)
            if posix:
                items.append(self._posix_class(posix))
                continue
            range_pos = self.pos
            atom = self._cc_atom()

            # Look-ahead for a range ``a-z``.
            if (
                self._peek() == "-"
                and self.pos + 1 < len(self.source)
                and self.source[self.pos + 1] != "]"
            ):
                self._advance()  # consume '-'
                if _POSIX_RE.match(self.source, self.pos):
                    raise self._error("bad character class range")
                hi_atom = self._cc_atom()
                if atom[0] is LITERAL and hi_atom[0] is not LITERAL:
                    # "[a-\d]": a class cannot end a range (re2); after a
                    # class ("[\d-z]") the "-" is a literal.
                    raise self._error("bad character class range", range_pos)
                if atom[0] is LITERAL:
                    if hi_atom[1] < atom[1]:
                        raise self._error("bad character class range", range_pos)
                    items.append((RANGE, (atom[1], hi_atom[1])))
                else:
                    items.append(atom)
                    items.append((LITERAL, ord("-")))
                    items.append(hi_atom)
            else:
                items.append(atom)

        if self._at_end:
            raise self._error("unterminated character set")
        self._advance()  # consume ']'

        # A class holding one plain literal is that literal.
        if len(items) == 1 and items[0][0] is LITERAL:
            return items[0]

        return (IN, items)

    def _posix_class(self, match: _re.Match) -> tuple:
        """Turn a matched ``[:name:]`` / ``[:^name:]`` into a nested ``IN``."""
        negate, name = match.group(1), match.group(2)
        ranges = _POSIX_CLASSES.get(name)
        if ranges is None:
            raise self._error(f"unknown POSIX class [:{name}:]", match.start())
        self._check_ascii_only(f"[:{name}:]", match.start())
        self.pos = match.end()
        items: list = [(NEGATE, None)] if negate else []
        items.extend((RANGE, r) for r in ranges)
        return (IN, items)

    def _cc_atom(self):
        """Parse one atom inside a character class."""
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

        if ch == "d":
            return (CATEGORY, CATEGORY_DIGIT)
        if ch == "D":
            return (CATEGORY, CATEGORY_NOT_DIGIT)
        if ch in "wW":
            self._check_ascii_only(f"\\{ch}", esc_pos)
            return (CATEGORY, CATEGORY_WORD if ch == "w" else CATEGORY_NOT_WORD)
        if ch == "s":
            return (CATEGORY, CATEGORY_SPACE)
        if ch == "S":
            return (CATEGORY, CATEGORY_NOT_SPACE)

        if ch == "n":
            return (LITERAL, 10)
        if ch == "t":
            return (LITERAL, 9)
        if ch == "r":
            return (LITERAL, 13)
        if ch == "f":
            return (LITERAL, 12)
        if ch == "v":
            return (LITERAL, 11)
        if ch == "a":
            return (LITERAL, 7)

        if ch == "x":
            return (LITERAL, self._hex_escape(esc_pos))

        if ch == "0" or ("1" <= ch <= "7" and self._octal_follows()):
            return (LITERAL, self._octal_escape(ch, esc_pos))

        if ch in "pP":
            name, negate = self._unicode_property(ch, esc_pos)
            negate = negate ^ (ch == "P")
            return (UNICODE_PROPERTY, (name, negate))

        return self._punct_escape(ch, esc_pos)

    # -- escape outside character class --------------------------------------

    def _escape(self):
        r"""Handle ``\`` escape outside a character class."""
        esc_pos = self.pos
        self._advance()  # consume '\'
        if self._at_end:
            raise self._error("bad escape (end of pattern)", esc_pos)
        ch = self._advance()

        # Character-class shorthands (wrapped in IN).
        if ch == "d":
            return (IN, [(CATEGORY, CATEGORY_DIGIT)])
        if ch == "D":
            return (IN, [(CATEGORY, CATEGORY_NOT_DIGIT)])
        if ch in "wW":
            self._check_ascii_only(f"\\{ch}", esc_pos)
            return (IN, [(CATEGORY, CATEGORY_WORD if ch == "w" else CATEGORY_NOT_WORD)])
        if ch == "s":
            return (IN, [(CATEGORY, CATEGORY_SPACE)])
        if ch == "S":
            return (IN, [(CATEGORY, CATEGORY_NOT_SPACE)])

        # Anchors / boundaries.
        if ch in "bB":
            self._check_ascii_only(f"\\{ch}", esc_pos)
            return (AT, AT_BOUNDARY if ch == "b" else AT_NON_BOUNDARY)
        if ch == "A":
            return (AT, AT_BEGINNING_STRING)
        if ch == "z":
            return (AT, AT_END_STRING)
        if ch == "C":
            return (BYTE, None)

        # Common character escapes.
        if ch == "n":
            return (LITERAL, 10)
        if ch == "t":
            return (LITERAL, 9)
        if ch == "r":
            return (LITERAL, 13)
        if ch == "f":
            return (LITERAL, 12)
        if ch == "v":
            return (LITERAL, 11)
        if ch == "a":
            return (LITERAL, 7)

        # Hex escape.
        if ch == "x":
            return (LITERAL, self._hex_escape(esc_pos))
        if ch == "Q":
            return self._quoted_literal()

        # Octal escape — ``\0`` always starts one outside char classes.
        if ch == "0":
            return (LITERAL, self._octal_escape(ch, esc_pos))

        # Digit escapes 1–7 can be octal inside char classes in sre_parse
        # but outside they are group references.  We don't support
        # back-references, so treat multi-digit sequences starting with
        # 1–7 as octal (matching sre_parse behaviour when no groups
        # exist) and single digits as errors.
        if "1" <= ch <= "7" and self._octal_follows():
            return (LITERAL, self._octal_escape(ch, esc_pos))

        # Unicode property escapes.
        if ch in "pP":
            name, negate = self._unicode_property(ch, esc_pos)
            negate = negate ^ (ch == "P")
            items: list = []
            if negate:
                items.append((NEGATE, None))
            items.append((UNICODE_PROPERTY, (name, False)))
            return (IN, items)

        return self._punct_escape(ch, esc_pos)

    def _check_ascii_only(self, what: str, pos: int) -> None:
        """Reject an ASCII-only construct under :data:`UNICODE_CLASSES`."""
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
        a silent literal (``\\h`` is not ``h``).
        """
        if not ch.isascii() or ch.isalnum():
            raise self._error(f"bad escape \\{ch}", esc_pos)
        return (LITERAL, ord(ch))

    # -- shared escape helpers -----------------------------------------------

    def _hex_escape(self, esc_pos: int) -> int:
        r"""Parse ``\xNN`` or ``\x{NNNN}``."""
        if not self._at_end and self._peek() == "{":
            self._advance()
            start = self.pos
            while not self._at_end and self._peek() != "}":
                self._advance()
            if self._at_end:
                raise self._error("incomplete escape \\x{...", esc_pos)
            hex_str = self.source[start : self.pos]
            self._advance()
            if not _is_hex(hex_str):
                raise self._error(f"bad escape \\x{{{hex_str}}}", esc_pos)
            val = int(hex_str, 16)
            if val > 0x10FFFF:
                raise self._error(f"bad escape \\x{{{hex_str}}}", esc_pos)
            return val
        if self.pos + 2 > len(self.source):
            raise self._error("incomplete escape \\x", esc_pos)
        hex_str = self.source[self.pos : self.pos + 2]
        if not _is_hex(hex_str):
            raise self._error(f"bad escape \\x{hex_str}", esc_pos)
        self.pos += 2
        return int(hex_str, 16)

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
        else:
            # Single-letter form: \pL, \pN, etc.
            name = self._advance()
        if not name:
            raise self._error("empty Unicode property name", esc_pos)
        negate = False
        if name.startswith("^"):
            negate = True
            name = name[1:]
            if not name:
                raise self._error("empty Unicode property name", esc_pos)
        try:
            _resolve_property(name)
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
    ``NFABuilder(unicode_classes=True)``.

    Nodes are ``(opcode, value)`` pairs; ``(?=R)`` / ``(?!R)`` become
    ``(LOOKAHEAD, (negate, items))``, where *items* contain no anchors and
    no further look-arounds.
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
