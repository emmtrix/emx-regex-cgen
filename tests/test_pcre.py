"""Tests for ``syntax="pcre"``: patterns read as PCRE2 reads them in UTF
mode.

The expected results were recorded with PCRE2 10.46 (``libpcre2-8``, a
full match: ``PCRE2_ANCHORED | PCRE2_ENDANCHORED``).
"""

from __future__ import annotations

import re

import pytest

from emx_regex_cgen import PatternError, generate
from emx_regex_cgen.unicode_data import _pcre_binary_names, _pcre_names, resolve_property
from tests._support import build_matcher, run_matcher
from tests.test_scan import _build, _matches

LS = chr(0x2028)  # LINE SEPARATOR
IDEO_SPACE = chr(0x3000)
ARABIC_THREE = chr(0x663)  # a Unicode digit, not a quantifier count

CASES = [
    # "\g" and "\k" in a class are the letters; "a++" is possessive under
    # "(?U)" too.
    ("[\\g<1>]", "", "<", True),
    ("[\\g<1>]", "", "g", True),
    ("[\\g<1>]", "", "\\", False),
    ("[\\ka]", "", "k", True),
    ("[\\ka]", "", "x", False),
    ("x(?U)a++b", "", "xaab", True),
    ("(?U)a++a", "", "aa", False),
    ("(?U)a+?a", "", "aa", True),
    ("(?U)a?+a", "", "a", False),
    ("(?U)xa{1,3}+a", "", "xaaa", False),
    ("(?U)(?x)a+ +a", "", "aa", False),
    # $ (not multi-line): the end of the input, or before a final "\n".
    ("a$", "", "a", True),
    ("a$\\n", "", "a\n", True),
    ("a$\\n", "", "a\nb", False),
    ("a$\\n$", "", "a\n", True),
    ("a$\\n\\n", "", "a\n\n", False),
    ("(?m)a$\\n\\n", "", "a\n\n", True),
    # ^ (multi-line): not after a "\n" that ends the input.
    ("a\\n^", "m", "a\n", False),
    ("a\\n^b", "m", "a\nb", True),
    ("^", "m", "", True),
    ("a\\n^\\n", "m", "a\n\n", True),
    # \s includes VT; \h is horizontal, \v vertical white space.
    ("\\s", "", "\x0b", True),
    ("[\\s]", "", "\x0b", True),
    ("\\S", "", "\x0b", False),
    ("[^\\S]", "", "\x0b", True),
    ("\\v", "", "\x0b", True),
    ("\\v", "", "\x85", True),
    ("\\v", "", "v", False),
    ("[\\v]", "", LS, True),
    ("\\V", "", "\n", False),
    ("\\V", "", "a", True),
    ("\\h", "", "\xa0", True),
    ("\\h", "", IDEO_SPACE, True),
    ("\\h", "", "\n", False),
    ("[\\H]", "", "\t", False),
    ("[\\Ha]", "", "b", True),
    # Quantifiers: {,n} is {0,n}; blanks around the numbers.
    ("a{,2}", "", "aa", True),
    ("a{,2}", "", "aaa", False),
    ("a{ 1 , 2 }", "", "aa", True),
    ("a{\t2}", "", "aa", True),
    ("a{,}", "", "a{,}", True),
    ("a{ , }", "", "a{ , }", True),
    ("a{,2}?b", "", "b", True),
    ("a{" + ARABIC_THREE + "}", "", "a{" + ARABIC_THREE + "}", True),
    ("a{" + ARABIC_THREE + "}", "", "aaa", False),
    # Look-aheads may be repeated.
    ("(?=a)*a", "", "a", True),
    # Flag x is extended mode: Pattern_White_Space and "#" comments up to
    # "\n" are skipped (not in a class); "+?" may be split by a blank.
    (" a b # c\n d", "x", "abd", True),
    ("a\x0bb" + LS + "c", "x", "abc", True),
    ("a#c\x85b", "x", "a", True),
    ("[a b]", "x", " ", True),
    ("a\\ b", "x", "a b", True),
    ("a +?b", "x", "aab", True),
    ("(?x) a", "", "a", True),
    ("(?-x: a)", "x", " a", True),
    # Possessive quantifiers of a body whose matches have one length.
    ("a++a", "", "aa", False),
    ("a++b", "", "aab", True),
    ("[^a]*+a", "", "bba", True),
    ("[^b]*+b", "", "aab", True),
    ("a?+a", "", "a", False),
    ("a?+a", "", "aa", True),
    ("a{1,2}+a", "", "aa", False),
    ("a{1,2}+a", "", "aaa", True),
    ("a{2,}+a", "", "aaa", False),
    ("a{2}+a", "", "aaa", True),
    ("(?:ab)*+ab", "", "abab", False),
    ("(?:ab|ba)++b", "", "abbab", True),
    ("(?:ab|ba)++b", "", "abb", True),
    ("\\d++\\w", "", "123", False),
    ("\\d++\\w", "", "123x", True),
    ("(?i)a++A", "", "aA", False),
    (" a + + a", "x", "aa", False),
    ("\\Qab\\E*+b", "", "abb", False),
    ("(?=abc)++abc", "", "abc", True),
    ("(?=a)++b", "", "b", False),
    ("(?!a)?+b", "", "b", True),
    ("(?:^a){1}+b", "", "ab", True),
    ("(?:\\ba){2}+b", "", "ab", False),
    # Properties: names are loose (case, blanks, "_", "-"); a script, also
    # by its short name, is its Script_Extensions, sc= / Script= its Script.
    ("\\p{Han}", "", chr(0x3001), True),
    ("\\p{sc=Han}", "", chr(0x3001), False),
    ("\\p{Script_Extensions:Han}", "", chr(0x3001), True),
    ("\\P{Han}", "", chr(0x3001), False),
    ("[\\p{Han}]", "", chr(0x3001), True),
    ("\\p{Common}", "", chr(0x060C), True),
    ("\\p{Arabic}", "", chr(0x060C), True),
    ("\\p{sc=Arabic}", "", chr(0x060C), False),
    ("\\p{Inherited}", "", chr(0x0951), True),
    ("\\p{Devanagari}", "", chr(0x0951), True),
    ("\\p{Grek}", "", chr(0x03B1), True),
    ("\\p{Garay}", "", chr(0x10D40), True),
    ("\\p{ s c = H a n }", "", chr(0x4E00), True),
    ("\\p{Zzzz}", "", chr(0x0378), True),
    ("\\p{sc=Unknown}", "", "A", False),
    ("\\p{  ^ L u }", "", "a", True),
    ("\\p{lu}", "", "A", True),
    ("\\p{L&}", "", "A", True),
    ("\\p{l&}", "", chr(0x02B0), False),
    # Under (?i) Lu, Ll and Lt are L&; no other property is folded.
    ("\\p{Lu}", "i", "a", True),
    ("\\p{Lu}", "i", chr(0xDF), True),
    ("\\p{Lt}", "i", "a", True),
    ("[^\\p{Lu}]", "i", "a", False),
    ("\\p{Lu}", "i", chr(0xAA), False),
    ("\\p{Greek}", "i", chr(0xB5), False),
    ("[\\p{Greek}]", "i", chr(0xB5), False),
    ("\\P{Greek}", "i", chr(0xB5), True),
    ("[^\\p{Greek}]", "i", chr(0xB5), True),
    ("\\p{Common}", "i", chr(0x03BC), False),
    ("[\\p{Greek}a]", "i", "A", True),
    # Atomic groups: the first match of the group.
    ("(?>a+)a", "", "aa", False),
    ("(?>a+)b", "", "aab", True),
    ("(?>a|ab)c", "", "abc", False),
    ("(?>ab|a)c", "", "ac", True),
    ("(?>a*?)a", "", "a", True),
    ("(?>a{2,3}?)a", "", "aaa", True),
    ("(?>a{2,3}?)a", "", "aaaa", False),
    ("(?>(ab)+)ab", "", "abab", False),
    ("(?>a+|b+)b", "", "bb", False),
    ("(?>a+|b+)b", "", "ab", True),
    ("(?>a+|ab)+c", "", "aabc", False),
    ("(?>a|)*b", "", "aab", True),
    ("(?>.*)a", "", "ba", False),
    ("(?>[^,]*),", "", "ab,", True),
    ("(?>(?>a+)|b)a", "", "aa", False),
    ("(?>(?>a+|b+)|c+)c", "", "cc", False),
    ("(?>a*+|b)b", "", "b", True),
    ("(?>(?i)a+|b)b", "", "AB", False),
    ("(?>(?i)a+|b)b", "", "Ab", True),
    ("(?>(?i)a+|b)b", "", "aBb", False),
    # PCRE2's own properties Xan, Xsp, Xps, Xwd and Xuc.
    ("\\p{Xan}", "", "5", True),
    ("\\p{Xan}", "", "_", False),
    ("\\P{Xan}", "", "_", True),
    ("\\p{xan}", "", chr(0x660), True),
    ("\\p{Xsp}", "", "\x0b", True),
    ("\\p{Xps}", "", chr(0x180E), True),
    ("\\p{Xsp}", "", chr(0x200B), False),
    ("\\p{Xwd}", "", "_", True),
    ("\\p{Xwd}", "", chr(0x301), True),
    ("\\p{Xwd}", "", chr(0x903), False),
    ("\\p{Xuc}", "", "@", True),
    ("\\p{Xuc}", "", "a", False),
    ("\\p{Xuc}", "", chr(0xA0), True),
    ("[^\\p{Xuc}]", "", "a", True),
    ("\\p{^Xwd}", "", "-", True),
    # Escapes: \e, \cX (upper case, XOR 0x40), \o{..}, a short \x, blanks
    # in braces, \N{U+hh}, a non-ASCII character.
    ("\\e", "", "\x1b", True),
    ("\\ca\\c[\\c:\\c?", "", "\x01\x1bz\x7f", True),
    ("\\o{101}\\o{ 102 }", "", "AB", True),
    ("\\xBz", "", "\x0bz", True),
    ("\\x{ 41 }", "", "A", True),
    ("\\N{U+41}+", "", "AA", True),
    ("\\N{ U+41\t}\\x{\t42 }", "", "AB", True),
    ("[\\N{U+41}-Z]", "", "Q", True),
    ("\\" + chr(0xE9), "", chr(0xE9), True),
    # \N is any character but "\n", whatever the flags; \N{2} repeats it.
    ("\\N{2}", "", "ab", True),
    ("(?s)\\N", "", "\n", False),
    # \R is a line break, "\r\n" taken whole.
    ("\\R", "", chr(0x2028), True),
    ("\\R+", "", "\r\n\n", True),
    ("\\R\\n", "", "\r\n", False),
    ("\\R{2}", "", "\r\n", False),
    # \Z is the end of the input or before a final "\n"; \G the start.
    ("a\\Z\\n", "", "a\n", True),
    ("a\\Z", "", "a\n", False),
    ("\\Gab", "", "ab", True),
    ("a\\Gb", "", "ab", False),
    # \E alone is ignored; in a class [\b] is a backspace, \1 to \7 are
    # octal and \8, \9 are the digits.
    ("a\\E+", "", "aa", True),
    ("[a\\E-\\Ec]", "", "b", True),
    ("[\\b]", "", "\x08", True),
    ("[\\1]", "", "\x01", True),
    ("[\\8\\9]", "", "9", True),
    # \Q...\E in a class: quoted characters are literals ("-" and "]"
    # too) but may end a range; marks at the start are skipped.
    ("[\\Qa-z\\E]", "", "q", False),
    ("[\\Qa-z\\E]", "", "-", True),
    ("[\\Qa\\E-z]", "", "q", True),
    ("[z\\Qa-d]\\E]", "", "]", True),
    ("[a-\\Q\\E]", "", "-", True),
    ("[\\Q^\\Ea]", "", "^", True),
    ("[\\E^\\Q\\E]a]", "", "]", False),
    ("[\\E^\\Q\\E]a]", "", "b", True),
    # (?#...) comments end at the first ")" ("\\" is no escape there); a
    # quantifier after one repeats the item before it.
    ("a(?#x){3}", "", "aaa", True),
    ("a+(?#x)?b", "", "aab", True),
    ("(?#a(b)c", "", "c", True),
    ("a{(?#x),2}", "", "a{,2}", True),
    # Callouts (?C), (?Cn), (?C"text") match the empty string.
    ("a(?C)b(?C255)c", "", "abc", True),
    ("a(?C\"x)y\")b(?C'p''q')c(?C{z{})d", "", "abcd", True),
    # Named groups (?'name'...); branch reset (?|...) numbers the captures
    # of each alternative from the same number on.
    ("(?'abc'\\w+):x", "", "ab:x", True),
    ("(?|(a)|(b)(c))d", "", "bcd", True),
    ("(?|(?'a'x)|(?'a'y))+", "", "xy", True),
    # Look-behind of one character, class or anchor; before the input there
    # is no character; an empty one always holds, a negative one never.
    ("a(?<=a)b", "", "ab", True),
    ("(?<=a)b", "", "b", False),
    ("f(?<=[^f])X", "", "fX", False),
    ("(?i)a(?<=A)b", "", "ab", True),
    ("a\\n\\z(?<!\\n)", "", "a\n", False),
    ("b(?<!^)a", "", "ba", True),
    ("a(?<=)+", "", "a", True),
    ("(?<!)*a", "", "a", True),
    ("(?>a(?<!)|a)b", "", "ab", True),
    # Alternatives of one character; an assertion as the body.
    ("(?<=a|b)c", "", "ac", False),
    ("x(?<=a|b)", "", "x", False),
    ("e(?<!(c|d))", "", "e", True),
    ("c(?<!(c|d))", "", "c", False),
    ("(?i)A(?<=a|b)", "", "A", True),
    ("a(?<=$)\n", "", "a\n", True),
    ("a(?<!$)\n", "", "a\n", False),
    ("a(?<!\\Z)b", "", "ab", True),
    ("(?m)b\n(?<=^)a", "", "b\na", True),
    ("(?m)b(?<=^)a", "", "ba", False),
    # (*FAIL) / (*F) never match; (*MARK:n) / (*:n) match the empty string;
    # start options that do not change what matches are skipped.
    ("a(*FAIL)|b", "", "b", True),
    ("a(*F:X)|a", "", "a", True),
    ("a(*MARK:A)b(*:B)", "", "ab", True),
    ("(*UTF)(*NO_JIT)(*LIMIT_MATCH=6)a+", "", "aa", True),
    # Alpha assertions: (*pla:X) is (?=X), (*nlb:X) is (?<!X), ...
    ("(*pla:foo).{6}", "", "foobar", True),
    ("(*negative_lookahead:foo)...", "", "foo", False),
    ("a(*plb:a)b", "", "ab", True),
    ("a(*nlb:a)b", "", "ab", False),
    ("(*atomic:a+)\\w", "", "aaa", False),
    ("(*atomic:a+)\\w", "", "aab", True),
    ("(*pla:a)+a", "", "a", True),
    # Binary properties (long or short name) and Bidi_Class (short value).
    ("\\p{bidicontrol}", "", "\u200e", True),
    ("\\P{Bidi_C}", "", "\u200e", False),
    ("\\p{Alpha}", "", "\u0301", False),
    ("\\p{alphabetic}", "", "\u0345", True),
    ("\\p{White Space}", "", "\x85", True),
    ("[^\\p{space}\\d]", "", "\t", False),
    ("\\p{Join_Control}", "", "\u200d", True),
    ("\\p{NChar}", "", "\ufdd0", True),
    ("\\p{ExtPict}", "", "\U0001f600", True),
    ("\\p{Bidi_M}", "", "(", True),
    ("\\p{Bidi_M}", "", "\u2140", False),  # PCRE2: BidiMirroring.txt
    ("\\p{bidi class:L}", "", "a", True),
    ("\\p{bc = al}", "", "\u0627", True),
    ("\\p{bidiclass:AN}", "", "\u0660", True),
    ("\\p{bc=R}", "", "\u05ff", True),  # unassigned: R by default
    ("(?i)\\p{Upper}", "", "a", False),
    # (?^) unsets i, m, n, s and x; J and n do not change what matches.
    ("(?i)a(?^)a", "", "Aa", True),
    ("(?i)a(?^)a", "", "AA", False),
    ("(?i)a(?^i)a", "", "AA", True),
    ("(?s)(?^:.)", "", "\n", False),
    ("(?^x)a b", "", "ab", True),
    ("(?J)(?<a>x)(?<a>y)", "", "xy", True),
    ("(?n)(a)", "", "a", True),
    ("(?^n)(a)", "", "a", True),
    ("(?x)(?-xx)a b", "", "a b", True),
    # (?r): under (?i) an ASCII and a non-ASCII character never match each
    # other (U+212A Kelvin sign, U+017F long s); folds on one side stay.
    ("(?ir)k", "", "K", True),
    ("(?ir)k", "", "\u212a", False),
    ("(?i)k", "", "\u212a", True),
    ("(?ir)\\x{212a}", "", "k", False),
    ("(?ir)\\x{212a}", "", "\u212a", True),
    ("(?ir)[a-z]", "", "\u017f", False),
    ("(?ir)[^k]", "", "\u212a", True),
    ("(?ir)\\w", "", "\u212a", False),
    ("(?ir)\\xb5", "", "\u039c", True),
    ("(?ir)\\xdf", "", "\u1e9e", True),
    ("(?ir)\\x{3a3}", "", "\u03c2", True),
    ("(?ir)\\p{Lu}", "", "\u212a", True),
    ("(?r)k", "", "K", False),
    ("(?i)(?r:k)k", "", "\u212a\u212a", False),
    ("(?i)(?r:k)k", "", "K\u212a", True),
    ("(?ir)(?-r)k", "", "\u212a", True),
    ("(?ir)(?^i)k", "", "\u212a", True),
    ("(?ir)(?=k).", "", "\u212a", False),
    ("(?i).(?<=s)a", "", "\u017fa", True),
    ("(?ir).(?<=s)a", "", "\u017fa", False),
    ("(?ir:(s))(?i)(?1)", "", "s\u017f", False),
    ("(?x)(?-xx)a b", "", "ab", False),
    # (?xx): a class skips unescaped spaces and tabs too; (?x) unsets xx.
    ("(?xx)[a b]", "", " ", False),
    ("(?xx)[a\tb]", "", "b", True),
    ("(?xx)[a\nb]", "", "\n", True),
    ("(?xx)[a\\ b]", "", " ", True),
    ("(?xx)[ ^a]", "", "^", True),
    ("(?xx)[ ^a]", "", "b", True),
    ("(?xx)[ ^a]", "", "a", False),
    ("(?xx)[ ]a]", "", "]", True),
    ("(?xx)[a - c]", "", "b", True),
    ("(?xx)[a- c]", "", "-", False),
    ("(?xx)[\\Q \\E]", "", " ", True),
    ("(?xx)(?x)[a b]", "", " ", True),
    ("(?xx)(?-x)[a b]", "", " ", True),
    ("(?xx)(?^)[a b]", "", " ", True),
    ("(?x)(?xx:[a b])", "", " ", False),
    ("(?xxx)[a b]", "", " ", False),
    # A group that sets xx anywhere keeps it; x alone unsets it.
    ("(?xxix)[a b]", "", " ", False),
    ("(?xix)[a b]", "", " ", True),
    ("(?xx)(?ix)[a b]", "", " ", True),
    ("(?x-x)[a b]", "", " ", True),
    # [[:<:]] is \b(?=\w), [[:>:]] \b(?<=\w); a quantifier repeats the
    # look-around only.
    ("[[:<:]]red[[:>:]]", "", "red", True),
    ("a[[:<:]]b", "", "ab", False),
    ("a[[:<:]]?b", "", "ab", False),
    ("a[[:>:]] ", "", "a ", True),
    ("[[:<:]]\u00e9", "", "\u00e9", False),
    ("(*UCP)[[:<:]]\u00e9", "", "\u00e9", True),
    ("(?i-)a", "", "A", True),
    # \K only moves the reported start: a full match is unchanged.
    ("a\\Kb", "", "ab", True),
    ("a\\Kb", "", "b", False),
    ("\\K", "", "", True),
    ("(?>a\\K)b", "", "ab", True),
    ("a(?:\\K)+", "", "a", True),
    ("(?x)a \\K b", "", "ab", True),
    # Conditional groups: (?(C)Y|N) is CY|C'N for a look-around C.
    ("(?(?=a)ab|cd)", "", "ab", True),
    ("(?(?=a)ab|cd)", "", "cd", True),
    ("(?(?=a)ab|cd)", "", "ad", False),
    ("(?(?=a)ab)", "", "", True),
    ("(?(?=a)ab)", "", "b", False),
    ("(?(?!a)b|ab)", "", "ab", True),
    ("(?(?!a)b|ab)", "", "a", False),
    ("a(?(?<=a)b|c)", "", "ab", True),
    ("a(?(?<=a)b|c)", "", "ac", False),
    ("x(?(?<!a)b|c)", "", "xb", True),
    ("(?(*pla:a)ab|cd)", "", "cd", True),
    ("x(?(*negative_lookbehind:x)b|c)", "", "xc", True),
    ("(?(?C1)(?=a)ab|cd)", "", "cd", True),
    ("(?(?=b)(?:b|c))", "", "c", False),  # no "no" branch: empty
    ("(?(?=a)a)*b", "", "aab", True),
    ("(?(?=(a))a|b)(c)", "", "bc", True),
    ("(?(?=a)(?i)ab|cd)", "", "aB", True),
    ("(?x)(?(?=a) a b | c d )", "", "cd", True),
    ("(?(VERSION>=10.4)yes|no)", "", "yes", True),
    ("(?(VERSION>=10.5)yes|no)", "", "no", True),
    ("(?(VERSION=10.46)yes|no)", "", "yes", True),
    ("(?(VERSION>=11)yes|no)", "", "no", True),
    ("(?(VERSION=8)yes){3}", "", "", True),
    # Group conditions: the groups set on the path so far (they stay set).
    ("(x)?(?(1)a|b)", "", "xa", True),
    ("(x)?(?(1)a|b)", "", "b", True),
    ("(x)?(?(1)a|b)", "", "xb", False),
    ("^(?:(a)|b)+(?(1)x|y)$", "", "abx", True),
    ("^(?:(a)|b)+(?(1)x|y)$", "", "aby", False),
    ("^(?:(a)|b)+(?(1)x|y)$", "", "bby", True),
    ("^(?:(a)|b)*?(?(1)x|y)$", "", "bax", True),
    ("^(a(?(1)x|y))+$", "", "ayax", True),
    ("^(a(?(1)x|y))+$", "", "ayay", False),
    ("^(?(2)x|y)(a)(b)?$", "", "yab", True),
    ("^(?:(?(2)x|y)(a)(b)?)+$", "", "yabxa", True),
    ("^(?:(?(2)x|y)(a)(b)?)+$", "", "yabya", False),
    ("^(?:(a)|b){0,3}(?(1)x|y)$", "", "bbay", False),
    ("^(?:(a)|b){0,3}(?(1)x|y)$", "", "bby", True),
    ("^(?!(a)b)a(?(1)x|y)$", "", "ay", True),  # a negative look-ahead sets none
    ("^((b)?a)(?1)(?(2)x|y)$", "", "baax", True),
    ("^((b)?a)(?1)(?(2)x|y)$", "", "abay", True),  # a call resets its captures
    ("^(?(1)x|y)(?1)(a)$", "", "yaa", True),
    ("^(?<n>a)?(?(n)x|y)$", "", "ax", True),
    ("^(?<n>a)?(?(<n>)x|y)$", "", "y", True),
    ("^(?<n>a)?(?('n')x|y)$", "", "ay", False),
    ("(?J)^(?:(?<n>a)|(?<n>b))(?(n)x|y)$", "", "bx", True),
    ("^(?|(a)|(b))(?(1)x|y)$", "", "bx", True),
    ("^(a)?(?(+1)x|y)(b)?$", "", "ay", True),
    ("^(abc)?(?(-1)X|Y)$", "", "abcX", True),
    ("(?<VERSION>a)(?(VERSION)b)", "", "ab", True),
    # (*UCP): \d, \s, \w, \b and the POSIX classes are Unicode; (?a..)
    # keeps some ASCII: aD \d, aS \s, aW \w and \b, aP POSIX, aT [:digit:].
    ("(*UCP)\\d", "", "\u0663", True),
    # Assertions at the start of a look-ahead look at its position:
    # "(?=^a)" is "^(?=a)", "(?!^a)" is "(?<!^)|^(?!a)".
    ("(?!^)abc", "", "abc", False),
    ("a(?!^)b", "", "ab", True),
    ("(?=^)abc", "", "abc", True),
    ("a(?=^)b", "", "ab", False),
    ("(?!\\A)x", "", "x", False),
    ("(?=^a|b)[ab]", "", "b", True),
    ("(?!^a|b)[ab]", "", "a", False),
    ("(?!^a|b)[ab]", "", "b", False),
    ("(?!^b)[ab]", "", "a", True),
    ("a\\n(?=(?m)^a)a", "", "a\na", True),
    ("a\\n(?!(?m)^)a", "", "a\na", False),
    ("(?m)a(?<!^)", "", "a", True),
    ("(?m)a\\n(?<!^)", "", "a\n", True),
    ("(?(?=^.*b)b|^)", "", "b", True),
    ("(?(?=^.*b)b|^)", "", "", True),
    ("(?(?=^)|^)b", "", "b", True),
    ("(?=\\ba)\\w+", "", "ab", True),
    ("(?!\\ba)\\w+", "", "ab", False),
    ("(?!(?<!^)a)a", "", "a", True),
    ("b(?!(?<!^)a)a", "", "ba", False),
    ("(?!(?<!\\b)a)\\wa", "", "xa", True),
    ("(?!(?!^)a)a", "", "a", True),
    ("b(?!(?!^)a)a", "", "ba", False),
    # (*NOTEMPTY) and (*NOTEMPTY_ATSTART): a full match of the empty input
    # is the only empty one.
    ("(*NOTEMPTY)a*?b*?", "", "", False),
    ("(*NOTEMPTY)a*?b*?", "", "ab", True),
    ("(*NOTEMPTY_ATSTART)a*", "", "", False),
    ("(*NOTEMPTY_ATSTART)a*", "", "aa", True),
    ("(*NOTEMPTY_ATSTART)a\\K", "", "a", True),
    ("(*UTF)(*NOTEMPTY)", "", "", False),
    ("(*NOTEMPTY)(?=a)a*", "", "a", True),
    # Newline conventions: what ".", "\N", "^", "$" and "\Z" see as a newline.
    ("(*CR)a.b", "", "a\rb", False),
    ("(*CR)a.b", "", "a\nb", True),
    ("(*CR)a$\\r", "", "a\r", True),
    ("(*CR)(*LF).", "", "\r", True),
    ("(*CRLF)a.b", "", "a\rb", True),
    ("(*CRLF)..", "", "\r\n", False),
    ("(*CRLF)(?s:.)(?-s:.)", "", "\r\n", True),
    ("(*CRLF)\\N\\n", "", "\r\n", False),
    ("(*CRLF)(?m)a$\\r\\n^b", "", "a\r\nb", True),
    ("(*CRLF)(?m)a\\r$\\n", "", "a\r\n", False),
    ("(*CRLF)(?m)\\r^\\n", "", "\r\n", False),
    ("(*CRLF)a\\Z\\r\\n", "", "a\r\n", True),
    ("(*CRLF)a$\\n", "", "a\n", False),
    ("(*ANYCRLF).", "", "\r", False),
    ("(*ANYCRLF).", "", "\x85", True),
    ("(*ANYCRLF)(?m)\\r^\\n", "", "\r\n", True),
    ("(*ANYCRLF)a$\\r\\n", "", "a\r\n", True),
    ("(*ANY).", "", "\u2028", False),
    ("(*ANY)(?s).", "", "\u2028", True),
    ("(*ANY)(?m)a$\\x85^b", "", "a\x85b", True),
    ("(*ANY)(?m)^$", "", "", True),
    ("(*NUL)\\N", "", "\x00", False),
    ("(*NUL)^.*", "", "a\n", True),
    ("(*NUL)a$\\x00", "", "a\x00", True),
    ("(*BSR_ANYCRLF)\\R", "", "\x0b", False),
    ("(*BSR_ANYCRLF)\\R", "", "\r\n", True),
    ("(*BSR_ANYCRLF)(*BSR_UNICODE)\\R", "", "\x0b", True),
    # A "#" comment of (?x) ends after a newline of the convention.
    ("(*CR)(?x)a#c\rb", "", "ab", True),
    ("(*CR)(?x)a#c\nb", "", "ab", False),
    ("(*CRLF)(?x)a#c\r\nb", "", "ab", True),
    ("(*CRLF)(?x)a#c\nb", "", "ab", False),
    ("(*ANY)(?x)a#c b", "", "ab", True),
    ("(*NUL)(?x)a#c\r\nb\x00c", "", "ac", True),
    ("(*UCP)[^\\D]", "", "\u0663", True),
    ("(*UCP)\\s", "", "\u2003", True),
    ("(*UCP)\\w", "", "\u0300", True),
    ("(*UCP)\\w", "", "\u203f", True),
    ("(*UCP)[\\W]", "", "\u00e9", False),
    ("(*UCP)\u00e9\\b", "", "\u00e9", True),
    ("\u00e9\\b", "", "\u00e9", False),
    ("(*UCP)a\\B\u0300", "", "a\u0300", True),
    ("(*UCP)!\\b", "", "!", False),
    ("(*UCP)[[:alpha:]]", "", "\u00e9", True),
    ("(*UCP)[[:^digit:]]", "", "\u0663", False),
    ("(*UCP)[[:blank:]]", "", "\u2003", True),
    ("(*UCP)[[:graph:]]", "", "\u200b", True),
    ("(*UCP)[[:graph:]]", "", "\u061c", False),
    ("(*UCP)[[:print:]]", "", "\u180e", True),
    ("(*UCP)[[:punct:]]", "", "$", True),
    ("(*UCP)[[:punct:]]", "", "\u00a2", False),
    ("(*UCP)[[:xdigit:]]", "", "\uff21", True),
    ("(*UCP)(?i)[[:lower:]]", "", "A", False),
    ("(*UCP)(?i)[[:upper:]]", "", "\u00c9", True),
    ("(*UCP)(?a)\\d", "", "\u0663", False),
    ("(*UCP)(?aD)[[:digit:]]", "", "\u0663", True),
    ("(*UCP)(?aT)[[:digit:]]", "", "\u0663", False),
    ("(*UCP)(?aT)\\d", "", "\u0663", True),
    ("(*UCP)(?aP)[[:alpha:]]", "", "\u00e9", False),
    ("(*UCP)(?aW)\\w", "", "\u00e9", False),
    ("(*UCP)(?aW)\u00e9\\b", "", "\u00e9", False),
    ("(*UCP)(?aS)\\s", "", "\u2003", False),
    ("(*UCP)(?a)(?-aD)\\d", "", "\u0663", True),
    ("(*UCP)(?aD)(?^)\\d", "", "\u0663", False),
    ("(*UCP)\\d(?a)\\d(?-a)\\d", "", "\u06633\u0663", True),
    ("(*UCP)(?a:\\d)\\d", "", "\u0663\u0663", False),
    ("(?a)\\d", "", "3", True),
    # Caseless, \w, \W and the POSIX classes fold within ASCII only:
    # not to U+212A (Kelvin sign) or U+017F (long s); [a-z] does.
    ("(?i)\\w", "", "\u212a", False),
    ("(?i)\\w", "", "\u017f", False),
    ("(?i)[^\\W]", "", "\u212a", False),
    ("(?i)\\W", "", "\u017f", True),
    ("(?i)[[:alpha:]]", "", "\u212a", False),
    ("(?i)[[:^alpha:]]", "", "\u017f", True),
    ("(?i)[[:lower:]]", "", "A", True),
    ("(?i)[a-z]", "", "\u212a", True),
    ("(*UCP)(?i)\\w", "", "\u212a", True),
    ("(*UCP)(?i)[[:ascii:]]", "", "\u212a", False),
    ("(*UCP)(?i)(?aW)\\w", "", "\u212a", False),
    ("(?i).(?<=\\w)x", "", "\u212ax", False),
    ("(?i).(?<=\\w)x", "", "kx", True),
    # Look-behind of alternatives of more characters ("ab?c" is "abc" or
    # "ac"), maybe led by a start anchor.
    ("ab(?<=ab)c", "", "abc", True),
    ("ab(?<!ab)c", "", "abc", False),
    ("xb(?<!ab)c", "", "xbc", True),
    (".*(?<=bullock|donkey)-cart", "", "donkey-cart", True),
    (".*(?<=bullock|donkey)-cart", "", "monkey-cart", False),
    (".*(?<=^ab)c", "", "xabc", False),
    ("(?m)(?s).*(?<=^ab)c", "", "x\nabc", True),
    ("(?m)(?s).*(?<=(?i:^a)b)c", "", "x\nabc", True),
    ("(?m)(?s).*(?<=(?i:^a)b)c", "", "x\nzabc", False),
    ("(?<=^a{255})c", "", "c", False),
    ("\\d+(?<=\\d{3})x", "", "12x", False),
    ("..(?<=ab?c)", "", "ac", True),
    (".*(?<=\\d{2,3}|ABC).", "", "1x", False),
    (".*(?<=a(b?c){2}d)X", "", "abcccdX", False),
    (".*(?<=a(b?c){2}d)X", "", "xabcbcdX", True),
    ("\\w*(?<=(?i:a)b)", "", "xAB", False),
    (".+(?<=\\x{100}{2})X", "", "a\u0100X", False),
    ("x*(?<=^|y)", "", "xx", False),
    (".*(?<=abc|)", "", "zz", True),
    ("(?<!a?)x", "", "x", False),
    ("xb(?(?<=ab)c|d)", "", "xbd", True),
    # Subroutine calls: the group's content under the group's options.
    ("(?i:(a))(?1)", "", "aA", True),
    ("(a)(?i)(?1)", "", "aA", False),
    ("(?s)(.)(?-s)(?1)", "", "a\n", True),
    ("(?m:(^a))(?1)", "", "aa", False),
    ("^(?|(abc)|(def))(?1)", "", "defabc", True),
    ("^(?|(abc)|(def))(?1)", "", "defdef", False),
    ("(?J)(?<a>x)(?<a>y)(?&a)", "", "xyx", True),
    ("(a)(?-1)", "", "aa", True),
    ("(?+1)(a)", "", "aa", True),
    ("(a)\\g<1>", "", "aa", True),
    ("(a)\\g'-1'", "", "aa", True),
    ("\\g<+1>(a)", "", "aa", True),
    ("(?<n>a)\\g<n>", "", "aa", True),
    ("(?<n>a)(?P>n)", "", "aa", True),
    ("(a|ab)(?1)c", "", "aabc", True),
    ("(?1)(a(b)|(c))", "", "cab", True),
    ("(?1)*(a)", "", "aaa", True),
    ("((?2))(a)", "", "aa", True),
    ("(?(DEFINE)(a))", "", "", True),
    ("(?(DEFINE)(a))(?1)", "", "a", True),
    ("(?(DEFINE)(?<byte>2[0-4]\\d|25[0-5]|1\\d\\d|[1-9]?\\d))"
     "(?&byte)(\\.(?&byte)){3}", "", "10.0.255.1", True),
    ("(?(DEFINE)(?<byte>2[0-4]\\d|25[0-5]|1\\d\\d|[1-9]?\\d))"
     "(?&byte)(\\.(?&byte)){3}", "", "10.0.256.1", False),
    ("(?x)(?(DEFINE) (?<A> a ) )(?&A) b", "", "ab", True),
    ("(?n)(a)(?<x>b)(?1)", "", "abb", True),
    ("(?n)(a)(?-n)(b)(?1)", "", "abb", True),
    ("(a\\Kb)(?=(?1))", "", "abab", False),
    ("(?(DEFINE)(?<a>a)(?<b>(?&a)(?&a)))(?&b)", "", "aa", True),
    ("(?(DEFINE)(?<a>a(?&a)))x", "", "x", True),
    ("(?(DEFINE)(?x)(?<A> a ))(?&A) b", "", "a b", True),
    # \X: one extended grapheme cluster as PCRE2 splits it (no GB9c), never
    # less; regional indicators pair from the start of a run of them.
    ("\\X", "", "e\u0301", True),
    ("\\X", "", "e\u0301x", False),
    ("\\X", "", "\r\n", True),
    ("\\X\\X", "", "\n\r", True),
    ("\\X", "", "\u0915\u093f", True),
    ("\\X", "", "\u1100\u1161\u11a8", True),
    ("\\X", "", "\u0600a", True),
    ("\\X", "", "\U0001f1e9\U0001f1ea", True),
    ("\\X", "", "\U0001f1e9\U0001f1ea\U0001f1e9", False),
    ("\\X\\X", "", "\U0001f1e9\U0001f1ea\U0001f1e9", True),
    ("\\X", "", "\U0001f468\u0308\u200d\U0001f469", True),
    ("\\X", "", "a\u200d\U0001f469", False),
    ("(?i)\\X", "", "a\u0301", True),
    ("\\X", "", "", False),
    # A greedy \X repeat backs up to where PCRE's table breaks between two
    # characters, not to the cluster ends: over a run of regional indicators.
    ("\\X*(.)", "", "\U0001f1e9\U0001f1ea\U0001f1e9", False),
    # A group gives back whole clusters.
    ("(\\X)*(.)", "", "\U0001f1e9\U0001f1ea\U0001f1e9", True),
    ("(?:\\X)*(.)", "", "\U0001f1e9\U0001f1ea\U0001f1e9", True),
    ("\\X*?(.)", "", "\U0001f1e9\U0001f1ea\U0001f1e9", True),
    ("\\X+(.)", "", "a\u200d\U0001f469", True),
    ("\\X{2}(.)", "", "a\u0301bc", True),
    ("\\X++", "", "ab", True),
    ("\\X*+.", "", "ab", False),
    ("(?>\\X{2})c", "", "a\u0301bc", True),
    # Extended classes: & binds tighter, the others go left to right.
    ("(?[ [\\d] + \\n & [\\n\\t] ])", "", "5", True),
    ("(?[ [\\d] + \\n & [\\n\\t] ])", "", "\t", False),
    ("(?[ [\\d] - [2] + [2] ])", "", "2", True),
    ("(?[ [\\d] - ([2] + [2]) ])", "", "2", False),
    ("(?[ [AC] ^ [BC] ])", "", "B", True),
    ("(?[ [AC] ^ [BC] ])", "", "C", False),
    ("(?[ !\\n & [^\\n\\t] ])", "", "a", True),
    ("(?[ \\p{L} - \\p{Lu} ])", "", "A", False),
    ("^(?[ [ab] ])+c$", "", "abac", True),
    # Blanks are skipped inside its bracket classes too.
    ("(?[ [a - c] ])", "", "b", True),
    ("(?[ [a b] ])", "", " ", False),
    ("(?[ [ ^a] ])", "", "b", True),
    # (?i) folds each operand first; a POSIX class within ASCII.
    ("(?i)(?[ ![k] ])", "", "\u212a", False),
    ("(?i)(?[ [\\x{212a}] ])", "", "k", True),
    ("(?i)(?[ [:upper:] ])", "", "\u212a", False),
]

# \X after a character that may be a regional indicator: the byte
# construction counts the regional indicators before it (no bitnfa).
GRAPHEME_LOOKBEHIND_CASES = [
    (".\\X", "\U0001f1e9\U0001f1ea\U0001f1e9", False),
    (".\\X\\X", "\U0001f1e9\U0001f1ea\U0001f1e9\U0001f1ea", True),
    (".\\X", "a\U0001f1e9\U0001f1ea", True),
]


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(("pattern", "flags", "subject", "expected"), CASES)
def test_full_match(
    pattern: str, flags: str, subject: str, expected: bool, engine: str, tmp_path
) -> None:
    exe = build_matcher(pattern, tmp_path, engine=engine, flags=flags, syntax="pcre")
    assert run_matcher(exe, subject, tmp_path) is expected


@pytest.mark.parametrize(("pattern", "subject", "expected"), GRAPHEME_LOOKBEHIND_CASES)
def test_grapheme_after_regional_indicator(
    pattern: str, subject: str, expected: bool, tmp_path
) -> None:
    exe = build_matcher(pattern, tmp_path, syntax="pcre")
    assert run_matcher(exe, subject, tmp_path) is expected


# Searches: PCRE2's matches (byte offsets), the next one starting at the
# end of the last.
SCAN_CASES = [
    ("a$", "", "a\na\n", [(2, 3)]),
    ("a$", "", "aa", [(1, 2)]),
    ("^a", "m", "a\na\n", [(0, 1), (2, 3)]),
    ("\\n^", "m", "\n\n", [(0, 1)]),
    ("\\h+|\\v", "", "a \t\n\xa0b", [(1, 3), (3, 4), (4, 6)]),
    ("\\s+$", "", "a  \n", [(1, 4)]),
    ("a\\X", "", "ab", [(0, 2)]),
    ("a\\X*", "", "abc", [(0, 3)]),
    ("a\\X?", "", "abc", [(0, 2)]),
    ("a\\X*b", "", "abab", [(0, 4)]),
    ("a\\X*?b", "", "a\u0301bab", [(0, 4), (4, 6)]),
    ("a(?:\\X)*b", "", "abab", [(0, 4)]),
]


@pytest.mark.parametrize("unit", ["byte", "codepoint"])
@pytest.mark.parametrize(("pattern", "flags", "subject", "expected"), SCAN_CASES)
def test_scan(pattern: str, flags: str, subject: str, expected, unit: str, tmp_path) -> None:
    exe = _build(pattern, tmp_path, flags=flags, syntax="pcre", unit=unit)
    assert _matches(exe, subject.encode()) == expected


def test_unicode_classes(tmp_path) -> None:
    """With unicode_classes, \\s is White_Space (as PCRE2's ucp)."""
    exe = build_matcher(r"\s", tmp_path, syntax="pcre", unicode_classes=True)
    assert run_matcher(exe, IDEO_SPACE, tmp_path)
    assert run_matcher(exe, "\x0b", tmp_path)


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("[\\d-z]", "bad character class range"),
        ("[a-\\h]", "bad character class range"),
        ("$*a", "quantifier does not follow a repeatable item"),
        ("(?m)^?a", "quantifier does not follow a repeatable item"),
        ("\\b+a", "quantifier does not follow a repeatable item"),
        ("(a|bc)++", "only supported of a group whose matches have one length"),
        ("(?:\\ba)*+", "start anchor or word boundary inside a possessive repeat"),
        ("(?>a+b)", "atomic group is only supported of matches of one length"),
        ("(?>.*a)", "atomic group is only supported of matches of one length"),
        ("(?>\\ba|b+)", "start anchor or word boundary inside an atomic group"),
        ("(?>(?:\\ba)+)", "start anchor or word boundary inside an atomic group"),
        ("\\p{Letter}", "unknown Unicode property name: 'Letter'"),
        ("\\p{Hrkt}", "unknown Unicode property name: 'Hrkt'"),
        ("\\p{gc=Lu}", "unknown Unicode property name: 'gc=Lu'"),
        ("\\p{sc=Lu}", "unknown Unicode property name: 'sc=Lu'"),
        ("\\p{sc=}", "unknown Unicode property name: 'sc='"),
        ("\\p{Hyphen}", "unknown Unicode property name: 'Hyphen'"),
        ("\\p{Other_Alphabetic}", "unknown Unicode property name"),
        ("\\p{bc=Arabic_Letter}", "unknown Unicode property name"),
        ("\\p{bidiclass}", "unknown Unicode property name"),
        ("\\N{name}", "only \\\\N\\{U\\+hh\\}"),
        ("[\\N]", "bad escape"),
        ("[\\R]", "bad escape"),
        ("\\c", "bad escape"),
        ("\\x", "incomplete escape"),
        ("\\x{d800}", "bad escape"),
        ("\\N{U+D800}", "bad escape"),
        ("\\o{8}", "bad escape"),
        ("\\E+", "nothing to repeat"),
        ("a\\Z+", "quantifier does not follow a repeatable item"),
        ("\\N{U+ 41}", "bad escape"),
        ("[a\\Q]", "unterminated character set"),
        ("[a-\\Q-\\E]", "bad character class range"),
        ("(?#x", "end pattern in group"),
        ("(?#x)+", "nothing to repeat"),
        ("(?#a\\)b)", "unbalanced parenthesis"),
        ("a(?C1)+", "nothing to repeat"),
        ("a(?C256)", "greater than 255"),
        ("a(?C{x}})", "missing \\) after \\(\\?C"),
        ("a(?C\"x)", "missing terminating delimiter"),
        ("a(?Cx)", "missing \\) after \\(\\?C"),
        ("a(?C" + chr(0xB2) + ")", "missing \\) after \\(\\?C"),
        ("a(?C" + chr(0x661) + ")", "missing \\) after \\(\\?C"),
        ("(?'1a'x)", "must start with a non-digit"),
        ("(?'a'x", "missing \\), unterminated subpattern"),
        ("(?|a", "missing \\), unterminated subpattern"),
        ("(?|(?'a'x)|(?'b'y))", "different names for subpatterns of the same number"),
        ("(?<=a+)b", "look-behind is only supported of one character or anchor, or of bounded"),
        ("(?<=a(?=b))b", "look-behind is only supported of one character or anchor, or of"),
        ("(?<=a$)", "look-behind is only supported of one character or anchor, or of"),
        ("(?<=a^b)c", "look-behind is only supported of one character or anchor, or of"),
        ("(?<=a{256})b", "look-behind is only supported of one character or anchor, or of"),
        ("(?<=a{255}b)c", "look-behind is only supported of one character or anchor, or of"),
        ("(?<=(?:(?:a{255}){255}){255})c", "look-behind is only supported of one character or"),
        ("(?=a^)", "start anchor or word boundary inside look-ahead"),
        ("(?=\\A(?:a|^b))", "start anchor or word boundary inside look-ahead"),
        ("(?!a(?<!^))", "start anchor or word boundary inside look-ahead"),
        ("(*F)+", "quantifier does not follow a repeatable item"),
        ("a(*:A)?", "quantifier does not follow a repeatable item"),
        ("a(*:)b", "verb \\(\\*:\\) is not supported"),
        ("a(*THEN)b", "verb \\(\\*THEN\\) is not supported"),
        ("a(*UTF)", "verb \\(\\*UTF\\) is not supported"),
        ("a(*CRLF)", "verb \\(\\*CRLF\\) is not supported"),
        ("(*:a", "\\(\\*VERB\\) not terminated"),
        ("a(*LIMIT_MATCH=1)", "verb \\(\\*LIMIT_MATCH=1\\) is not supported"),
        ("(*LIMIT_MATCH=4294967290)a", "number in \\(\\*LIMIT_...\\) is too big"),
        ("(*napla:a)a", "group \\(\\*napla:...\\) is not supported"),
        ("a\\K+", "quantifier does not follow a repeatable item"),
        ("a\\K{2}", "quantifier does not follow a repeatable item"),
        ("(?=a\\K)a", "\\\\K is not allowed in a look-around assertion"),
        ("(?<=a\\K)b", "\\\\K is not allowed in a look-around assertion"),
        ("(*pla:a\\K)a", "\\\\K is not allowed in a look-around assertion"),
        ("[\\K]", "bad escape \\\\K"),
        ("(?(?=a)a|b|c)", "conditional group contains more than two branches"),
        ("(?(?=a\\K)a|b)", "\\\\K is not allowed in a look-around assertion"),
        ("(?(*atomic:a)b|c)", "conditional group is only supported with a look-around"),
        ("(?(1)a|b)", "reference to non-existent subpattern"),
        ("(?(<x>)a)", "reference to non-existent subpattern"),
        ("(a)(?(-2)a)", "reference to non-existent subpattern"),
        ("(?(0)a)", "invalid condition \\(\\?\\(0\\)"),
        ("(a)(?(+0)a)", "a relative value of zero is not allowed"),
        ("(?(R)a|b)", "conditional group is only supported with a look-around, group or VERSION"),
        ("(?>(a)|a)(?(1)b)", "conditional group is not supported of a group in an atomic group"),
        ("(?:(a)|a)++(?(1)b)", "conditional group is not supported of a group in an atomic group"),
        ("(?=(a))(?(1)b)", "conditional group is not supported of a group in an atomic group"),
        ("(?:(a)|b){65}(?(1)c)", "a repeat of a group a condition tests is too large"),
        ("(?(DEFINE)a|b)", "DEFINE subpattern contains more than one branch"),
        ("(a(?1))", "recursive subroutine call is not supported"),
        ("(?0)", "recursive subroutine call is not supported"),
        ("(?1)", "reference to non-existent subpattern"),
        ("(?&x)", "reference to non-existent subpattern"),
        ("(a)(?-2)", "reference to non-existent subpattern"),
        ("(a)(?+0)", "a relative value of zero is not allowed"),
        ("(a)\\g<1", "missing >, unterminated name"),
        ("(?n)(a)(?1)", "reference to non-existent subpattern"),
        ("(a)(?&1)", "subpattern name expected"),
        ("(a)(?P>1)", "subpattern name expected"),
        ("(?R)", "recursive subroutine call is not supported"),
        ("(?(DEFINE)(?<a>a(?&a)))(?&a)", "recursive subroutine call is not supported"),
        ("(?(VERSION>10)a|b)", "bad \\(\\?\\(VERSION...\\) condition"),
        ("(?(VERSION>=10.460)a|b)", "bad \\(\\?\\(VERSION...\\) condition"),
        ("(?(?=a)a|b", "missing \\), unterminated subpattern"),
        ("(*sr:a)", "group \\(\\*sr:...\\) is not supported"),
        ("(?i^)a", "missing :"),
        ("(?^-i)a", "bad inline flags: - after \\^"),
        ("(?aDS)a", "missing :"),
        ("(*UCP)\\b+a", "quantifier does not follow a repeatable item"),
        ("(*UCP)\\B{2}a", "quantifier does not follow a repeatable item"),
        ("(?xx)[ ]a", "unterminated character set"),
        ("[[:al pha:]]", "unknown POSIX class \\[:al pha:\\]"),
        ("[[=a=]]", "POSIX collating elements are not supported"),
        ("[:alpha:]", "POSIX named classes are supported only within a class"),
        ("[.a.]", "POSIX collating elements are not supported"),
        ("[a[:<:]]", "unknown POSIX class \\[:<:\\]"),
        ("[a-[:al pha:]]", "bad character class range"),
        ("[a-[.x.]]", "bad character class range"),
        ("(?[ a ])", "bad operand in extended class"),
        ("(?[ \\Qa\\E ])", "bad operand in extended class"),
        ("(?[ \\d\\d ])", "missing terminating \\]\\) of extended class"),
        ("(?[ [a] ]", "missing terminating \\]\\) of extended class"),
        ("(?[ (\\n ])", "missing \\) in extended class"),
    ],
)
def test_pattern_errors(pattern: str, message: str) -> None:
    with pytest.raises(PatternError, match=message):
        generate(pattern, syntax="pcre")


@pytest.mark.parametrize(
    ("pattern", "scan"),
    [("(?<=ab)c", True), ("(?=x(?<=ab))x", False), ("\\X", True), ("(?=.\\X)..", False)],
)
def test_long_lookbehind_needs_whole_match(pattern: str, scan: bool) -> None:
    with pytest.raises(ValueError, match="only supported in a whole match, outside look-aheads"):
        generate(pattern, syntax="pcre", scan=scan)


def test_extended_class_symmetric_chain(tmp_path) -> None:
    """A chain of "^" is resolved once per operand, not twice per link."""
    pattern = "(?[ " + " ^ ".join(f"[{c}]" for c in "abcdefghijklmnopqrstuvwxyzabcd") + " ])"
    exe = build_matcher(pattern, tmp_path, syntax="pcre")
    assert run_matcher(exe, "e", tmp_path)  # odd count: e appears once
    assert not run_matcher(exe, "a", tmp_path)  # even count: a appears twice


def test_keep_in_search() -> None:
    """``\\K`` would move the start that a search reports."""
    with pytest.raises(PatternError, match="\\\\K is not supported in a search"):
        generate("a\\Kb", syntax="pcre", scan=True)


@pytest.mark.parametrize("newline", ["CRLF", "ANYCRLF", "ANY"])
def test_crlf_newline_in_search(newline: str) -> None:
    """A search does not start a match between "\\r" and "\\n" with these
    conventions, unless the pattern names one of them (not modelled)."""
    with pytest.raises(PatternError, match=f"newline \\(\\*{newline}\\) is not supported"):
        generate(f"(*{newline})a", syntax="pcre", scan=True)
    generate(f"(*{newline})(*LF)a", syntax="pcre", scan=True)  # the last one wins


@pytest.mark.parametrize("option", ["NOTEMPTY", "NOTEMPTY_ATSTART"])
def test_not_empty_in_search(option: str) -> None:
    """A search with (*NOTEMPTY) skips empty matches (not modelled)."""
    with pytest.raises(PatternError, match=f"\\(\\*{option}\\) is not supported in a search"):
        generate(f"(*{option})a*", syntax="pcre", scan=True)


def test_keep_with_not_empty() -> None:
    """With (*NOTEMPTY) the part after the last ``\\K`` must not be empty."""
    with pytest.raises(PatternError, match="\\\\K is not supported with \\(\\*NOTEMPTY\\)"):
        generate("(*NOTEMPTY)a\\K", syntax="pcre")
    for pattern in ("(*NOTEMPTY)(*NOTEMPTY_ATSTART)a\\K", "(*NOTEMPTY_ATSTART)(*NOTEMPTY)a\\K"):
        with pytest.raises(PatternError, match="is not supported with"):
            generate(pattern, syntax="pcre")


def test_group_condition_after_reordered_repeat_in_search() -> None:
    """``(?:(a)|b)*`` is rewritten as ``b*(?:a(?:a|b)*)?``: the same
    language, but another leftmost-first match."""
    with pytest.raises(PatternError, match="after a repeat that may set the group or not"):
        generate("(?:(a)|b)*(?(1)x|y)", syntax="pcre", scan=True)


def test_group_conditions_expansion_limit() -> None:
    """13 groups tested independently: 2**13 sets of matched groups."""
    groups = "".join(f"({c})?" for c in "abcdefghijklm")
    tests = "".join(f"(?({n})x)" for n in range(1, 14))
    with pytest.raises(PatternError, match="expand to too many alternatives"):
        generate(groups + tests, syntax="pcre")


def test_option_errors() -> None:
    with pytest.raises(ValueError, match="syntax 'pcre' requires encoding='utf8'"):
        generate("a", syntax="pcre", encoding="bytes")


# PCRE2 compile options (generate(pcre_options=...)): PCRE2's results.
PCRE_OPTION_CASES = [
    # ALT_BSUX: "\uhhhh" / "\xhh" with exactly four / two hex digits,
    # otherwise "\u", "\U" and "\x" are the letters.
    ("alt_bsux", "\\u0041", "A", True),
    ("alt_bsux", "\\u00e9", "\u00e9", True),
    ("alt_bsux", "\\u004", "u004", True),
    ("alt_bsux", "\\u{3}", "uuu", True),
    ("alt_bsux", "\\U", "U", True),
    ("alt_bsux", "\\x41", "A", True),
    ("alt_bsux", "\\x4g", "x4g", True),
    ("alt_bsux", "\\x{2}", "xx", True),
    ("alt_bsux", "[\\u0041-\\u0043]", "B", True),
    ("alt_bsux", "[\\u0041-\\u0043]", "D", False),
    ("alt_bsux", "[\\x]", "x", True),
    ("alt_bsux", "(?i)\\u0061", "A", True),
    # ALLOW_EMPTY_CLASS: "]" right after "[" or "[^" ends the class.
    ("allow_empty_class", "a[]", "a", False),
    ("allow_empty_class", "[]a]", "]a", False),
    ("allow_empty_class", "[]|b", "b", True),
    ("allow_empty_class", "[^]", "\n", True),
    ("allow_empty_class", "[^]", "\u00e9", True),
    ("allow_empty_class", "[^]]", "]", False),
    ("allow_empty_class", "[^]]", "a]", True),
    ("allow_empty_class", "(?xx)[ ]a]", "a]", False),
    ("allow_empty_class", "(?[ []] ])", "]", True),  # not in "(?[...])"
]


@pytest.mark.parametrize("engine", ["dfa", "bitnfa"])
@pytest.mark.parametrize(("option", "pattern", "subject", "expected"), PCRE_OPTION_CASES)
def test_pcre_options(
    option: str, pattern: str, subject: str, expected: bool, engine: str, tmp_path
) -> None:
    exe = build_matcher(pattern, tmp_path, engine=engine, syntax="pcre", pcre_options=[option])
    assert run_matcher(exe, subject, tmp_path) is expected


def test_pcre_options_scan(tmp_path) -> None:
    options = ["alt_bsux", "allow_empty_class"]
    exe = _build("\\u0041[]?|[^]", tmp_path, syntax="pcre", pcre_options=options)
    assert _matches(exe, b"xA") == [(0, 1), (1, 2)]


def test_pcre_options_off(tmp_path) -> None:
    """Without the options "\\u" is an error and "[]a]" a class."""
    with pytest.raises(PatternError, match="bad escape"):
        generate("\\u0041", syntax="pcre")
    exe = build_matcher("[]a]", tmp_path, syntax="pcre")
    assert run_matcher(exe, "a", tmp_path)
    with pytest.raises(PatternError, match="bad escape"):
        generate("\\ud800", syntax="pcre", pcre_options=["alt_bsux"])


def test_pcre_options_metadata() -> None:
    code = generate("[]", syntax="pcre", pcre_options=("alt_bsux", "allow_empty_class"))
    assert re.search(r"\* pcre-options: +allow_empty_class, alt_bsux\n", code.render())
    assert "pcre-options" not in generate("a", syntax="pcre").render()


def test_pcre_options_errors() -> None:
    with pytest.raises(ValueError, match="unknown option 'ucp'"):
        generate("a", syntax="pcre", pcre_options=["ucp"])
    with pytest.raises(TypeError, match="not a str"):
        generate("a", syntax="pcre", pcre_options="alt_bsux")
    with pytest.raises(ValueError, match="unknown option 1"):
        generate("a", syntax="pcre", pcre_options=["alt_bsux", 1])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="requires syntax='pcre'"):
        generate("a", pcre_options=["alt_bsux"])


def test_unknown_pcre_special() -> None:
    with pytest.raises(ValueError, match="unknown Unicode property name"):
        resolve_property("pcre=Foo", "16.0.0")


def test_binary_properties_pcre_version_only() -> None:
    """Binary properties and Bidi_Class have tables in PCRE2's version only."""
    assert resolve_property("bin=Bidi_Control", "16.0.0")[0] == (0x61C, 0x61C)
    with pytest.raises(ValueError, match="unknown Unicode property name: bin="):
        resolve_property("bin=Bidi_Control", "15.1.0")
    with pytest.raises(ValueError, match="unknown Unicode property name: bc="):
        resolve_property("bc=AL", "15.1.0")


def test_binary_property_names_are_unique() -> None:
    """A bare binary property name is not also a category or a script name
    (pcre_property_name tries those first)."""
    general, scripts = _pcre_names()
    binary, _ = _pcre_binary_names()
    assert not set(binary) & (set(general) | set(scripts))


@pytest.mark.parametrize(
    "pattern",
    [
        "\\p{sc=Greek}", "\\p{scx=Han}", "\\p{sc=Unknown}", "\\p{Xan}", "\\p{pcre=Xan}",
        "\\p{Alpha}", "\\p{bin=Alphabetic}", "\\p{bc=AL}",
    ],
)
def test_re2_script_keys(pattern: str) -> None:
    """re2 has no "sc=" / "scx=" names, no Xan and no binary properties."""
    with pytest.raises(PatternError, match="unknown Unicode property name"):
        generate(pattern)


@pytest.mark.parametrize(
    ("pattern", "flags", "subject"), [("a{,2}", "", "a{,2}"), (" a", "x", " a")]
)
def test_re2_unchanged(pattern: str, flags: str, subject: str, tmp_path) -> None:
    """The PCRE readings do not leak into the default syntax: there
    "{,2}" is literal text and flag x is ignored."""
    exe = build_matcher(pattern, tmp_path, flags=flags)
    assert run_matcher(exe, subject, tmp_path)
    with pytest.raises(PatternError):
        generate(r"\h")
