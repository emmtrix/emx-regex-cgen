#!/usr/bin/env python3
"""
Parse PCRE2 test cases from pcre2-org/testdata and check compatibility
with Python's re2 (google-re2) library.

Usage:
    python tests/data/parse_pcre2_tests.py > tests/data/re2_compat_results.json

The script will automatically clone the PCRE2 repository into
``tests/data/pcre2/`` if it does not already exist; ``pcre2_commit`` in the
summary records the checkout.  Regenerate ``pcre2_nonre2_results.json``
(``parse_pcre2_nonre2_tests.py``) from the same checkout: the two corpora
split PCRE2's patterns.

A pattern is in this corpus when re2 can apply all its modifiers (``i``,
``m``, ``s``, options that do not change what matches and output-only
modifiers; also those a ``#pattern`` line sets) and compiles it.  The others
are counted as ``re2_modifier_not_applied`` (``x``, ``ucp``, ``posix``,
``newline=...``, ...) or ``re2_unsupported``.  ``flags`` of a case holds the
``generate(flags=...)`` letters of its modifiers.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import re2

_PCRE2_REPO = "https://github.com/PCRE2Project/pcre2"
_PCRE2_DIR = Path(__file__).parent / "pcre2"
TESTDATA_DIR = _PCRE2_DIR / "testdata"


def _ensure_pcre2_cloned() -> None:
    """Clone the PCRE2 repository if it is not already present."""
    if _PCRE2_DIR.exists():
        return
    print(f"Cloning {_PCRE2_REPO} into {_PCRE2_DIR} ...", file=sys.stderr)
    subprocess.run(
        ["git", "clone", "--depth=1", _PCRE2_REPO, str(_PCRE2_DIR)],
        check=True,
    )


def find_closing_delimiter(content, start):
    """Find the closing '/' delimiter of a PCRE2 pattern.

    Scans from 'start' (position right after the opening '/') as pcre2test
    does: the pattern ends at the first '/' not preceded by a backslash,
    inside a character class too (the test files write ``[\\/]``; an
    unterminated class ``/[abcd/`` is one of PCRE2's error tests).
    Multi-line patterns are supported – the scan continues across newlines.

    Returns ``(pattern_text, flags_str, end_pos)`` where *end_pos* points
    to the character immediately after the flags, or ``None`` when no
    closing delimiter is found.
    """
    i = start
    while i < len(content):
        c = content[i]
        if c == "\\" and i + 1 < len(content):
            i += 2
            continue
        if c == "/":
            pattern = content[start:i]
            flags_start = i + 1
            flags_end = flags_start
            # Collect the first modifier (e.g. 'imsx' or 'aftertext'); the
            # caller adds the rest of the line (',utf,...') as flags_raw.
            while flags_end < len(content) and (
                content[flags_end].isalpha() or content[flags_end] == "_"
            ):
                flags_end += 1
            flags = content[flags_start:flags_end]
            return (pattern, flags, flags_end)
        i += 1

    return None


def decode_pcre2_subject(subject):
    """Decode PCRE2 test-subject escape sequences to a Python string.

    Handles ``\\n``, ``\\r``, ``\\t``, ``\\f``, ``\\a``, ``\\e``, hex
    escapes ``\\xNN`` / ``\\x{NNNN}``, and octal escapes ``\\NNN``.
    """
    result = []
    i = 0
    while i < len(subject):
        if subject[i] == "\\" and i + 1 == len(subject):
            # pcre2test ignores a backslash that ends the line ("\\" alone
            # is the empty subject).
            break
        if subject[i] != "\\":
            result.append(subject[i])
            i += 1
            continue
        esc = subject[i + 1]
        if esc == "n":
            result.append("\n")
            i += 2
        elif esc == "r":
            result.append("\r")
            i += 2
        elif esc == "t":
            result.append("\t")
            i += 2
        elif esc == "f":
            result.append("\f")
            i += 2
        elif esc == "a":
            result.append("\a")
            i += 2
        elif esc == "e":
            result.append("\x1b")
            i += 2
        elif esc == "b":
            result.append("\b")
            i += 2
        elif esc == "v":
            result.append("\v")
            i += 2
        elif esc == "\\":
            result.append("\\")
            i += 2
        elif esc == '"':
            result.append('"')
            i += 2
        elif esc == "'":
            result.append("'")
            i += 2
        elif esc == "x":
            # \x{NNNN} or \xNN
            if i + 2 < len(subject) and subject[i + 2] == "{":
                end = subject.find("}", i + 3)
                if end != -1:
                    hex_str = subject[i + 3 : end]
                    try:
                        result.append(chr(int(hex_str, 16)))
                    except (ValueError, OverflowError):
                        result.append(subject[i])
                        i += 1
                        continue
                    i = end + 1
                else:
                    result.append(subject[i])
                    i += 1
            elif i + 3 < len(subject) and all(
                c in "0123456789abcdefABCDEF" for c in subject[i + 2 : i + 4]
            ):
                try:
                    result.append(chr(int(subject[i + 2 : i + 4], 16)))
                except (ValueError, OverflowError):
                    result.append(subject[i])
                    i += 1
                    continue
                i += 4
            else:
                result.append(subject[i])
                i += 1
        elif esc in "01234567":
            # Octal: up to 3 digits
            j = i + 1
            while j < min(i + 4, len(subject)) and subject[j] in "01234567":
                j += 1
            try:
                result.append(chr(int(subject[i + 1 : j], 8)))
            except (ValueError, OverflowError):
                result.append(subject[i])
                i += 1
                continue
            i = j
        elif not (esc.isascii() and esc.isalnum()):
            # pcre2test: a backslash before a non-alphanumeric character
            # stands for that character.
            result.append(esc)
            i += 2
        else:
            # Unknown escape – keep both characters
            result.append(subject[i])
            result.append(subject[i + 1])
            i += 2
    return "".join(result)


def strip_subject_modifiers(subject):
    r"""Strip pcre2test subject modifiers (``\=keyword``) from *subject*."""
    idx = subject.find("\\=")
    if idx != -1:
        return subject[:idx]
    return subject


# Compile options of the pcre2test pattern modifiers PCRE2 can apply
# (pcre2.h; letter modifiers as pcre2test spells them).
PCRE2_OPTIONS = {
    "i": 0x00000008, "caseless": 0x00000008,
    "m": 0x00000400, "multiline": 0x00000400,
    "s": 0x00000020, "dotall": 0x00000020,
    "x": 0x00000080, "extended": 0x00000080,
    "xx": 0x01000000, "extended_more": 0x01000000,
    "n": 0x00002000, "no_auto_capture": 0x00002000,
    "allow_empty_class": 0x00000001,
    "alt_bsux": 0x00000002,
    "dollar_endonly": 0x00000010,
    "dupnames": 0x00000040,
    "firstline": 0x00000100,
    "match_unset_backref": 0x00000200,
    "never_ucp": 0x00000800,
    "no_auto_possess": 0x00004000,
    "no_start_optimize": 0x00010000,
    "ucp": 0x00020000,
    "ungreedy": 0x00040000,
    "utf": 0x00080000,
    "alt_circumflex": 0x00200000,
    "alt_verbnames": 0x00400000,
    "match_invalid_utf": 0x04000000,
}
# Modifiers that only change what pcre2test prints (or how often it
# matches), not whether a subject matches.
INFO_MODIFIERS = {
    "g", "global", "altglobal", "B", "bincode", "fullbincode", "I", "info",
    "aftertext", "allaftertext", "allusedtext", "mark", "startchar",
    "jit", "jitverify", "memory", "framesize", "debug", "tables",
    "replace", "substitute_extended", "substitute_overflow_length",
    "substitute_unknown_unset", "substitute_unset_empty", "substitute_literal",
    "substitute_matched", "substitute_replacement_only", "expand", "pushcopy",
    "push", "pushtablescopy", "use_length", "copy", "get", "getall",
}
# Options that do not change whether a subject matches.
NEUTRAL_OPTIONS = {"utf", "dupnames", "no_auto_possess", "no_start_optimize"}
# The generator's flags (generate(flags=...)) and their pcre2test names.
FLAG_LETTERS = {"i": "caseless", "m": "multiline", "s": "dotall", "x": "extended"}
# What the re2 oracle can apply: i, m and s (re2 has no free-spacing x).
RE2_MODIFIERS = {
    "i", "m", "s", "caseless", "multiline", "dotall", *NEUTRAL_OPTIONS, *INFO_MODIFIERS,
}


def parse_modifiers(flags_raw):
    """The pattern modifiers of *flags_raw* (``ix``, ``utf,aftertext``,
    ``newline=crlf``): single letters split, long names whole; ``None``
    when one is not understood (``posix``, ``newline=...``, ...)."""
    out = []
    items = filter(None, (s.strip() for s in flags_raw.split(",")))
    for n, item in enumerate(items):
        name = item.split("=", 1)[0]
        if "=" in item and name not in INFO_MODIFIERS:
            return None  # newline=..., bsr=..., convert=glob, locale=...
        if name in PCRE2_OPTIONS or name in INFO_MODIFIERS:
            out.append(name)
        elif n == 0 and re.fullmatch(r"[imnsxBgI]+", name):
            # pcre2test takes letter abbreviations in the first item only.
            out += re.findall(r"xx|.", name)
        else:
            return None
    return out


def pattern_defaults(path):
    """``(line, modifiers)`` of the ``#pattern`` lines of *path*: the
    default modifiers of the patterns after it (``-name`` drops one)."""
    lines = path.read_bytes().decode("latin-1").split("\n")  # as parse_test_file
    out, active = [], []
    for n, line in enumerate(lines):
        if line.startswith("#pattern"):
            for item in filter(None, (s.strip() for s in line[8:].split(","))):
                if item.startswith("-"):
                    active = [a for a in active if a.split("=", 1)[0] != item[1:]]
                else:
                    active.append(item)
            out.append((n, ",".join(active)))
    return out


def case_modifiers(defaults, test_case):
    """The modifiers of *test_case* (its file's ``#pattern`` defaults
    first), or ``None`` (see :func:`parse_modifiers`)."""
    current = ""
    for n, mods in defaults:
        if n > test_case["line"]:
            break
        current = mods
    defaults = parse_modifiers(current)
    own = parse_modifiers(test_case["flags_raw"])
    return None if defaults is None or own is None else defaults + own


def generator_flags(mods):
    """The ``generate(flags=...)`` letters of the modifiers *mods*."""
    return "".join(c for c, name in FLAG_LETTERS.items() if c in mods or name in mods)


def subject_texts(test_case):
    """``(texts, left_out)``: the decoded subjects of *test_case*, subject
    modifiers (``\\=notbol``, ...) stripped (the oracle matches the subject
    as recorded, so the modifier does not change the expected result),
    without those that do not decode or are no valid UTF-8."""
    texts, left_out = [], 0
    for subj in test_case["subjects"]:
        try:
            text = decode_pcre2_subject(strip_subject_modifiers(subj["subject_raw"]))
            text.encode("utf-8")
        except Exception:  # noqa: BLE001 - an escape it cannot decode, or no UTF-8
            left_out += 1
            continue
        texts.append(text)
    return texts, left_out


def pcre2_commit():
    """The commit of the PCRE2 checkout the corpora come from."""
    return subprocess.run(
        ["git", "-C", str(_PCRE2_DIR), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def re2_compile(pattern, mods):
    """*pattern* compiled by re2 with the modifiers *mods*, or ``None``
    when re2 cannot apply one of them or rejects the pattern."""
    if mods is None or not set(mods) <= RE2_MODIFIERS:
        return None
    try:
        return re2.compile(pattern, build_re2_options(generator_flags(mods)))
    except Exception:  # noqa: BLE001 - every re2 error leaves it to PCRE2
        return None


def build_re2_options(flags):
    """Build an re2.Options instance from PCRE2 flag characters."""
    opts = re2.Options()
    opts.log_errors = False
    for ch in flags:
        if ch == "i":
            opts.case_sensitive = False
        elif ch == "m":
            opts.one_line = False
        elif ch == "s":
            opts.dot_nl = True
        # 'x', 'u', and others have no direct re2.Options equivalent
    return opts


def parse_test_file(filepath):
    """Parse a PCRE2 test file and return a list of test-case dicts.

    Each dict has keys ``pattern``, ``flags``, ``flags_raw``, and
    ``subjects`` (list of ``{subject_raw, expect_match}`` dicts).
    """
    try:
        content = filepath.read_bytes().decode("latin-1")
    except Exception:
        return []

    test_cases = []
    # Lines end at "\n" only: str.splitlines() also splits at "\x0c", "\x85"
    # and other characters the test files hold inside patterns and subjects,
    # and line_idx is resynchronised from the "\n" count below.
    lines = content.split("\n")
    lines = [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])

    # Rebuild content as a single string for positional scanning
    # We also keep a line-offset map for human-readable error messages
    flat = content

    pos = 0  # current position in flat
    line_idx = 0

    while line_idx < len(lines):
        line = lines[line_idx]

        # Skip blank lines and comment/directive lines
        stripped = line.rstrip("\r\n")
        if not stripped or stripped.startswith("#"):
            line_idx += 1
            pos += len(line)
            continue

        # Pattern line starts with '/'
        if stripped.startswith("/"):
            start_line = line_idx
            pat_start = pos + 1  # skip the opening '/'
            result = find_closing_delimiter(flat, pat_start)
            if result is None:
                line_idx += 1
                pos += len(line)
                continue

            pattern, flags, end_pos = result

            # Collect any extra options that come after the letter flags
            # (e.g. ',hex', ',B') up to end of line
            extra_start = end_pos
            while extra_start < len(flat) and flat[extra_start] not in ("\r", "\n"):
                extra_start += 1
            flags_raw = flags + flat[end_pos:extra_start].strip()

            # Skip binary/hex patterns – they are not regular patterns
            if "hex" in flags_raw or ",B" in flags_raw:
                pos = extra_start
                while pos < len(flat) and flat[pos] not in ("\r", "\n"):
                    pos += 1
                if pos < len(flat):
                    pos += 1  # skip the newline
                line_idx = flat[:pos].count("\n")
                continue

            # Advance past the closing delimiter line
            pos = extra_start
            while pos < len(flat) and flat[pos] not in ("\r", "\n"):
                pos += 1
            if pos < len(flat):
                if flat[pos] == "\r" and pos + 1 < len(flat) and flat[pos + 1] == "\n":
                    pos += 2
                else:
                    pos += 1
            line_idx = flat[:pos].count("\n")

            # Now read subject lines
            subjects = []
            expect_match = True

            while line_idx < len(lines):
                sline = lines[line_idx]
                sstripped = sline.rstrip("\r\n")

                # Next pattern or directive starts a new block
                if sstripped.startswith("/") or sstripped.startswith("#"):
                    break

                # "Expect no match" marker
                if sstripped.startswith("\\= Expect no match"):
                    expect_match = False
                    line_idx += 1
                    pos += len(sline)
                    continue

                # Other \= markers (reset, anchored, etc.) – skip
                if sstripped.startswith("\\="):
                    line_idx += 1
                    pos += len(sline)
                    continue

                # pcre2test: a blank line ends the subjects (the next
                # pattern may use another delimiter than '/', e.g. '"',
                # which this parser skips).
                if not sstripped:
                    break

                # Subject lines are indented (start with whitespace) or
                # sometimes not indented in older test files
                if sstripped:
                    subjects.append(
                        {
                            "subject_raw": sstripped.lstrip(),
                            "expect_match": expect_match,
                        }
                    )

                line_idx += 1
                pos += len(sline)

            test_cases.append(
                {
                    "pattern": pattern,
                    "flags": flags,
                    "flags_raw": flags_raw,
                    "line": start_line,
                    "subjects": subjects,
                }
            )
            continue

        line_idx += 1
        pos += len(line)

    return test_cases


def check_re2_support(compiled, texts):
    """Run the subjects *texts* against the re2 pattern *compiled*.

    Uses ``fullmatch`` – the primary operation expected by a regex-to-C-code
    generator, which checks whether the *entire* input string is matched by
    the pattern (equivalent to anchoring the pattern with ``^`` and ``$``).

    Returns a list of per-subject result dicts, each containing:

    - ``input``         decoded subject string ready for C-level testing
    - ``match``         whether re2 fullmatch succeeded (bool)
    - ``span``          [start, end] of the full match, or null
    - ``match_string``  the matched substring (= input on fullmatch), or null
    - ``groups``        list of per-group dicts, or null when no match:
                        each entry has ``index`` (1-based), ``value``
                        (string or null if group did not participate), and
                        ``span`` ([start, end] or null)
    """
    num_groups = compiled.groups
    subject_results = []
    for text in texts:
        try:
            m = compiled.fullmatch(text)
        except Exception:
            # Subject caused a runtime error – skip
            continue

        if m is not None:
            span = list(m.span(0))
            match_string = m.group(0)

            groups = []
            for idx in range(1, num_groups + 1):
                value = m.group(idx)
                try:
                    grp_span = list(m.span(idx))
                    # span (-1, -1) means the group did not participate
                    if grp_span[0] == -1:
                        grp_span = None
                except Exception:
                    grp_span = None
                groups.append(
                    {
                        "index": idx,
                        "value": value,
                        "span": grp_span,
                    }
                )
        else:
            span = None
            match_string = None
            groups = None

        subject_results.append(
            {
                "input": text,
                "match": m is not None,
                "span": span,
                "match_string": match_string,
                "groups": groups,
            }
        )
    return subject_results


def main():
    _ensure_pcre2_cloned()
    testdata_dir = TESTDATA_DIR
    if not testdata_dir.exists():
        print(
            f"Error: testdata directory not found at {testdata_dir}", file=sys.stderr
        )
        sys.exit(1)

    test_files = sorted(
        f for f in testdata_dir.iterdir()
        if f.name.startswith("testinput") and f.suffix not in (".bz2", ".gz")
    )

    test_cases_out = []
    counts = dict.fromkeys(
        ("total_patterns", "re2_supported", "re2_unsupported", "re2_modifier_not_applied",
         "subjects_left_out"), 0,
    )

    for test_file in test_files:
        defaults = pattern_defaults(test_file)
        for tc in parse_test_file(test_file):
            counts["total_patterns"] += 1
            mods = case_modifiers(defaults, tc)
            if mods is None or not set(mods) <= RE2_MODIFIERS:
                counts["re2_modifier_not_applied"] += 1
                continue
            compiled = re2_compile(tc["pattern"], mods)
            if compiled is None:
                counts["re2_unsupported"] += 1
                continue
            counts["re2_supported"] += 1

            texts, left_out = subject_texts(tc)
            counts["subjects_left_out"] += left_out
            subjects = check_re2_support(compiled, texts)
            # Only emit test cases that have at least one usable subject
            if not subjects:
                continue

            test_cases_out.append(
                {
                    "pattern": tc["pattern"],
                    "flags": generator_flags(mods),
                    "num_groups": compiled.groups,
                    "named_groups": dict(compiled.groupindex),
                    "source_file": test_file.name,
                    "subjects": subjects,
                }
            )

    output = {
        "summary": {
            "pcre2_commit": pcre2_commit(),
            **counts,
            "test_cases_with_subjects": len(test_cases_out),
        },
        "test_cases": test_cases_out,
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
