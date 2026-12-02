#!/usr/bin/env python3
"""
The PCRE2 test patterns that re2 rejects, with PCRE2 itself as the oracle.

Usage (needs ``google-re2`` and the PCRE2 library ``libpcre2-8``)::

    python tests/data/parse_pcre2_nonre2_tests.py > tests/data/pcre2_nonre2_results.json

The companion of ``parse_pcre2_tests.py`` (the patterns re2 accepts, re2 as
the oracle; it clones PCRE2 into ``tests/data/pcre2/``): every pattern of
PCRE2's ``testinput*`` files that ``re2`` does not compile is matched by
``libpcre2-8`` (through ``ctypes``) against its subjects as a full match
(``PCRE2_ANCHORED | PCRE2_ENDANCHORED``) in UTF mode, the input encoding of
the generated code.

Left out, and counted in the summary:

* patterns PCRE2 rejects too (its error tests), in UTF mode; those it
  accepts only without UTF are counted apart (``needs_non_utf``);
* patterns with a modifier the oracle does not apply (see ``_OPTIONS``,
  ``_INFO``), also one a ``#pattern`` line of the file sets for the
  patterns after it: ``posix``, ``convert=glob`` (a glob, no regex),
  ``locale=...``, ``newline=...``, callouts, ...;
* subjects with a subject modifier (``\\=notbol``, ``\\=offset=...``, ...),
  subjects that are no valid UTF-8 and subjects on which PCRE2 fails with
  an error (match limit, ...); a pattern left without subjects.

``flags`` of a case holds the modifiers ``i``, ``m``, ``s`` and ``x`` that
``generate(flags=...)`` takes; ``pcre2_options`` the further PCRE2 options
the oracle applied that change what matches (``ucp``, ``alt_bsux``, ...;
the generator has no equivalent).
"""

import ctypes
import json
import re
import sys
from pathlib import Path

import re2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_pcre2_tests as base  # noqa: E402

# Compile options of the pcre2test modifiers the oracle applies
# (pcre2.h; letter modifiers as pcre2test spells them).
_OPTIONS = {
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
_INFO = {
    "g", "global", "altglobal", "B", "bincode", "fullbincode", "I", "info",
    "aftertext", "allaftertext", "allusedtext", "mark", "startchar",
    "jit", "jitverify", "memory", "framesize", "debug", "tables",
    "replace", "substitute_extended", "substitute_overflow_length",
    "substitute_unknown_unset", "substitute_unset_empty", "substitute_literal",
    "substitute_matched", "substitute_replacement_only", "expand", "pushcopy",
    "push", "pushtablescopy", "use_length", "copy", "get", "getall",
}
_UTF = 0x00080000
_ANCHORED = 0x80000000
_ENDANCHORED = 0x20000000
_NOMATCH = -1
# The generator's flags and what they are in PCRE2.
_FLAG_LETTERS = {"i": "caseless", "m": "multiline", "s": "dotall", "x": "extended"}
# Not listed in a case's pcre2_options: the generator's flags, and options
# that do not change whether a subject matches.
_NOT_LISTED = {
    *_FLAG_LETTERS, *_FLAG_LETTERS.values(), "utf",
    "dupnames", "no_auto_possess", "no_start_optimize",
}


class _PCRE2:
    """The few ``libpcre2-8`` calls the oracle needs."""

    def __init__(self) -> None:
        lib = ctypes.CDLL("libpcre2-8.so.0")
        lib.pcre2_compile_8.restype = ctypes.c_void_p
        lib.pcre2_compile_8.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
        ]
        lib.pcre2_match_data_create_from_pattern_8.restype = ctypes.c_void_p
        lib.pcre2_match_data_create_from_pattern_8.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pcre2_match_8.restype = ctypes.c_int
        lib.pcre2_match_8.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.pcre2_code_free_8.argtypes = [ctypes.c_void_p]
        lib.pcre2_match_data_free_8.argtypes = [ctypes.c_void_p]
        self.lib = lib
        buf = ctypes.create_string_buffer(64)
        lib.pcre2_config_8(11, buf)  # PCRE2_CONFIG_VERSION
        self.version = buf.value.decode().split()[0]

    def compile(self, pattern: str, options: int):
        err, off = ctypes.c_int(), ctypes.c_size_t()
        data = pattern.encode("utf-8", "surrogatepass")
        code = self.lib.pcre2_compile_8(data, len(data), options, err, off, None)
        return code or None

    def fullmatch(self, code, subject: bytes) -> int:
        """1 (match), 0 (no match) or a negative PCRE2 error code."""
        md = self.lib.pcre2_match_data_create_from_pattern_8(code, None)
        try:
            rc = self.lib.pcre2_match_8(
                code, subject, len(subject), 0, _ANCHORED | _ENDANCHORED, md, None
            )
        finally:
            self.lib.pcre2_match_data_free_8(md)
        if rc == _NOMATCH:
            return 0
        return 1 if rc >= 0 else rc

    def free(self, code) -> None:
        self.lib.pcre2_code_free_8(code)


def _modifiers(flags_raw: str) -> list[str] | None:
    """The pattern modifiers of *flags_raw* (``ix``, ``utf,aftertext``,
    ``newline=crlf``): single letters split, long names whole; ``None``
    when one is not understood."""
    out = []
    for item in filter(None, (s.strip() for s in flags_raw.split(","))):
        name = item.split("=", 1)[0]
        if "=" in item and name not in _INFO:
            return None  # newline=..., bsr=..., ...
        if name in _OPTIONS or name in _INFO:
            out.append(name)
        elif re.fullmatch(r"[imnsxBgI]+", name):
            out += re.findall(r"xx|.", name)
        else:
            return None
    return out


def _pattern_defaults(path: Path) -> list[tuple[int, str]]:
    """``(line, modifiers)`` of the ``#pattern`` lines of *path*: the
    default modifiers of the patterns after it (``-name`` drops one)."""
    lines = path.read_bytes().decode("latin-1").splitlines()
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


def _defaults_at(defaults: list[tuple[int, str]], line: int) -> str:
    """The default modifiers of a pattern that starts at *line*."""
    current = ""
    for n, mods in defaults:
        if n > line:
            break
        current = mods
    return current


def main() -> None:
    base._ensure_pcre2_cloned()
    pcre = _PCRE2()
    files = sorted(
        f for f in base.TESTDATA_DIR.iterdir()
        if f.name.startswith("testinput") and f.suffix not in (".bz2", ".gz")
    )
    counts = dict.fromkeys(
        ("total_patterns", "re2_supported", "pcre2_rejected", "modifier_not_applied",
         "needs_non_utf", "no_subjects", "subjects_left_out"), 0,
    )
    cases = []
    for path in files:
        defaults = _pattern_defaults(path)
        for tc in base.parse_test_file(path):
            counts["total_patterns"] += 1
            try:
                re2.compile(tc["pattern"], base.build_re2_options(tc["flags"]))
                counts["re2_supported"] += 1
                continue
            except Exception:  # noqa: BLE001 - every re2 error leaves it to PCRE2
                pass
            mods = _modifiers(_defaults_at(defaults, tc["line"]) + "," + tc["flags_raw"])
            if mods is None:
                counts["modifier_not_applied"] += 1
                continue
            options = _UTF
            for m in mods:
                options |= _OPTIONS.get(m, 0)
            code = pcre.compile(tc["pattern"], options)
            if code is None:
                other = pcre.compile(tc["pattern"], options & ~_UTF)
                if other is None:
                    counts["pcre2_rejected"] += 1
                else:
                    pcre.free(other)
                    counts["needs_non_utf"] += 1
                continue
            subjects = []
            for subj in tc["subjects"]:
                raw = subj["subject_raw"]
                if "\\=" in raw:
                    counts["subjects_left_out"] += 1
                    continue
                text = base.decode_pcre2_subject(raw)
                try:
                    data = text.encode("utf-8")
                except UnicodeEncodeError:
                    counts["subjects_left_out"] += 1
                    continue
                rc = pcre.fullmatch(code, data)
                if rc < 0:
                    counts["subjects_left_out"] += 1
                    continue
                subjects.append({"input": text, "match": bool(rc)})
            pcre.free(code)
            if not subjects:
                counts["no_subjects"] += 1
                continue
            flags = "".join(c for c, name in _FLAG_LETTERS.items() if c in mods or name in mods)
            extra = sorted({m for m in mods if m in _OPTIONS} - _NOT_LISTED)
            cases.append({
                "pattern": tc["pattern"],
                "flags": flags,
                "pcre2_options": extra,
                "source_file": path.name,
                "subjects": subjects,
            })
    counts["test_cases_with_subjects"] = len(cases)
    out = {"summary": {"oracle": f"PCRE2 {pcre.version}", **counts}, "test_cases": cases}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
