#!/usr/bin/env python3
"""
The PCRE2 test patterns re2 cannot run, with PCRE2 itself as the oracle.

Usage (needs ``google-re2`` and the PCRE2 library ``libpcre2-8``)::

    python tests/data/parse_pcre2_nonre2_tests.py > tests/data/pcre2_nonre2_results.json

The companion of ``parse_pcre2_tests.py`` (the patterns re2 runs, re2 as
the oracle; it clones PCRE2 into ``tests/data/pcre2/``; regenerate both from
the same checkout, ``pcre2_commit`` in the summary): every pattern of
PCRE2's ``testinput*`` files that ``re2`` does not compile, or with a
modifier re2 cannot apply (``x``, ``xx``, ``n``, ``ucp``, ...), is matched
by ``libpcre2-8`` (through ``ctypes``) against its subjects as a full match
(``PCRE2_ANCHORED | PCRE2_ENDANCHORED``) in UTF mode, the input encoding of
the generated code.

Left out, and counted in the summary:

* patterns PCRE2 rejects too (its error tests), in UTF mode; those it
  accepts only without UTF are counted apart (``needs_non_utf``);
* patterns with a modifier neither oracle applies (see
  ``base.PCRE2_OPTIONS``, ``base.INFO_MODIFIERS``), also one a ``#pattern``
  line of the file sets for the patterns after it: ``posix``,
  ``convert=glob`` (a glob, no regex), ``locale=...``, ``newline=...``,
  callouts, ...;
* subjects that are no valid UTF-8 and subjects on which PCRE2 fails with
  an error (match limit, ...); a pattern left without subjects.  Subject
  modifiers (``\\=notbol``, ...) are stripped, as in the re2 corpus.

``flags`` of a case holds the modifiers ``i``, ``m``, ``s`` and ``x`` that
``generate(flags=...)`` takes; ``pcre2_options`` the further PCRE2 options
the oracle applied that change what matches (``ucp``, ``alt_bsux``, ...;
the generator has no equivalent).
"""

import ctypes
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_pcre2_tests as base  # noqa: E402

_UTF = 0x00080000
_ANCHORED = 0x80000000
_ENDANCHORED = 0x20000000
_NOMATCH = -1
# Not listed in a case's pcre2_options: the generator's flags, and options
# that do not change whether a subject matches.
_NOT_LISTED = {*base.FLAG_LETTERS, *base.FLAG_LETTERS.values(), *base.NEUTRAL_OPTIONS}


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
        defaults = base.pattern_defaults(path)
        for tc in base.parse_test_file(path):
            counts["total_patterns"] += 1
            mods = base.case_modifiers(defaults, tc)
            if mods is None:
                counts["modifier_not_applied"] += 1
                continue
            if base.re2_compile(tc["pattern"], mods) is not None:
                counts["re2_supported"] += 1  # in re2_compat_results.json
                continue
            options = _UTF
            for m in mods:
                options |= base.PCRE2_OPTIONS.get(m, 0)
            code = pcre.compile(tc["pattern"], options)
            if code is None:
                other = pcre.compile(tc["pattern"], options & ~_UTF)
                if other is None:
                    counts["pcre2_rejected"] += 1
                else:
                    pcre.free(other)
                    counts["needs_non_utf"] += 1
                continue
            texts, left_out = base.subject_texts(tc)
            counts["subjects_left_out"] += left_out
            subjects = []
            for text in texts:
                rc = pcre.fullmatch(code, text.encode("utf-8"))
                if rc < 0:
                    counts["subjects_left_out"] += 1
                    continue
                subjects.append({"input": text, "match": bool(rc)})
            pcre.free(code)
            if not subjects:
                counts["no_subjects"] += 1
                continue
            extra = sorted({m for m in mods if m in base.PCRE2_OPTIONS} - _NOT_LISTED)
            cases.append({
                "pattern": tc["pattern"],
                "flags": base.generator_flags(mods),
                "pcre2_options": extra,
                "source_file": path.name,
                "subjects": subjects,
            })
    counts["test_cases_with_subjects"] = len(cases)
    out = {
        "summary": {
            "oracle": f"PCRE2 {pcre.version}",
            "pcre2_commit": base.pcre2_commit(),
            **counts,
        },
        "test_cases": cases,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
