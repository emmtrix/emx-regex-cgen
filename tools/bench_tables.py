"""Size and speed of the DFA transition tables over the test suites.

Run from the repository root::

    python tools/bench_tables.py [--speed N] [--jobs J]

*Size*: for every DFA pattern of the fullmatch suites (``tests/suites.py``)
and the scan DFA of every pattern in ``tokenizer_scan_results.json``, the
bytes of the tables (alphabet map, transitions, row map) for each setting
of ``alphabet_compression`` / ``row_dedup`` / ``comb_compression``, and with ``unit="codepoint"``
(``cp``: class map, transitions or comb, row map; DFAs that admit it, the
others count with their ``auto`` size).

*Speed* (``--speed N``, needs ``gcc``): ns per input byte of
``regex_match`` for N patterns spread over the suites, each run on its
suite subjects in a loop.  The patterns are timed one after the other.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from emx_regex_cgen import DFAStateLimitExceeded, PatternError, generate  # noqa: E402
from emx_regex_cgen.codegen import _transition_tables  # noqa: E402
from emx_regex_cgen.codegen_codepoint import codepoint_tables  # noqa: E402
from emx_regex_cgen.codepoint import (  # noqa: E402
    class_map,
    codepoint_dfa,
    codepoint_scan_dfa,
)
from emx_regex_cgen.compiler import compile_regex  # noqa: E402
from emx_regex_cgen.scan import compile_scan  # noqa: E402
from tests.suites import CODEGEN_SUITES, DATA  # noqa: E402

# (label, alphabet_compression, row_dedup, comb_compression, unit)
MODES = [
    ("auto", "auto", "auto", "auto", "byte"),
    ("none", "no", "no", "no", "byte"),
    ("alpha", "yes", "no", "no", "byte"),
    ("dedup", "no", "yes", "no", "byte"),
    ("both", "yes", "yes", "no", "byte"),
    ("comb", "no", "no", "yes", "byte"),
    ("a+comb", "yes", "no", "yes", "byte"),
    ("cp", "no", "auto", "auto", "codepoint"),
]


def cases() -> list[tuple[str, str, str, dict, list[str]]]:
    """(kind, pattern, flags, options, subjects) of every distinct case."""
    out, seen = [], set()
    for suite in CODEGEN_SUITES.values():
        for case in json.loads(suite.cases.read_text(encoding="utf-8"))["test_cases"]:
            key = ("match", case["pattern"], case.get("flags", ""), str(suite.options))
            if key not in seen:
                seen.add(key)
                subjects = [s["input"] for s in case.get("subjects", [])]
                out.append(("match", case["pattern"], key[2], suite.options, subjects))
    scan = json.loads((DATA / "tokenizer_scan_results.json").read_text(encoding="utf-8"))
    for case in scan["test_cases"]:
        subjects = [s["input"] for s in case["subjects"]]
        out.append(("scan", case["pattern"], "", {"syntax": case["syntax"]}, subjects))
    return out


def sizes(case) -> dict[str, int] | None:
    kind, pattern, flags, options, _ = case
    try:
        if kind == "scan":
            dfa = compile_scan(pattern, flags, **options)
        else:
            dfa = compile_regex(pattern, flags, **options)
    except (PatternError, DFAStateLimitExceeded, ValueError, NotImplementedError):
        return None
    out = {"states": dfa["num_states"]}
    for label, alpha, dedup, comb, unit in MODES:
        if unit == "byte":
            out[label] = _transition_tables(
                dfa["num_states"],
                dfa["transitions"],
                prefix="regex",
                row_dedup=dedup,
                comb_compression=comb,
                alphabet_compression=alpha,
                size_threshold=8192,
            ).nbytes
    # The code-point unit (where the pattern admits it; else the byte
    # unit's auto size).
    cdfa = None
    if options.get("encoding") != "bytes":
        cdfa = codepoint_scan_dfa(dfa) if kind == "scan" else codepoint_dfa(dfa)
    if cdfa is None:
        out["cp"] = out["auto"]
    else:
        out["cp"] = codepoint_tables(
            cdfa,
            class_map(cdfa),
            prefix="regex",
            row_dedup="auto",
            comb_compression="auto",
            size_threshold=8192,
        ).nbytes
    return out


HARNESS = r"""
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
bool regex_match(const char *input, size_t len);  /* own translation unit */
static const char *subjects[] = { %s };
int main(void) {
    /* One long input (the subjects over and over): the table lookups form
       one dependent chain, as when a long text is scanned. */
    enum { LEN = 1 << 16 };
    char *buf = malloc(LEN);
    size_t n = sizeof subjects / sizeof *subjects, pos = 0;
    for (size_t i = 0; pos < LEN; i = (i + 1) %% n)
        for (const char *p = subjects[i]; *p && pos < LEN; p++) buf[pos++] = *p;
    long reps = 2000;
    volatile int sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (long r = 0; r < reps; r++) sink += regex_match(buf, LEN);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
    printf("%%.4f\n", ns / ((double)reps * LEN));
    return 0;
}
"""


def c_string(s: str) -> str:
    return '"' + "".join(f"\\x{b:02x}" for b in s.encode()) + '"'


def speed(case, tmp: Path) -> dict[str, float] | None:
    _, pattern, flags, options, subjects = case
    subjects = [s for s in subjects if s and "\0" not in s]
    if not subjects:
        return None
    harness = HARNESS % ", ".join(c_string(s) for s in subjects)
    out = {}
    for label, alpha, dedup, comb, unit in MODES:
        try:
            code = generate(
                pattern, flags, engine="dfa", alphabet_compression=alpha, row_dedup=dedup,
                comb_compression=comb, unit=unit, **options
            ).render()
        except ValueError:  # no code-point unit for this pattern
            return None
        src, main, exe = tmp / "regex.c", tmp / "main.c", tmp / "bench"
        src.write_text(code, encoding="utf-8")
        main.write_text(harness, encoding="utf-8")
        subprocess.run(["gcc", "-O2", "-o", str(exe), str(src), str(main)], check=True)
        runs = [float(subprocess.run([str(exe)], capture_output=True, check=True).stdout)
                for _ in range(3)]
        out[label] = min(runs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--speed", type=int, default=0, help="number of patterns to time")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()

    all_cases = cases()
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(sizes, all_cases, chunksize=8))
    done = [(c, r) for c, r in zip(all_cases, results) if r is not None]
    print(f"{len(done)} DFAs ({len(all_cases) - len(done)} cases without one)\n")
    print(f"{'setting':8} {'total':>11} {'median':>8} {'p90':>8} {'max':>9} {'smallest':>9}")
    for label, *_ in MODES:
        vals = [r[label] for _, r in done]
        best = sum(r[label] == min(r[m] for m, *_ in MODES) for _, r in done)
        q = statistics.quantiles(vals, n=10)
        print(f"{label:8} {sum(vals):11,} {statistics.median(vals):8,.0f} {q[-1]:8,.0f} "
              f"{max(vals):9,} {best:9}")

    if args.speed:
        match = [(c, r) for c, r in done if c[0] == "match"]
        step = max(1, len(match) // args.speed)
        picked = [c for c, _ in match[::step][: args.speed]]
        timings = []
        with tempfile.TemporaryDirectory() as tmp:
            for case in picked:
                t = speed(case, Path(tmp))
                if t is not None:
                    timings.append(t)
        print(f"\nns per byte over {len(timings)} patterns (relative to 'none'):")
        for label, *_ in MODES:
            rel = [t[label] / t["none"] for t in timings]
            print(f"{label:8} median {statistics.median([t[label] for t in timings]):.3f} ns  "
                  f"ratio median {statistics.median(rel):.3f}  max {max(rel):.3f}")


if __name__ == "__main__":
    main()
