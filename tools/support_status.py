"""Which patterns of the test corpora emx-regex-cgen supports.

Run from the repository root (needs ``gcc``)::

    python tools/support_status.py [--out DIR] [--jobs J]

Every *provider* is a corpus of patterns with subjects whose results an
oracle recorded:

* full match (``tests/suites.py``): the PCRE2 test suite filtered for re2
  (``re2_compat_results.json``), its patterns re2 cannot run (re2 rejects
  the pattern or cannot apply a modifier) with PCRE2 as the oracle
  (``pcre2_nonre2_results.json``) and the Hugging Face pre-tokenizer
  regexes (``tokenizer_compat_results.json``).  Each pattern is generated for the
  engines ``dfa`` (unit byte and codepoint) and ``bitnfa``, compiled and run
  on its subjects; the match result must equal the recorded one.
* scan (``tokenizer_scan_results.json``): the ``tokenizer.json`` regexes of
  the models in ``tests/data/parse_hf_tokenizers.py`` with the pieces
  ``tokenizers`` splits the subjects into.  The scan function (both units)
  must produce the same pieces; one unit may exceed a size limit where the
  other does not (``unit="auto"`` takes that one).

Generated code is compiled with ``gcc -Werror``.  A pattern is supported
when every check passes.  The tool writes ``support_status.md`` (the
unsupported patterns grouped by reason) and ``support_status.json`` (each
unsupported pattern on a line) into ``--out`` (default ``tests/data``).
It never fails on an unsupported pattern: the report is the result (pytest
does not test these corpora; a PR shows its effect in the report).
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from emx_regex_cgen import SizeLimitExceeded, generate  # noqa: E402
from emx_regex_cgen.compiler import PCRE_OPTIONS  # noqa: E402
from emx_regex_cgen.parser import _PCRE_START_OPTION  # noqa: E402
from tests.suites import CODEGEN_SUITES, format_exception  # noqa: E402

GCC = ["gcc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror"]
UNITS = ("byte", "codepoint")
# (label, unit, engine)
ENGINES = (
    ("dfa", "byte", "dfa"),
    ("dfa-codepoint", "codepoint", "dfa"),
    ("bitnfa", "auto", "bitnfa"),
)

# Reads records of a little-endian uint32 length and that many bytes from
# stdin and prints 1 (match) or 0 per record.
HARNESS = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

bool regex_match(const char *input, size_t len);

int main(void) {
    unsigned char hdr[4];
    while (fread(hdr, 1, 4, stdin) == 4) {
        size_t len = hdr[0] | (size_t)hdr[1] << 8 | (size_t)hdr[2] << 16 | (size_t)hdr[3] << 24;
        char *buf = malloc(len ? len : 1);
        if (buf == NULL || fread(buf, 1, len, stdin) != len)
            return 2;
        putchar(regex_match(buf, len) ? '1' : '0');
        free(buf);
    }
    return 0;
}
"""

FULLMATCH = "full match"
SCAN = "scan"
# A failure group of the report lists this many of its patterns.
GROUP_PATTERNS = 10


def _reason(exc: Exception) -> str:
    """*exc* as a status reason, stable across Unicode database versions and
    without the position (so that equal reasons group)."""
    reason = re.sub(r" at position \d+$", "", format_exception(exc))
    return re.sub(r"NFA has \d+ positions", "NFA has <N> positions", reason)


def _gcc(srcs: list[Path], exe: Path) -> str | None:
    """Compile *srcs*; the first error, or ``None``."""
    try:
        comp = subprocess.run(
            [*GCC, "-o", str(exe), *map(str, srcs)],
            capture_output=True,
            timeout=300,
            env={**os.environ, "LC_ALL": "C"},  # plain quotes in messages
        )
    except subprocess.TimeoutExpired:
        return "gcc: timeout"
    if comp.returncode:
        errors = re.findall(r"error: (.*)", comp.stderr.decode(errors="replace"))
        if not errors:
            return "gcc: failed"
        # The warning name, not its text: the text differs between gcc
        # versions (local vs. CI).
        option = re.search(r" \[-Werror=([^\]=]*)=?\]$", errors[0])
        return f"gcc: -W{option.group(1)}" if option else f"gcc: {errors[0]}"
    return None


# PCRE2 options of a case that have an inline form: (*UCP) at the start,
# the flags after the pattern's own start options.
_INLINE_FLAGS = {"xx": "xx", "ungreedy": "U", "no_auto_capture": "n"}


def _pattern(case: dict) -> str:
    """The pattern of a full-match *case* as generated: PCRE2's option
    ``ucp`` (PCRE2_UCP) is the start-of-pattern option ``(*UCP)``, and
    ``xx``, ``ungreedy`` and ``no_auto_capture`` are ``(?xx)``, ``(?U)``
    and ``(?n)``."""
    options = case.get("pcre2_options", ())
    pattern = case["pattern"]
    flags = "".join(f for o, f in _INLINE_FLAGS.items() if o in options)
    if flags:
        start = 0
        while match := _PCRE_START_OPTION.match(pattern, start):
            start = match.end()
        pattern = f"{pattern[:start]}(?{flags}){pattern[start:]}"
    if "ucp" in options:
        pattern = "(*UCP)" + pattern
    return pattern


def _options(case: dict, options: dict) -> dict:
    """The suite's *options* plus the case's PCRE2 options that
    ``generate(pcre_options=...)`` takes."""
    names = [o for o in case.get("pcre2_options", ()) if o in PCRE_OPTIONS]
    return {**options, "pcre_options": names} if names else options


def _check_engine(case: dict, options: dict, engine: str, unit: str, tmp: Path) -> str | None:
    """The problem of one engine on a full-match *case*, or ``None``."""
    flags = "".join(c for c in case.get("flags", "") if c in "imsx")
    try:
        code = generate(
            _pattern(case), flags=flags, engine=engine, unit=unit, **_options(case, options)
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a status
        if unit == "codepoint" and "well-formed UTF-8" in str(exc):
            return None  # \C: the codepoint unit does not apply
        return _reason(exc)
    gen, harness, exe = tmp / "gen.c", tmp / "harness.c", tmp / "match"
    gen.write_text(code.render(), encoding="utf-8")
    harness.write_text(HARNESS, encoding="utf-8")
    if error := _gcc([gen, harness], exe):
        return error
    data = [s["input"].encode() for s in case["subjects"]]
    stdin = b"".join(struct.pack("<I", len(d)) + d for d in data)
    try:
        out = subprocess.run(
            [str(exe)], input=stdin, capture_output=True, check=True, timeout=60
        ).stdout.decode()
    except subprocess.TimeoutExpired:
        return "timeout"
    except subprocess.CalledProcessError as exc:
        return f"crash: exit status {exc.returncode}"
    bad = sum(got != ("1" if s["match"] else "0") for got, s in zip(out, case["subjects"]))
    bad += len(data) - len(out)
    return f"mismatch: {bad} of {len(data)} subjects differ" if bad else None


# One executable for a batch of matchers (``m<k>_match``): reads records of
# a little-endian uint32 matcher index, a uint32 length and that many bytes.
BATCH_MAIN = r"""
#include <stdio.h>
#include <stdlib.h>

static bool (*const matchers[])(const char *, size_t) = {%s};

static size_t u32(const unsigned char *p) {
    return p[0] | (size_t)p[1] << 8 | (size_t)p[2] << 16 | (size_t)p[3] << 24;
}

int main(void) {
    unsigned char hdr[8];
    while (fread(hdr, 1, 8, stdin) == 8) {
        size_t len = u32(hdr + 4);
        char *buf = malloc(len ? len : 1);
        if (buf == NULL || fread(buf, 1, len, stdin) != len)
            return 2;
        putchar(matchers[u32(hdr)](buf, len) ? '1' : '0');
        free(buf);
    }
    return 0;
}
"""


def _summary(problems: dict[str, str]) -> str:
    if not problems:
        return "ok"
    if len(problems) == len(ENGINES) and len(set(problems.values())) == 1:
        return next(iter(problems.values()))
    return "; ".join(f"{label}: {problems[label]}" for label, _, _ in ENGINES if label in problems)


def check_fullmatch(job: tuple[list[dict], dict]) -> list[str]:
    """``ok`` or the problems (per engine) of each full-match case of a batch.

    All matchers of the batch go into one C file and one gcc run (gcc
    start-up dominates otherwise).  A matcher that the batch cannot judge
    alone (its gcc error, a crash or a timeout of the batch) is checked on
    its own with :func:`_check_engine`, so every status equals that of a
    check per matcher: the batch run gets the time limit of one matcher.
    The matchers share one translation unit, which needs every file-scope
    name of the generated code to carry the prefix."""
    cases, options = job
    problems: list[dict[str, str]] = [{} for _ in cases]
    entries: list[tuple[int, str, str, str, str]] = []  # case, label, unit, engine, C
    for i, case in enumerate(cases):
        flags = "".join(c for c in case.get("flags", "") if c in "imsx")
        for label, unit, engine in ENGINES:
            try:
                code = generate(
                    _pattern(case), flags=flags, engine=engine, unit=unit,
                    prefix=f"m{len(entries)}", **_options(case, options),
                )
            except Exception as exc:  # noqa: BLE001 - every failure is a status
                if not (unit == "codepoint" and "well-formed UTF-8" in str(exc)):
                    problems[i][label] = _reason(exc)
                continue
            entries.append((i, label, unit, engine, code.render()))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def alone(k: int) -> None:
            i, label, unit, engine, _ = entries[k]
            if problem := _check_engine(cases[i], options, engine, unit, tmp):
                problems[i][label] = problem

        batch = list(range(len(entries)))
        src, exe = tmp / "batch.c", tmp / "batch"
        while batch:
            parts, first_line, line = [], [], 1
            for k in batch:
                first_line.append(line)
                parts.append(entries[k][4])
                line += entries[k][4].count("\n") + 1
            names = ", ".join(f"m{k}_match" for k in batch)
            src.write_text("\n".join(parts) + BATCH_MAIN % names, encoding="utf-8")
            try:
                comp = subprocess.run(
                    [*GCC, "-o", str(exe), str(src)],
                    capture_output=True,
                    timeout=300,
                    env={**os.environ, "LC_ALL": "C"},
                )
            except subprocess.TimeoutExpired:
                for k in batch:
                    alone(k)
                batch = []
                break
            if comp.returncode == 0:
                break
            lines = {int(n) for n in re.findall(
                r"batch\.c:(\d+):\d+: error:", comp.stderr.decode(errors="replace"))}
            bad = {batch[bisect.bisect_right(first_line, n) - 1] for n in lines}
            for k in bad or batch:
                alone(k)
            batch = [k for k in batch if k not in bad] if bad else []
        if batch:
            stdin = b"".join(
                struct.pack("<II", j, len(d)) + d
                for j, k in enumerate(batch)
                for d in (s["input"].encode() for s in cases[entries[k][0]]["subjects"])
            )
            try:
                out = subprocess.run(
                    [str(exe)], input=stdin, capture_output=True, check=True, timeout=60
                ).stdout.decode()
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                out = ""
                for k in batch:
                    alone(k)
                batch = []
            pos = 0
            for k in batch:
                i, label = entries[k][0], entries[k][1]
                subjects = cases[i]["subjects"]
                got = out[pos:pos + len(subjects)]
                pos += len(subjects)
                bad_n = sum(g != ("1" if s["match"] else "0") for g, s in zip(got, subjects))
                bad_n += len(subjects) - len(got)
                if bad_n:
                    problems[i][label] = f"mismatch: {bad_n} of {len(subjects)} subjects differ"
    return [_summary(p) for p in problems]


def _pieces(matches: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    out, prev = [], 0
    for start, end in matches:
        out += [(prev, start), (start, end)]
        prev = end
    out.append((prev, length))
    return [p for p in out if p[0] != p[1]]


def check_scan(case: dict) -> str:
    """``ok`` or the first problem of a scan *case*."""
    pattern = case["pattern"]
    try:
        generate(pattern, syntax=case["syntax"])
    except Exception as exc:  # noqa: BLE001 - every failure is a status
        return _reason(exc)
    limits: list[Exception] = []
    with tempfile.TemporaryDirectory() as tmp:
        for unit in UNITS:
            try:
                code = generate(
                    pattern, scan=True, emit_main=True, syntax=case["syntax"], unit=unit
                )
            except SizeLimitExceeded as exc:
                # The other unit may fit (unit="auto" then takes it).
                limits.append(exc)
                continue
            except Exception as exc:  # noqa: BLE001
                return _reason(exc)
            src, exe = Path(tmp) / f"{unit}.c", Path(tmp) / unit
            src.write_text(code.render(), encoding="utf-8")
            if error := _gcc([src], exe):
                return error
            bad = 0
            subjects = [s for s in case["subjects"] if "\0" not in s["input"]]
            for subject in subjects:
                data = subject["input"].encode()
                try:
                    out = subprocess.run(
                        [str(exe), data], capture_output=True, check=True, timeout=60
                    ).stdout
                except subprocess.TimeoutExpired:
                    return f"timeout (unit {unit})"
                except subprocess.CalledProcessError as exc:
                    return f"crash: exit status {exc.returncode} (unit {unit})"
                pairs = (line.split() for line in out.decode().splitlines())
                matches = [(int(start), int(end)) for start, end in pairs]
                if _pieces(matches, len(data)) != [tuple(p) for p in subject["pieces"]]:
                    bad += 1
            if bad:
                return f"mismatch: {bad} of {len(subjects)} subjects differ (unit {unit})"
    if len(limits) == len(UNITS):
        return _reason(limits[0])
    return "ok"


def _code(text: str, limit: int = 90) -> str:
    """*text* as inline code in a table cell: invisible characters as
    ``<U+XXXX>`` (distinct from a regex escape such as ``\\x1b``), ``|``
    escaped, cut at *limit* characters."""
    out = []
    for ch in text[:limit]:
        if unicodedata.category(ch)[0] in "CZ" and ch != " ":
            out.append(f"<U+{ord(ch):04X}>")
        else:
            out.append(ch)
    body = "".join(out).replace("|", "\\|") + ("…" if len(text) > limit else "")
    fence = "``" if "`" in body else "`"
    pad = " " if body.startswith("`") or body.endswith("`") else ""
    return f"{fence}{pad}{body}{pad}{fence}"


def _percent(n: int, total: int) -> str:
    """*n* of *total* in percent, one decimal; never rounded up to 100."""
    if not total:
        return "–"
    tenths = n * 1000 // total
    return f"{tenths // 10}.{tenths % 10} %"


def _models(entries: list[str]) -> list[str]:
    return list(dict.fromkeys(e.split(" ")[0] for e in entries))


class Provider:
    """A corpus and the status of each of its cases."""

    def __init__(
        self, name: str, kind: str, source: Path, oracle: str, cases: list[dict],
        options: dict | None = None,
    ):
        self.name, self.kind, self.source, self.oracle = name, kind, source, oracle
        self.cases, self.options = cases, options or {}
        self.status: list[str] = []

    @property
    def n_ok(self) -> int:
        return sum(s == "ok" for s in self.status)

    def failures(self) -> list[tuple[int, dict, str]]:
        return [(i, c, s) for i, (c, s) in enumerate(zip(self.cases, self.status)) if s != "ok"]


def _providers() -> list[Provider]:
    out = []
    for name, suite in CODEGEN_SUITES.items():
        data = json.loads(suite.cases.read_text(encoding="utf-8"))
        oracle = suite.oracle or data["summary"]["oracle"]
        out.append(
            Provider(name, FULLMATCH, suite.cases, oracle, data["test_cases"], suite.options)
        )
    path = DATA / "tokenizer_scan_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    oracle = "`" + data["summary"]["oracle"].split(" Split")[0] + "`"
    out.append(Provider("HF scan", SCAN, path, oracle, data["test_cases"]))
    return out


def _model_overview(p: Provider) -> list[str]:
    models: dict[str, list[int]] = {}
    for case, s in zip(p.cases, p.status):
        for model in _models(case["models"]):
            models.setdefault(model, [0, 0])
            models[model][0] += s == "ok"
            models[model][1] += 1
    n_ok = sum(ok == n for ok, n in models.values())
    lines = [
        f"Models with all their regexes supported: **{n_ok} of {len(models)}**.",
        "",
        "| Model | Supported regexes | |",
        "|---|---:|---|",
    ]
    for model, (ok, n) in models.items():
        lines.append(f"| {model} | {ok} of {n} | {'✅' if ok == n else '❌'} |")
    return lines + [""]


def report(providers: list[Provider]) -> str:
    lines = [
        "# Pattern support status",
        "",
        "<!-- Generated by tools/support_status.py - do not edit. -->",
        "",
        "Each provider is a corpus of patterns with subjects whose results an oracle",
        "recorded.  *Full match*: the pattern is generated for the engines `dfa`",
        "(unit byte and codepoint) and `bitnfa`; every match result must equal the",
        "oracle's.  *Scan*: the scan function (unit byte and codepoint) must split",
        "every subject into the oracle's pieces; one unit may exceed a size limit",
        "where the other does not (`unit=\"auto\"` takes that one).  Generated code",
        "is compiled with `gcc -Werror`.  A pattern is supported when every check",
        "passes.  The tables group the unsupported patterns by reason: *Count*",
        "counts cases (a pattern can be more than one case), *Patterns* lists",
        "the first distinct ones; [`support_status.json`](support_status.json)",
        "lists each one.",
        "",
        "| Provider | Patterns | Oracle | Check | Supported | Total | % |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for p in providers:
        lines.append(
            f"| {p.name} | [`{p.source.name}`]({p.source.relative_to(DATA).as_posix()}) "
            f"| {p.oracle} | {p.kind} | {p.n_ok} | {len(p.status)} "
            f"| {_percent(p.n_ok, len(p.status))} |"
        )
    lines.append("")
    for p in providers:
        lines += [f"## {p.name}", ""]
        if p.kind == SCAN:
            lines += _model_overview(p)
        fails = p.failures()
        lines += [f"### Not supported ({len(fails)})", ""]
        if not fails:
            lines += ["None.", ""]
            continue
        groups: dict[str, list[dict]] = {}
        for _, case, reason in sorted(fails, key=lambda f: f[0]):
            groups.setdefault(reason, []).append(case)
        models = " Models |" if p.kind == SCAN else ""
        sep = "|---|---:|" + ("---|" if models else "") + "---|"
        lines += [f"| Reason | Count |{models} Patterns |", sep]
        for reason, cases in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
            row = f"| {_code(reason, 120)} | {len(cases)} |"
            if p.kind == SCAN:
                ms = _models([m for c in cases for m in c["models"]])
                row += " " + ", ".join(ms[:3]) + (f" +{len(ms) - 3}" if len(ms) > 3 else "") + " |"
            pats = list(dict.fromkeys(c["pattern"] for c in cases))
            cell = ", ".join(_code(pat, 60) for pat in pats[:GROUP_PATTERNS])
            lines.append(f"{row} {cell}{', …' if len(pats) > GROUP_PATTERNS else ''} |")
        lines.append("")
    return "\n".join(lines)


def status_json(providers: list[Provider]) -> str:
    """Every unsupported pattern, one line each (``[pattern, reason]``, in
    corpus order), per provider: the report groups them, the diff of this
    file names each one that changes (no case index: one case more or less
    would change every line after it)."""
    lines = ["{"]
    for n, p in enumerate(providers):
        rows = [json.dumps([c["pattern"], s], ensure_ascii=False) for _, c, s in p.failures()]
        lines.append(f"  {json.dumps(p.name)}: [")
        lines += [f"    {r}," for r in rows[:-1]] + [f"    {r}" for r in rows[-1:]]
        lines.append("  ]" + ("," if n < len(providers) - 1 else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    providers = _providers()
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {}
        # The slow (Unicode-heavy) providers first, so that no long job
        # starts last.
        for p in sorted(providers, key=lambda p: len(p.cases)):
            if p.kind == SCAN:
                futures[p.name] = pool.map(check_scan, p.cases)
            else:
                # Batches small enough to keep every worker busy.
                n = max(1, min(32, len(p.cases) // (4 * args.jobs)))
                batches = [(p.cases[i:i + n], p.options) for i in range(0, len(p.cases), n)]
                futures[p.name] = (s for b in pool.map(check_fullmatch, batches) for s in b)
        for p in providers:
            p.status = list(futures[p.name])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "support_status.md").write_text(report(providers), encoding="utf-8")
    (args.out / "support_status.json").write_text(status_json(providers), encoding="utf-8")
    for p in providers:
        print(f"{p.name}: {p.n_ok} of {len(p.status)} patterns supported")


if __name__ == "__main__":
    main()
