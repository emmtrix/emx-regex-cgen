"""Which patterns of the test corpora emx-regex-cgen supports.

Run from the repository root (needs ``gcc``)::

    python tools/support_status.py [--out DIR] [--jobs J]

Every *provider* is a corpus of patterns with subjects whose results an
oracle recorded:

* full match (``tests/suites.py``): the PCRE2 test suite filtered for re2
  (``re2_compat_results.json``) and the Hugging Face pre-tokenizer regexes
  (``tokenizer_compat_results.json``).  Each pattern is generated for the
  engines ``dfa`` (unit byte and codepoint) and ``bitnfa``, compiled and run
  on its subjects; the match result must equal the recorded one.
* scan (``tokenizer_scan_results.json``): the ``tokenizer.json`` regexes of
  the models in ``tests/data/parse_hf_tokenizers.py`` with the pieces
  ``tokenizers`` splits the subjects into.  The scan function (both units)
  must produce the same pieces.

Generated code is compiled with ``gcc -Werror``.  A pattern is supported
when every check passes.  The tool writes ``support_status.md`` into
``--out`` (default ``tests/data``).  It never fails on an unsupported
pattern: the report is the result (pytest does not test these corpora; a
PR shows its effect in the report).
"""

from __future__ import annotations

import argparse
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

from emx_regex_cgen import generate  # noqa: E402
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
        return "gcc: " + re.sub(r" \[-W.*\]$", "", errors[0] if errors else "failed")
    return None


def _check_engine(case: dict, options: dict, engine: str, unit: str, tmp: Path) -> str | None:
    """The problem of one engine on a full-match *case*, or ``None``."""
    flags = "".join(c for c in case.get("flags", "") if c in "imsx")
    try:
        code = generate(case["pattern"], flags=flags, engine=engine, unit=unit, **options)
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


def check_fullmatch(job: tuple[dict, dict]) -> str:
    """``ok`` or the problems of a full-match case, per engine."""
    case, options = job
    problems: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, unit, engine in ENGINES:
            if problem := _check_engine(case, options, engine, unit, Path(tmp)):
                problems[label] = problem
    if not problems:
        return "ok"
    if len(problems) == len(ENGINES) and len(set(problems.values())) == 1:
        return next(iter(problems.values()))
    return "; ".join(f"{label}: {p}" for label, p in problems.items())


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
    with tempfile.TemporaryDirectory() as tmp:
        for unit in UNITS:
            try:
                code = generate(
                    pattern, scan=True, emit_main=True, syntax=case["syntax"], unit=unit
                )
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
                matches = [tuple(map(int, line.split())) for line in out.decode().splitlines()]
                if _pieces(matches, len(data)) != [tuple(p) for p in subject["pieces"]]:
                    bad += 1
            if bad:
                return f"mismatch: {bad} of {len(subjects)} subjects differ (unit {unit})"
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
        cases = json.loads(suite.cases.read_text(encoding="utf-8"))["test_cases"]
        out.append(Provider(name, FULLMATCH, suite.cases, suite.oracle, cases, suite.options))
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
        "every subject into the oracle's pieces.  Generated code is compiled with",
        "`gcc -Werror`.  A pattern is supported when every check passes.",
        "",
        "| Provider | Patterns | Oracle | Check | Supported | Total |",
        "|---|---|---|---|---:|---:|",
    ]
    for p in providers:
        lines.append(
            f"| {p.name} | [`{p.source.name}`]({p.source.relative_to(DATA).as_posix()}) "
            f"| {p.oracle} | {p.kind} | {p.n_ok} | {len(p.status)} |"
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
        cols = "| # | Reason | Models | Pattern |" if p.kind == SCAN else "| # | Reason | Pattern |"
        lines += [cols, "|---:|---|" + ("---|" if p.kind == SCAN else "") + "---|"]
        for i, case, s in sorted(fails, key=lambda f: (f[2], f[0])):
            row = f"| {i} | {_code(s, 120)} |"
            if p.kind == SCAN:
                ms = _models(case["models"])
                row += " " + ", ".join(ms[:3]) + (f" +{len(ms) - 3}" if len(ms) > 3 else "") + " |"
            lines.append(f"{row} {_code(case['pattern'])} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    providers = _providers()
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = []
        for p in providers:
            if p.kind == SCAN:
                futures.append(pool.map(check_scan, p.cases))
            else:
                futures.append(pool.map(check_fullmatch, [(c, p.options) for c in p.cases]))
        for p, results in zip(providers, futures):
            p.status = list(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "support_status.md").write_text(report(providers), encoding="utf-8")
    for p in providers:
        print(f"{p.name}: {p.n_ok} of {len(p.status)} patterns supported")


if __name__ == "__main__":
    main()
