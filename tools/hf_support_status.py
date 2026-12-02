"""Which Hugging Face tokenizer regexes emx-regex-cgen supports.

Run from the repository root (needs ``gcc``)::

    python tools/hf_support_status.py [--out DIR] [--jobs J]

For every pattern of ``tests/data/tokenizer_scan_results.json`` (the regexes
of the models in ``MODELS`` and ``SUPPORT_MODELS`` of
``tests/data/parse_hf_tokenizers.py``, with the pieces ``tokenizers``
splits the subjects into) it generates the full-match function and the scan
function for both units, compiles the scan function with ``gcc -Werror`` and
compares its pieces with the recorded ones.  A pattern is ``ok`` when all of
this works.

It writes ``hf_support_status.md`` (the report) and ``hf_support_status.json``
(pattern -> status; ``tests/test_scan.py`` expects the patterns that are not
``ok`` to fail) into ``--out`` (default ``tests/data``).  It never fails on
an unsupported pattern: the report is the result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"
sys.path.insert(0, str(ROOT / "src"))

from emx_regex_cgen import generate  # noqa: E402

UNITS = ("byte", "codepoint")


def _pieces(matches: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    out, prev = [], 0
    for start, end in matches:
        out += [(prev, start), (start, end)]
        prev = end
    out.append((prev, length))
    return [p for p in out if p[0] != p[1]]


def _error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def check(case: dict) -> str:
    """``ok`` or the first problem of *case*."""
    pattern = case["pattern"]
    try:
        generate(pattern, syntax=case["syntax"])
    except Exception as exc:  # noqa: BLE001 - every failure is a status
        return _error(exc)
    with tempfile.TemporaryDirectory() as tmp:
        for unit in UNITS:
            try:
                code = generate(
                    pattern, scan=True, emit_main=True, syntax=case["syntax"], unit=unit
                )
            except Exception as exc:  # noqa: BLE001
                return _error(exc)
            src, exe = Path(tmp) / f"{unit}.c", Path(tmp) / unit
            src.write_text(code.render(), encoding="utf-8")
            try:
                comp = subprocess.run(
                    ["gcc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror", "-o", str(exe),
                     str(src)],
                    capture_output=True,
                    timeout=300,
                )
            except subprocess.TimeoutExpired:
                return "gcc: timeout"
            if comp.returncode:
                errors = re.findall(r"error: (.*)", comp.stderr.decode(errors="replace"))
                return f"gcc: {errors[0] if errors else 'failed'}"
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


def report(cases: list[dict], status: dict[str, str], oracle: str) -> str:
    models: dict[str, bool] = {}
    for case in cases:
        for model in _models(case["models"]):
            models[model] = models.get(model, True) and status[case["pattern"]] == "ok"
    n_ok = sum(s == "ok" for s in status.values())
    reasons: dict[str, list[dict]] = {}
    for case in cases:
        s = status[case["pattern"]]
        if s != "ok":
            reason = re.sub(r" at position \d+$", "", s)
            reason = re.sub(r"^(gcc: .*?) \[.*$", r"\1", reason)
            reasons.setdefault(reason, []).append(case)
    lines = [
        "# Hugging Face tokenizer regex support",
        "",
        "<!-- Generated by tools/hf_support_status.py - do not edit. -->",
        "",
        "The regexes of the `MODELS` and `SUPPORT_MODELS` of",
        "`tests/data/parse_hf_tokenizers.py`, checked against the pieces "
        f"{oracle} splits",
        "the subjects of `tests/data/tokenizer_scan_results.json` into "
        "(`syntax=\"oniguruma\"`,",
        "scan function for both units, compiled with `gcc -Werror`).",
        "",
        "| | Supported | Total |",
        "|---|---:|---:|",
        f"| Patterns | {n_ok} | {len(status)} |",
        f"| Models (all their regexes) | {sum(models.values())} | {len(models)} |",
        "",
        "## Not supported",
        "",
    ]
    if not reasons:
        lines += ["None.", ""]
    else:
        lines += ["| Reason | Patterns | Models |", "|---|---:|---|"]
        for reason, rcases in sorted(reasons.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            ms = list(dict.fromkeys(m for c in rcases for m in _models(c["models"])))
            lines.append(f"| {_code(reason, 120)} | {len(rcases)} | {', '.join(ms)} |")
        lines.append("")
    lines += ["## Patterns", "", "| # | Status | Models | Pattern |", "|---:|---|---|---|"]
    for i, case in enumerate(cases):
        s = status[case["pattern"]]
        ms = _models(case["models"])
        shown = ", ".join(ms[:3]) + (f" +{len(ms) - 3}" if len(ms) > 3 else "")
        mark = "✅" if s == "ok" else "❌"
        lines.append(f"| {i} | {mark} | {shown} | {_code(case['pattern'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    with open(DATA / "tokenizer_scan_results.json", encoding="utf-8") as fh:
        data = json.load(fh)
    cases = data["test_cases"]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check, cases))
    status = {case["pattern"]: s for case, s in zip(cases, results)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hf_support_status.json").write_text(
        json.dumps(status, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "hf_support_status.md").write_text(
        report(cases, status, data["summary"]["oracle"].split(" Split")[0]), encoding="utf-8"
    )
    n_ok = sum(s == "ok" for s in status.values())
    print(f"{n_ok} of {len(status)} patterns supported")


if __name__ == "__main__":
    main()
