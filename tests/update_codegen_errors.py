#!/usr/bin/env python3
"""Regenerate expected compile-time errors for the fullmatch test suites."""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "tests" / "data"
# (cases JSON, expected-errors JSON) per suite; keep in sync with tests/conftest.py.
SUITES = [
    (DATA / "re2_compat_results.json", DATA / "re2_compat_errors.json"),
    (DATA / "tokenizer_compat_results.json", DATA / "tokenizer_compat_errors.json"),
]

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from emx_regex_cgen import generate  # noqa: E402


def _format_exception(exc: Exception) -> str:
    # Use "error" for re.error regardless of Python version (3.13 renamed it
    # to re.PatternError, which changes type(exc).__name__).
    if isinstance(exc, re.error):
        return f"error: {exc}"
    return f"{type(exc).__name__}: {exc}"


def update_suite(results_json: Path, errors_json: Path) -> None:
    with open(results_json, encoding="utf-8") as fh:
        cases = json.load(fh)["test_cases"]

    warnings.simplefilter("ignore", FutureWarning)

    errors: list[dict[str, object]] = []
    total_expected_errors = 0
    for case_idx, case in enumerate(cases):
        if not case.get("subjects"):
            continue
        pattern = case["pattern"]
        flags = "".join(ch for ch in case.get("flags", "") if ch in "imsx")
        entry: dict[str, object] = {
            "case_idx": case_idx,
            "pattern": pattern,
            "flags": flags,
        }

        for engine in ("dfa", "bitnfa"):
            try:
                generate(pattern, flags=flags, engine=engine)
            except Exception as exc:
                entry[f"{engine}_error"] = _format_exception(exc)
                total_expected_errors += 1

        if "dfa_error" in entry or "bitnfa_error" in entry:
            errors.append(entry)

    payload = {
        "generated_from": results_json.relative_to(ROOT).as_posix(),
        "total_expected_errors": total_expected_errors,
        "total_patterns_with_errors": len(errors),
        "errors": errors,
    }
    with open(errors_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def main() -> None:
    for results_json, errors_json in SUITES:
        update_suite(results_json, errors_json)


if __name__ == "__main__":
    main()
