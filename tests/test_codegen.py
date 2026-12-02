"""Parameterised tests for emx-regex-cgen.

Test strategy:
1. Generate C code from a regex pattern.
2. Compile the generated C code with ``gcc``.
3. Execute the compiled binary with each test subject.
4. Compare the exit code (0 = match, 1 = no match) against the expected result.

Test cases are loaded from the suites listed in ``tests/conftest.py``:

* ``tests/data/re2_compat_results.json`` - produced by
  ``tests/data/parse_pcre2_tests.py`` from the PCRE2 test suite, filtered for
  re2 compatibility.
* ``tests/data/tokenizer_compat_results.json`` - produced by
  ``tests/data/parse_hf_tokenizers.py`` from the pre-tokenizer regexes of
  popular Hugging Face ``tokenizer.json`` files.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tests._support import build_matcher, run_matcher
from tests.suites import CODEGEN_SUITES, format_exception

_RE_NFA_POS = re.compile(r"NFA has \d+ positions")


def _normalize_error(msg: str) -> str:
    """Normalize position counts so that different Unicode DB versions
    (e.g. Python 3.12 vs 3.13) don't cause spurious mismatches."""
    return _RE_NFA_POS.sub("NFA has <N> positions", msg)


@pytest.mark.parametrize(
    ("engine", "unit"),
    [("dfa", "byte"), ("dfa", "codepoint"), ("bitnfa", "auto")],
    ids=["dfa", "dfa-codepoint", "bitnfa"],
)
def test_fullmatch(
    case_key: tuple[str, int],
    codegen_cases: dict[str, list[dict]],
    codegen_errors: dict[tuple[str, str, int], str],
    engine: str,
    unit: str,
    tmp_path: Path,
) -> None:
    """Generate -> compile -> execute for every subject of *pattern*."""
    suite, case_idx = case_key
    case = codegen_cases[suite][case_idx]
    pattern: str = case["pattern"]
    flags = "".join(c for c in case.get("flags", "") if c in "imsx")
    subjects: list[dict] = case["subjects"]
    expected_error = codegen_errors.get((suite, engine, case_idx))

    try:
        exe = build_matcher(
            pattern,
            tmp_path,
            flags=flags,
            engine=engine,
            unit=unit,
            **CODEGEN_SUITES[suite].options,
        )
    except Exception as exc:
        if unit == "codepoint" and "well-formed UTF-8" in str(exc):
            pytest.skip("the pattern matches ill-formed UTF-8 (\\C)")
        actual_error = format_exception(exc)
        if expected_error is None:
            # Tolerate NFA/DFA limit failures that differ across Python
            # versions due to unicode database changes.
            if "positions (limit:" in actual_error or "state limit exceeded" in actual_error:
                pytest.skip(
                    f"Compile failure due to unicode DB difference: {actual_error}"
                )
            pytest.fail(
                f"Unexpected compile failure for pattern {pattern!r} "
                f"(flags={flags!r}, engine={engine}): {actual_error}"
            )
        assert _normalize_error(actual_error) == _normalize_error(expected_error), (
            f"Compile failure mismatch for pattern {pattern!r} "
            f"(flags={flags!r}, engine={engine}): expected {expected_error!r}, "
            f"got {actual_error!r}"
        )
        return

    if expected_error is not None:
        # Tolerate patterns that fail on one Python version but succeed on
        # another due to unicode database differences in NFA/DFA sizing.
        if "positions (limit:" in expected_error or "state limit exceeded" in expected_error:
            pytest.skip(
                "Pattern now succeeds due to unicode DB difference"
            )
        pytest.fail(
            f"Expected compile failure for pattern {pattern!r} "
            f"(flags={flags!r}, engine={engine}), but build succeeded: {expected_error}"
        )

    for subj in subjects:
        inp: str = subj["input"]
        expected: bool = subj["match"]

        try:
            actual = run_matcher(exe, inp, tmp_path)
        except subprocess.TimeoutExpired:
            pytest.fail(f"Execution failed for input {inp!r}")
        assert actual == expected, (
            f"Pattern {pattern!r} (flags={flags!r}, engine={engine}) with input {inp!r}: "
            f"expected {'match' if expected else 'no match'}, "
            f"got {'match' if actual else 'no match'}"
        )
