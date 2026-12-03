"""Registry of the full-match pattern corpora.

Used by ``tools/support_status.py`` (which reports what the generator
supports) and ``tools/bench_tables.py``; kept free of package imports.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parent / "data"


class Suite(NamedTuple):
    """One full-match corpus (layout of ``re2_compat_results.json``)."""

    cases: Path
    oracle: str  # what recorded the expected results ("": the corpus summary's)
    options: dict  # extra generate() keyword arguments


CODEGEN_SUITES: dict[str, Suite] = {
    "re2/PCRE2": Suite(DATA / "re2_compat_results.json", "re2", {}),
    # The PCRE2 tests re2 cannot run, in PCRE2 syntax; PCRE2 records the
    # results (the summary names its version).
    "PCRE2 (non-re2)": Suite(
        DATA / "pcre2_nonre2_results.json", "", {"syntax": "pcre"}
    ),
    # HF tokenizers (Oniguruma) use Unicode \s, like the ``regex`` oracle.
    "HF full match": Suite(
        DATA / "tokenizer_compat_results.json",
        "`regex` module",
        {"unicode_classes": True},
    ),
}


def format_exception(exc: Exception) -> str:
    """Render a generator error as a status reason."""
    # Use "error" for re.error regardless of Python version (3.13 renamed it
    # to re.PatternError, which changes type(exc).__name__).
    if isinstance(exc, re.error):
        return f"error: {exc}"
    return f"{type(exc).__name__}: {exc}"
