"""Registry of the fullmatch test suites.

Shared by ``tests/conftest.py`` and ``tests/update_codegen_errors.py``;
kept free of package imports so the updater can load it before ``src``
is on the path.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parent / "data"


class Suite(NamedTuple):
    """One fullmatch suite.

    Both JSON files share the layout of ``re2_compat_results.json`` /
    ``re2_compat_errors.json``; regenerate the error files with
    ``python tests/update_codegen_errors.py``.
    """

    cases: Path
    errors: Path
    prefix: str  # test-id prefix
    options: dict  # extra generate() keyword arguments


CODEGEN_SUITES: dict[str, Suite] = {
    "re2": Suite(
        DATA / "re2_compat_results.json", DATA / "re2_compat_errors.json", "tc", {}
    ),
    # HF tokenizers (Oniguruma) use Unicode \s, like the ``regex`` oracle.
    "tokenizer": Suite(
        DATA / "tokenizer_compat_results.json",
        DATA / "tokenizer_compat_errors.json",
        "tok",
        {"unicode_classes": True},
    ),
}


def format_exception(exc: Exception) -> str:
    """Render a compile error the way the expected-error files store it."""
    # Use "error" for re.error regardless of Python version (3.13 renamed it
    # to re.PatternError, which changes type(exc).__name__).
    if isinstance(exc, re.error):
        return f"error: {exc}"
    return f"{type(exc).__name__}: {exc}"
