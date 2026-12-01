"""Registry of the fullmatch test suites.

Shared by ``tests/conftest.py`` and ``tests/update_codegen_errors.py``;
kept free of package imports so the updater can load it before ``src``
is on the path.
"""

from __future__ import annotations

import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

# name -> (cases JSON, expected-errors JSON, test-id prefix).  Both JSON files
# share the layout of ``re2_compat_results.json`` / ``re2_compat_errors.json``;
# regenerate the error files with ``python tests/update_codegen_errors.py``.
CODEGEN_SUITES: dict[str, tuple[Path, Path, str]] = {
    "re2": (DATA / "re2_compat_results.json", DATA / "re2_compat_errors.json", "tc"),
    "tokenizer": (
        DATA / "tokenizer_compat_results.json",
        DATA / "tokenizer_compat_errors.json",
        "tok",
    ),
}


def format_exception(exc: Exception) -> str:
    """Render a compile error the way the expected-error files store it."""
    # Use "error" for re.error regardless of Python version (3.13 renamed it
    # to re.PatternError, which changes type(exc).__name__).
    if isinstance(exc, re.error):
        return f"error: {exc}"
    return f"{type(exc).__name__}: {exc}"
