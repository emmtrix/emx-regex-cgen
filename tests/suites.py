"""Registry of the fullmatch test suites.

Shared by ``tests/conftest.py`` and ``tests/update_codegen_errors.py``;
kept free of package imports so the updater can load it before ``src``
is on the path.
"""

from __future__ import annotations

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
