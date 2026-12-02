"""Golden tests: verify that generate() output matches the committed C reference files.

Each golden file in tests/golden/ captures the exact C output for a specific
regex feature or CLI option.  If the generated output ever changes, update the
golden files by running::

    python tests/update_golden.py
"""

from pathlib import Path

import pytest

from emx_regex_cgen import generate
from tests.golden_cases import CASES

GOLDEN_DIR = Path(__file__).parent / "golden"


@pytest.mark.parametrize("filename,pattern,kwargs", CASES, ids=[c[0] for c in CASES])
def test_golden(filename: str, pattern: str, kwargs: dict) -> None:
    """Generated output must match the committed golden file."""
    golden_path = GOLDEN_DIR / filename
    actual = generate(pattern, **kwargs).render()
    expected = golden_path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"Golden file '{filename}' does not match the current output of generate().\n"
        "If the change is intentional, regenerate golden files with:\n"
        "    python tests/update_golden.py"
    )
