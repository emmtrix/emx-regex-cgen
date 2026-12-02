#!/usr/bin/env python
"""Regenerate all golden C reference files in tests/golden/.

Run this script whenever the code generator output intentionally changes::

    python tests/update_golden.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from emx_regex_cgen import generate  # noqa: E402
from tests.test_golden import CASES  # noqa: E402  (one list for the test and this script)

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_DIR.mkdir(exist_ok=True)

for filename, pattern, kwargs in CASES:
    content = generate(pattern, **kwargs).render()
    path = GOLDEN_DIR / filename
    path.write_text(content, encoding="utf-8")
    print(f"  wrote {path}")

print(f"\nUpdated {len(CASES)} golden files.")
