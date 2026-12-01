#!/usr/bin/env python3
"""
Record how Hugging Face ``tokenizers`` splits text with every whole
pre-tokenizer regex of ``tokenizer_compat_results.json``.

Usage:
    python tests/data/hf_scan_cases.py > tests/data/tokenizer_scan_results.json

Needs the ``tokenizers`` package (not a test dependency).  For every pattern
and subject the output holds the pieces of ``Split(Regex(pattern),
"isolated")`` as UTF-8 byte offsets: the matches of the pattern and the text
between them, empty pieces dropped.  ``tests/test_scan.py`` compares the
generated ``<prefix>_find`` against them.  Oniguruma (Ruby syntax) treats
``^`` and ``$`` as line anchors, so the patterns are compiled with flag
``m``.
"""

import json
import sys
from pathlib import Path

import tokenizers
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

sys.path.insert(0, str(Path(__file__).parent))
from parse_hf_tokenizers import CORPUS  # noqa: E402

DATA = Path(__file__).parent
EXTRA_SUBJECTS = [
    "",
    " ",
    "a",
    "  \n",
    "x  ",
    "　　x",
    "'s'S'll'LL 's",
    "a\n\n b",
    "12345 1234567890",
    "\U0001F642\U0001F642 !!",
]


def byte_pieces(pattern: str, text: str) -> list[list[int]]:
    offsets = [len(text[:i].encode()) for i in range(len(text) + 1)]
    pieces = Split(Regex(pattern), "isolated").pre_tokenize_str(text)
    return [[offsets[a], offsets[e]] for _, (a, e) in pieces]


def main() -> None:
    with open(DATA / "tokenizer_compat_results.json", encoding="utf-8") as fh:
        cases = json.load(fh)["test_cases"]
    subjects = CORPUS.splitlines(keepends=True) + [CORPUS] + EXTRA_SUBJECTS
    out = []
    for case in cases:
        if case["role"] != "pattern":
            continue
        pattern = case["pattern"]
        out.append({
            "pattern": pattern,
            "flags": "m",
            "models": case["models"],
            "subjects": [
                {"input": s, "pieces": byte_pieces(pattern, s)} for s in subjects
            ],
        })
    payload = {
        "summary": {
            "oracle": f"tokenizers {tokenizers.__version__} Split(behavior='isolated')",
            "patterns": len(out),
        },
        "test_cases": out,
    }
    print(_compact_pieces(payload))


def _compact_pieces(payload: dict) -> str:
    """``json.dumps(indent=2)``, with each ``pieces`` list on one line."""
    marker = "\x00{}\x00"
    flat = []
    for case in payload["test_cases"]:
        for subject in case["subjects"]:
            flat.append(json.dumps(subject["pieces"], separators=(",", ":")))
            subject["pieces"] = marker.format(len(flat) - 1)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    for i, pieces in enumerate(flat):
        text = text.replace(json.dumps(marker.format(i)), pieces, 1)
    return text


if __name__ == "__main__":
    main()
