#!/usr/bin/env python3
"""
Record how Hugging Face ``tokenizers`` splits text with every regex of the
models in ``MODELS`` and ``SUPPORT_MODELS`` (``parse_hf_tokenizers.py``).

Usage:
    python tests/data/hf_scan_cases.py > tests/data/tokenizer_scan_results.json

Needs the ``tokenizers`` package (not a test dependency).  For every pattern
and subject the output holds the pieces of ``Split(Regex(pattern),
"isolated")`` as UTF-8 byte offsets: the matches of the pattern and the text
between them, empty pieces dropped.  ``tests/test_scan.py`` compares the
generated ``<prefix>_find`` against them, compiled with
``syntax="oniguruma"`` (a pattern the generator rejects is an expected
failure there); ``tools/hf_support_status.py`` reports the status of every
pattern in ``hf_support_status.md``.
"""

import json
import sys
from pathlib import Path

import tokenizers
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

sys.path.insert(0, str(Path(__file__).parent))
from parse_hf_tokenizers import (  # noqa: E402
    CORPUS,
    MODELS,
    SUPPORT_MODELS,
    _collect_regexes,
    _download,
)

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
    # Text for the regexes of SUPPORT_MODELS: Hebrew prefixes, French
    # elision, mentions, invisible and control characters, Southeast Asian
    # scripts, long numbers and dates, look-behind contexts.
    "RT @usuario: mira url, @usuario! http url\n",
    "ושמש מבש שבוע ולמשה כשהלך [UNK] שלום, עולם: בשנת ה'תשפ\"ה\n",
    "l'homme qu'il jusqu'à c'est n'est J'ai lorsqu'on presqu'île\n",
    "ctl\x01\x7f\x85\x9f soft\u00adhy zw\u200b\u200elrm\u202ertl\u2066iso\u2069 "
    "bom\ufeff vs\ufe0f mn\u180e\n",
    "ไทย ພາສາລາວ မြန်မာ ខ្មែរ বাংলা:ভাষা o`zbek tosh'kent\n",
    "12345678901234567890 1,234,567 2026-12-02T10:00:00 v3.5. end.\n",
    "a : b (c); d: e ;f\n",
]


def byte_pieces(pattern: str, text: str) -> list[list[int]]:
    offsets = [len(text[:i].encode()) for i in range(len(text) + 1)]
    pieces = Split(Regex(pattern), "isolated").pre_tokenize_str(text)
    return [[offsets[a], offsets[e]] for _, (a, e) in pieces]


def _patterns() -> dict[str, list[str]]:
    """Every regex of the models, with the models (and nodes) using it."""
    sources: dict[str, list[str]] = {}
    for model in MODELS + SUPPORT_MODELS:
        path = _download(model)
        if path is None:
            # Never record a partial set: the patterns of the model would
            # silently drop out of the tests and the support report.
            raise SystemExit(f"cannot load the tokenizer.json of {model}")
        data = json.loads(path.read_text(encoding="utf-8"))
        found: list[tuple[str, str]] = []
        for section in ("normalizer", "pre_tokenizer"):
            _collect_regexes(data.get(section), section, found)
        for kind, pattern in found:
            entry = f"{model} ({kind})"
            if entry not in sources.setdefault(pattern, []):
                sources[pattern].append(entry)
    return sources


def main() -> None:
    subjects = CORPUS.splitlines(keepends=True) + [CORPUS] + EXTRA_SUBJECTS
    out = []
    for pattern, models in _patterns().items():
        try:
            Regex(pattern)
        except Exception as exc:  # noqa: BLE001 - tokenizers raises a plain Exception
            print(f"skipped (tokenizers: {exc}): {pattern!r}", file=sys.stderr)
            continue
        out.append({
            "pattern": pattern,
            "syntax": "oniguruma",
            "models": sorted(models),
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
