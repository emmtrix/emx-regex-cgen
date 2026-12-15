"""Command-line interface for emx-regex-cgen."""

from __future__ import annotations

import argparse
import inspect
import sys

from .codegen import ENCODINGS, ENGINES, LINKAGES, MODES, SYNTAXES, UNITS, generate
from .compiler import PCRE_OPTIONS

# Option defaults come from generate() so the two cannot drift apart.
_DEFAULTS = {
    name: param.default for name, param in inspect.signature(generate).parameters.items()
}


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="emx-regex-cgen",
        description=(
            "Generate C code that performs a fullmatch (or, with --scan, a search) "
            "for a regular expression."
        ),
    )
    parser.add_argument("pattern", help="Regular expression pattern")
    parser.add_argument(
        "-o",
        "--output",
        default="-",
        help="Output file (default: stdout)",
    )
    parser.add_argument(
        "--emit-main",
        action="store_true",
        help="Also emit a main() function (exit 0=match, 1=no match, 2=error; "
        "with --scan: print each match as 'start end')",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Generate <prefix>_find(), a search for the leftmost match that a "
        "backtracking engine (e.g. Hugging Face tokenizers) reports; DFA only",
    )
    parser.add_argument(
        "--prefix",
        default=_DEFAULTS["prefix"],
        help="Prefix for all generated C identifiers: arrays and match function; "
        "must be a C identifier (default: %(default)s)",
    )
    parser.add_argument(
        "--linkage",
        choices=LINKAGES,
        default=_DEFAULTS["linkage"],
        help="Linkage of the match (or find) function: extern (default) or "
        "static, for code embedded in a larger translation unit; tables and "
        "helpers are always static",
    )
    parser.add_argument(
        "--syntax",
        choices=SYNTAXES,
        default=_DEFAULTS["syntax"],
        help="Pattern syntax: re2 (default), oniguruma (Hugging Face tokenizers: "
        "^/$ match at lines, (?m) is dot-all, \\h is a hex digit, ...; implies "
        "--unicode-classes) or pcre (PCRE2 in UTF mode: flag x is extended mode, "
        "$ also matches before a final newline, \\h/\\v are white space, ...)",
    )
    parser.add_argument(
        "--pcre-option",
        dest="pcre_options",
        action="append",
        choices=sorted(PCRE_OPTIONS),
        default=[],
        metavar="NAME",
        help="PCRE2 compile option for --syntax pcre (repeatable): alt_bsux "
        "(\\uhhhh/\\xhh with exactly 4/2 hex digits, else the letters u/U/x) "
        "or allow_empty_class ([] never matches, [^] matches any character)",
    )
    parser.add_argument(
        "--flags",
        default=_DEFAULTS["flags"],
        help="Regex flags: i (case-insensitive), s (dot-all), m (multiline); "
        "x is extended mode with --syntax pcre, else accepted and ignored (use "
        "inline (?x) for free-spacing)",
    )
    parser.add_argument(
        "--encoding",
        choices=ENCODINGS,
        default=_DEFAULTS["encoding"],
        help="Input encoding: utf8 (default, Unicode-aware) or bytes (raw byte semantics)",
    )
    parser.add_argument(
        "--unicode-classes",
        action="store_true",
        help="Unicode \\d (Nd) and \\s (White_Space), as in Hugging Face "
        "tokenizers; rejects \\w, \\b and POSIX classes (utf8 only)",
    )
    parser.add_argument(
        "--max-dfa-states",
        type=_positive_int,
        default=_DEFAULTS["max_dfa_states"],
        help="DFA state limit; beyond it unit auto and codepoint (utf8) build the "
        "DFA over code-point classes, then engine auto falls back to bitnfa and "
        "engine dfa fails (default: %(default)s)",
    )
    parser.add_argument(
        "--unit",
        choices=UNITS,
        default=_DEFAULTS["unit"],
        help=(
            "What a DFA transition or bitnfa step reads: byte, codepoint (decodes UTF-8 and "
            "looks up the code point's class; rejects ill-formed UTF-8), or "
            "auto (codepoint when its tables are smaller, with --scan when "
            "the byte table also exceeds --size-threshold, and "
            "--alphabet-compression is not yes; default)"
        ),
    )
    parser.add_argument(
        "--row-dedup",
        choices=MODES,
        default=_DEFAULTS["row_dedup"],
        help=(
            "Transition-row deduplication: yes (always), no (never), "
            "auto (when the table exceeds --size-threshold and it saves "
            "at least 25 %% of the table bytes; default)"
        ),
    )
    parser.add_argument(
        "--comb-compression",
        choices=MODES,
        default=_DEFAULTS["comb_compression"],
        help=(
            "Comb compression of the transition rows (each row keeps only "
            "the entries that differ from its most frequent successor, the "
            "rows overlaid in one array): yes (always; not with --row-dedup "
            "yes), no (never), auto (when the table exceeds --size-threshold "
            "and it saves at least 25 %% of the table bytes; default)"
        ),
    )
    parser.add_argument(
        "--alphabet-compression",
        choices=MODES,
        default=_DEFAULTS["alphabet_compression"],
        help=(
            "Alphabet compression of the byte unit into equivalence classes: "
            "yes (unless it needs 256 columns), no (never), auto (when it "
            "makes the tables smaller; default)"
        ),
    )
    parser.add_argument(
        "--size-threshold",
        type=int,
        default=_DEFAULTS["size_threshold"],
        help=(
            "Table-size threshold (cells = states × columns) for --row-dedup "
            "auto, --comb-compression auto and, with --scan, --unit auto "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--early-exit",
        choices=["yes", "no"],
        default="yes" if _DEFAULTS["early_exit"] else "no",
        help=(
            "Emit early-exit check inside the DFA loop: yes (break when dead "
            "state is reached), no (always process full input; default)"
        ),
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default=_DEFAULTS["engine"],
        help=(
            "Backend engine: auto (try DFA first, fall back to bitnfa; default), "
            "dfa (table-driven minimised DFA), "
            "bitnfa (bit-parallel NFA)"
        ),
    )

    args = parser.parse_args(argv)

    try:
        code = generate(
            args.pattern,
            flags=args.flags,
            emit_main=args.emit_main,
            prefix=args.prefix,
            encoding=args.encoding,
            engine=args.engine,
            row_dedup=args.row_dedup,
            comb_compression=args.comb_compression,
            alphabet_compression=args.alphabet_compression,
            size_threshold=args.size_threshold,
            early_exit=(args.early_exit == "yes"),
            unicode_classes=args.unicode_classes,
            max_dfa_states=args.max_dfa_states,
            scan=args.scan,
            syntax=args.syntax,
            pcre_options=args.pcre_options,
            unit=args.unit,
            linkage=args.linkage,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output == "-":
        sys.stdout.write(code.render())
    else:
        with open(args.output, "w") as fh:
            fh.write(code.render())


if __name__ == "__main__":
    main()
