"""The golden files: shared by ``test_golden.py`` and ``update_golden.py``
(kept free of pytest so the updater runs without it)."""

from __future__ import annotations

# (golden_filename, pattern, generate() keyword arguments)
CASES: list[tuple[str, str, dict]] = [
    # --- regex features (DFA) ---
    ("literal.c",              r"hello",                 {}),
    ("char_class.c",           r"[a-z0-9_]+",            {}),
    ("negated_class.c",        r"[^aeiou]+",              {}),
    ("dot.c",                  r".+",                     {}),
    ("alternation.c",          r"cat|dog|fish",           {}),
    ("quantifier_star.c",      r"ab*c",                   {}),
    ("quantifier_plus.c",      r"ab+c",                   {}),
    ("quantifier_optional.c",  r"colou?r",                {}),
    ("quantifier_repeat.c",    r"a{2,4}",                 {}),
    ("escape_digit.c",         r"\d{4}-\d{2}-\d{2}",     {}),
    ("escape_word.c",          r"\w+",                    {}),
    ("escape_space.c",         r"\s+",                    {}),
    ("unicode.c",              r"\x{00e9}+",              {}),
    ("anchors.c",              r"^start.*end$",           {}),
    # --- word boundary ---
    ("word_boundary.c",        r"\bword\b",               {}),
    ("non_word_boundary.c",    r"a\Bb",                   {}),
    # --- unicode property ---
    ("unicode_property.c",     r"\p{Nd}+",                {}),
    ("unicode_property_bitnfa.c", r"\p{Nd}+",             {"engine": "bitnfa"}),
    # --- look-ahead ---
    ("lookahead.c",            r"[a-z]+(?!ing)\w*",       {}),
    ("lookahead_bitnfa.c",     r"[a-z]+(?!ing)\w*",       {"engine": "bitnfa"}),
    # --- word boundary (bitnfa) ---
    ("word_boundary_bitnfa.c",     r"\bword\b",           {"engine": "bitnfa"}),
    ("non_word_boundary_bitnfa.c", r"a\Bb",               {"engine": "bitnfa"}),
    # --- CLI options / flags (DFA) ---
    ("flag_ignorecase.c",      r"[a-z]+",                 {"flags": "i"}),
    ("flag_dotall.c",          r".+",                     {"flags": "s"}),
    ("flag_multiline.c",       r"[a-z]+",                 {"flags": "m"}),
    ("flag_verbose.c",         r"(?x) [a-z]+ # letters", {"flags": "x"}),
    ("encoding_bytes.c",       r"[\x80-\xff]+",           {"encoding": "bytes"}),
    ("unicode_classes.c",      r"\s+",                    {"unicode_classes": True}),
    # 16 DFA states needed: falls back to the bit-parallel NFA.
    ("max_dfa_states.c",       r"(a|b)*a(a|b)(a|b)(a|b)", {"max_dfa_states": 8}),
    ("prefix.c",               r"[a-z]+",                 {"prefix": "my_matcher"}),
    ("emit_main.c",            r"\d+",                    {"emit_main": True}),
    ("alphabet_compression.c", r"hello",          {"alphabet_compression": "yes", "unit": "byte"}),
    ("unit_byte.c",            r"\x{00e9}+",              {"unit": "byte"}),
    # 68 states over UTF-8 bytes: built over code-point classes (5 states).
    ("unit_codepoint_classes.c", r"\p{Nd}{3}",
     {"unicode_classes": True, "max_dfa_states": 6}),
    ("row_dedup.c",            r"hello",                  {"row_dedup": "yes"}),
    ("comb_compression.c",     r"hello",                  {"comb_compression": "yes"}),
    ("early_exit.c",           r"hello",                  {"early_exit": True}),
    ("scan.c",                 r"a|ab",                   {"scan": True, "emit_main": True}),
    ("scan_unit_codepoint.c",  r"a+(?!é)|é",
     {"scan": True, "unit": "codepoint", "emit_main": True}),
    ("scan_word_boundary.c",   r"\bl'",
     {"scan": True, "syntax": "oniguruma", "emit_main": True}),
    ("scan_lookbehind.c",      r"(?<=[\x{980}-\x{9ff}]):",
     {"scan": True, "syntax": "oniguruma", "emit_main": True}),
    ("scan_search_start.c",    r"\A[0-9]{3}|\G[0-9]{3}",
     {"scan": True, "syntax": "oniguruma", "emit_main": True}),
    ("scan_lookahead_checked.c", r"\d{1,3}(?=(?:\d{3})*(?!\d))",
     {"scan": True, "emit_main": True}),
    # Its look-ahead exceeds 30 states over UTF-8 bytes: built over
    # code-point classes, the look-ahead reads classes too.
    ("scan_codepoint_classes.c", r"\p{Nd}{1,3}(?=(?>\p{Nd}{3})*(?:\P{Nd}|$))|\G\p{Nd}{3}",
     {"scan": True, "syntax": "oniguruma", "max_dfa_states": 30, "emit_main": True}),
    ("syntax_oniguruma.c",     r"0x\h{2}?",              {"syntax": "oniguruma"}),
    ("syntax_atomic.c",        r"(?>[0-9]*)x|(?>ab|cd)", {"syntax": "oniguruma"}),
    ("syntax_backref.c",       r"([.!?])\1*",            {"syntax": "oniguruma"}),
    # --- regex features (bitnfa) ---
    ("literal_bitnfa.c",              r"hello",                 {"engine": "bitnfa"}),
    ("char_class_bitnfa.c",           r"[a-z0-9_]+",            {"engine": "bitnfa"}),
    ("negated_class_bitnfa.c",        r"[^aeiou]+",              {"engine": "bitnfa"}),
    ("dot_bitnfa.c",                  r".+",                     {"engine": "bitnfa"}),
    ("alternation_bitnfa.c",          r"cat|dog|fish",           {"engine": "bitnfa"}),
    ("quantifier_star_bitnfa.c",      r"ab*c",                   {"engine": "bitnfa"}),
    ("quantifier_plus_bitnfa.c",      r"ab+c",                   {"engine": "bitnfa"}),
    ("quantifier_optional_bitnfa.c",  r"colou?r",                {"engine": "bitnfa"}),
    ("quantifier_repeat_bitnfa.c",    r"a{2,4}",                 {"engine": "bitnfa"}),
    ("escape_digit_bitnfa.c",         r"\d{4}-\d{2}-\d{2}",     {"engine": "bitnfa"}),
    ("escape_word_bitnfa.c",          r"\w+",                    {"engine": "bitnfa"}),
    ("escape_space_bitnfa.c",         r"\s+",                    {"engine": "bitnfa"}),
    ("unicode_bitnfa.c",              r"\x{00e9}+",              {"engine": "bitnfa"}),
    ("anchors_bitnfa.c",              r"^start.*end$",           {"engine": "bitnfa"}),
    # --- CLI options / flags (bitnfa) ---
    ("flag_ignorecase_bitnfa.c",  r"[a-z]+",     {"engine": "bitnfa", "flags": "i"}),
    ("flag_dotall_bitnfa.c",      r".+",          {"engine": "bitnfa", "flags": "s"}),
    ("flag_multiline_bitnfa.c",   r"[a-z]+",      {"engine": "bitnfa", "flags": "m"}),
    ("flag_verbose_bitnfa.c",     r"(?x) [a-z]+ # letters",
     {"engine": "bitnfa", "flags": "x"}),
    ("encoding_bytes_bitnfa.c",   r"[\x80-\xff]+",
     {"engine": "bitnfa", "encoding": "bytes"}),
    ("unicode_classes_bitnfa.c",  r"\s+",
     {"engine": "bitnfa", "unicode_classes": True}),
    ("prefix_bitnfa.c",           r"[a-z]+",
     {"engine": "bitnfa", "prefix": "my_matcher"}),
    ("emit_main_bitnfa.c",        r"\d+",
     {"engine": "bitnfa", "emit_main": True}),
    # --- bitnfa variant-specific ---
    ("bitnfa_uint8.c",        r"ab",                              {"engine": "bitnfa"}),
    ("bitnfa_uint16.c",       r"cat|dog|fish",                    {"engine": "bitnfa"}),
    ("bitnfa_uint32.c",       r"abcdefghijklmnopq",               {"engine": "bitnfa"}),
    ("bitnfa_uint32_array.c", r"abcdefghijklmnopqrstuvwxyz012345", {"engine": "bitnfa"}),
    ("bitnfa_unit_byte.c",    r"[a-z0-9_]+",          {"engine": "bitnfa", "unit": "byte"}),
    # Over UTF-8 bytes 475 positions: over code-point classes 5.
    ("bitnfa_codepoint_classes.c", r" ?\p{L}+| ?\p{N}+",
     {"engine": "bitnfa", "syntax": "oniguruma"}),
]
