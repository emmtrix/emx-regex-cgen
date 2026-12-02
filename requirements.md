# Requirements

## Functional Requirements

| ID | Description | Status |
|----|-------------|--------|
| FR-01 | Generate C code that performs a **fullmatch** of a given regular expression against an input string. | ✅ |
| FR-02 | The generated match function has the signature `bool regex_match(const char *input, size_t len)`. | ✅ |
| FR-03 | Optionally emit a `main()` function that reads `argv[1]` and returns exit-code 0 (match), 1 (no match), or 2 (usage error). | ✅ |
| FR-04 | Support the **re2** feature set (no backreferences, no look-behind), plus look-ahead. | ✅ |
| FR-05 | Support regex flags: case-insensitive (`i`), dot-all (`s`), multiline (`m`), also as inline groups `(?i)` / `(?i:…)`. | ✅ |
| FR-06 | Usable as a **Python library** (`from emx_regex_cgen import generate`). | ✅ |
| FR-07 | Usable as a **CLI tool** (`emx-regex-cgen <pattern> [options]`). | ✅ |
| FR-08 | **Scan mode**: generate `bool regex_find(input, len, from, *start, *end)`, which finds the leftmost match a backtracking engine (Oniguruma, as used by Hugging Face tokenizers) reports. | ✅ |
| FR-09 | **Oniguruma syntax** (`syntax="oniguruma"`): read patterns as Hugging Face tokenizers' Oniguruma (Ruby syntax) does: line anchors `^`/`$`, `\Z`, `(?m)` = dot-all, `x{n}?` = optional, `\h`, `\N`, `\O`, `\uHHHH`, `\xHH` as UTF-8 bytes (`\xc3\xa9` = `é`), `(?'name'…)`, `(?#…)`, loose `\p{…}` names; Unicode `\d`/`\s`; Oniguruma case folding (`(?i)ß` matches `ss`). | ✅ |
| FR-10 | **Unicode version per syntax**: properties, Unicode `\d` and case folding use the Unicode version of the imitated engine (re2: 15.1, Oniguruma of tokenizers 0.23: 16.0), independent of the Python running the generator. | ✅ |
| FR-11 | **Code-point unit** (`unit="codepoint"`, `"auto"` when smaller): the fullmatch DFA reads code points through a code point → class map; the generated code decodes UTF-8 and rejects ill-formed input, so it matches the same strings as the byte DFA.  In scan mode (`"auto"`: when the byte table also exceeds `size_threshold` cells) the search reports the same matches as the byte unit on any input. | ✅ |

## Non-Functional Requirements

| ID | Description | Status |
|----|-------------|--------|
| NF-01 | Generated C code is **static** – no dynamic memory allocation, no external dependencies beyond standard C headers. | ✅ |
| NF-02 | The byte-unit DFA inner matching loop is **branch-free** (without early exit) and suitable for auto-vectorisation when embedded in a `for` loop.  The code-point unit branches on non-ASCII characters (UTF-8 decoding); with comb compression the compiler may branch on the comb check. | ✅ |
| NF-03 | The DFA transition table uses `static const` arrays for read-only, position-independent data. | ✅ |
| NF-04 | Python ≥ 3.10 support. | ✅ |
| NF-05 | Generated C code compiles with GCC and Clang without warnings under `-Wall -Wextra`. | ✅ |

## Testing Requirements

| ID | Description | Status |
|----|-------------|--------|
| TR-01 | Parameterised pytest suites driven by `re2_compat_results.json` and `tokenizer_compat_results.json`. | ✅ |
| TR-02 | Test strategy: generate C → compile → execute → compare exit code. | ✅ |
| TR-03 | CI pipeline with pytest and ruff linting via GitHub Actions. | ✅ |

## Code Generation Pipeline

```
Regex pattern (string)
        │
        ▼
  AST (parser.py)
        │
        ▼
  Thompson NFA ─────────────────┐
        │                       │  engine "bitnfa", or "auto" when
        ▼                       │  the DFA exceeds max_dfa_states
  Subset-construction DFA       ▼
        │                 Position NFA (≤ 256 positions)
        ▼                       │
  Hopcroft-minimised DFA        ▼
        │                 Bit-parallel C code
        ├──────────────────────┐
        ▼                      ▼  unit "codepoint" ("auto": when smaller)
  Table-driven C code    DFA over code-point classes (codepoint.py)
  (byte unit)                  │
                               ▼
                         Table-driven C code with UTF-8 decoding
```
