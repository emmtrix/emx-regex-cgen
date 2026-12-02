#!/usr/bin/env python3
"""
Extract pre-tokenizer regexes from Hugging Face ``tokenizer.json`` files and
build fullmatch test cases for them.

Usage:
    python tests/data/parse_hf_tokenizers.py > tests/data/tokenizer_compat_results.json

The script downloads ``tokenizer.json`` for every model in ``MODELS`` into
``tests/data/hf_tokenizers/`` (skipped when the file already exists).

For every distinct regex it emits one test case for the whole pattern and
one per top-level alternative, so that the supported parts of a pattern are
exercised even while the whole pattern is not (e.g. because of ``(?!\\S)``).

Expected results come from the ``regex`` module, which (unlike re2) accepts
look-around and is close to the Oniguruma engine that ``tokenizers`` uses.
The output has the same layout as ``re2_compat_results.json``.
"""

import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

import regex

CACHE_DIR = Path(__file__).parent / "hf_tokenizers"

# Popular models whose tokenizer.json is publicly downloadable (no gating).
# Llama 3 and Gemma are taken from the unsloth mirrors of the gated repos.
MODELS = [
    "openai-community/gpt2",
    "EleutherAI/gpt-neox-20b",
    "FacebookAI/roberta-base",
    "microsoft/phi-2",
    "microsoft/phi-4",
    "microsoft/Phi-3-mini-4k-instruct",
    "unsloth/Llama-3.2-1B-Instruct",
    "unsloth/Meta-Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "mistralai/Mistral-7B-v0.1",
    "mistralai/Mistral-Small-24B-Instruct-2501",
    "unsloth/Mistral-Nemo-Instruct-2407",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/deepseek-coder-6.7b-base",
    "deepseek-ai/deepseek-llm-7b-base",
    "unsloth/gemma-2-2b",
    "unsloth/gemma-3-1b-it",
    "tiiuae/falcon-7b",
    "tiiuae/Falcon3-7B-Instruct",
    "bigscience/bloom",
    "bigcode/starcoder2-7b",
    "allenai/OLMo-2-1124-7B",
    "HuggingFaceTB/SmolLM2-1.7B",
    "ibm-granite/granite-3.1-8b-instruct",
    "openai/gpt-oss-20b",
    "Xenova/gpt-4o",
    "Xenova/gpt-4",
    "zai-org/GLM-4.5",
    "THUDM/glm-4-9b-chat-hf",
    "stabilityai/stablelm-2-1_6b",
    "MiniMaxAI/MiniMax-M1-80k",
    "Salesforce/codegen-350M-mono",
    "google-t5/t5-base",
    "google-bert/bert-base-uncased",
]

# One model per regex that emx-regex-cgen did not support yet (from a crawl
# of 6308 Hugging Face tokenizer.json files, 2026-12-02), with the feature
# it needs.  Only ``hf_scan_cases.py`` reads them: their regexes are
# Oniguruma, the ``regex`` oracle of this script reads some differently.
# ``tools/hf_support_status.py`` reports which of them work.
SUPPORT_MODELS = [
    "bigscience/bloom",  # nested character class
    "Gen-Verse/MMaDA-8B-Base",  # possessive quantifier
    "lewtun/riemann-nano",  # possessive quantifier
    "avey-ai/avey-b1-base-exp",  # possessive quantifier
    "pysentimiento/robertuito-base-uncased",  # \W
    "dicta-il/dictabert",  # \w
    "dicta-il/neodictabert-bilingual-embed",  # \w
    "ekwek/Soprano-80M",  # \w
    "Sefaria/BeRTevot",  # \w
    "sivan22/halacha-siman-classifier",  # \w
    "CohereLabs/North-Mini-Code-1.0",  # \b
    "almanach/camembertv2-base",  # \b, byte escapes \x7f-\x9f
    "hfmlsoc/ncii-guard-v02",  # \uHHHH
    "IFM/K2-Horizon-7B",  # \uHHHH
    "maxwell-model/Maxwell-V1-Flash",  # \uHHHH
    "Horizon-Labs/prompt-injection-guard-small",  # bidi controls in the C comment
    "PartAI/TookaBERT-Base",  # bidi and C1 controls in the C comment
    "llm-jp/llm-jp-modernbert-base",  # look-behind
    "Xenova/mms-tts-eng",  # look-behind
    "neuropark/sahajBERT",  # look-behind
    "tahrirchi/tahrirchi-bert-base",  # look-behind
    "knowledgator/gliformer-0.4b-v1.5",  # look-behind
    "mistralai/Mistral-Large-4-1T-A52B",  # look-around inside look-ahead
    "KRAFTON/Raon-1-mini",  # look-around inside look-ahead
    "openarcane/Volt-TTS",  # look-around inside look-ahead
    "baidu/ERNIE-5.5-Flash-Base",  # atomic group, \G, \z inside look-ahead
    "nvidia/NVIDIA-Nemotron-Parse-v1.1",  # backreference
]

# The regex that ``ByteLevel(use_regex=true)`` applies implicitly.
GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

# Multilingual text, code and astral-plane characters (math alphanumerics,
# Deseret, emoji, CJK extension B) used to derive subjects.
CORPUS = (
    "Hello world! It's 2026-12-01, we'll test THIS: don't, I'M, you'RE, they'Ve.\n"
    "we're they've I'm you'll he'd she's it't\n"
    "    def foo(x):\r\n        return x**2  # comment\n\n\tTabs\tand   spaces   \n"
    "Ünïcödé façade naïve Straße ΑΒΓ αβγ Привет мир! "
    "日本語のテキスト、カタカナ。中文测试，标点！\n"
    "한국어 텍스트 עברית العربية ١٢٣ हिन्दी पाठ। emoji 🙂🚀 ¿Qué? «quotes» — dash… "
    "3.14159 1234567\n"
    "CamelCaseWord HTTPServer iPhone xmlHTTPRequest URL/path/to/file.c ++i; a->b; x != y\n"
    "𝐀𝐁𝐂 bold 𝟙𝟚𝟛 𐐀𐐨 Deseret 𠀀𠀁 ext-B ✓ ≠ ∑ €100 £5 ½ ² Ⅻ\n"
    "🙂we 🚀go 𝐀bc x𝐀 ✓ok 中文abc\n"
    # Non-ASCII White_Space (\s in HF) and look-alikes that are not (\x1c, ZWSP).
    "nbsp\u00a0here  \u00a0\u00a0two ideo\u3000space\u3000\u3000 ls\u2028ps\u2029nel\u0085"
    "thin\u2009x \u202f\u205f\u1680 fs\x1cgs zw\u200bsp\n"
)

MAX_POSITIVE = 40
MAX_NEGATIVE = 40


def _download(model: str) -> Path | None:
    path = CACHE_DIR / (model.replace("/", "__") + ".json")
    if path.exists():
        return path
    url = f"https://huggingface.co/{model}/resolve/main/tokenizer.json"
    print(f"Downloading {url} ...", file=sys.stderr)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
    except urllib.error.URLError as exc:
        print(f"  skipped: {exc}", file=sys.stderr)
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _collect_regexes(node, section: str, out: list[tuple[str, str]]) -> None:
    """Collect ``(kind, pattern)`` pairs from a normalizer/pre_tokenizer tree."""
    if isinstance(node, list):
        for child in node:
            _collect_regexes(child, section, out)
        return
    if not isinstance(node, dict):
        return
    kind = node.get("type")
    if kind == "Sequence":
        for key in ("pretokenizers", "normalizers"):
            if key in node:
                _collect_regexes(node[key], section, out)
        return
    pattern = node.get("pattern")
    if isinstance(pattern, dict) and "Regex" in pattern:
        out.append((f"{section}.{kind}", pattern["Regex"]))
    elif kind == "ByteLevel" and section == "pre_tokenizer" and node.get("use_regex", True):
        out.append((f"{section}.ByteLevel", GPT2_PATTERN))


def split_top_level(pattern: str) -> list[str]:
    """Split *pattern* at its top-level ``|`` (outside groups and classes)."""
    parts: list[str] = []
    depth = 0
    in_class = False
    start = 0
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
        elif c == "[":
            in_class = True
            # A ']' right after '[' or '[^' is a literal.
            if pattern[i + 1:i + 2] == "^":
                i += 1
            if pattern[i + 1:i + 2] == "]":
                i += 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "|" and depth == 0:
            parts.append(pattern[start:i])
            start = i + 1
        i += 1
    parts.append(pattern[start:])
    return parts


def make_subjects(pattern: str, rnd: random.Random) -> list[dict]:
    """Derive matching and non-matching subjects for *pattern* from CORPUS."""
    compiled = regex.compile(pattern)
    candidates: list[str] = []
    pieces = [m.group() for m in compiled.finditer(CORPUS) if m.group()]
    candidates += pieces
    for m in compiled.finditer(CORPUS):
        s, e = m.span()
        if e < len(CORPUS):
            candidates.append(CORPUS[s:e + 1])
        if s > 0:
            candidates.append(CORPUS[s - 1:e])
    for _ in range(400):
        a = rnd.randrange(len(CORPUS))
        candidates.append(CORPUS[a:a + rnd.randint(1, 6)])
    candidates.append("")

    positive: list[str] = []
    negative: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        bucket = positive if compiled.fullmatch(cand) else negative
        bucket.append(cand)
    # Sample (deterministically) instead of truncating so that every part of
    # the corpus, including the astral-plane line at its end, is represented.
    positive = rnd.sample(positive, min(MAX_POSITIVE, len(positive)))
    negative = rnd.sample(negative, min(MAX_NEGATIVE, len(negative)))
    return [{"input": s, "match": True} for s in positive] + [
        {"input": s, "match": False} for s in negative
    ]


def main() -> None:
    sources: dict[str, list[str]] = {}
    no_regex: list[str] = []
    for model in MODELS:
        path = _download(model)
        if path is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        found: list[tuple[str, str]] = []
        for section in ("normalizer", "pre_tokenizer"):
            _collect_regexes(data.get(section), section, found)
        if not found:
            no_regex.append(model)
        for kind, pattern in found:
            sources.setdefault(pattern, []).append(f"{model} ({kind})")

    test_cases: list[dict] = []
    oracle_errors: list[dict] = []
    seen: set[str] = set()
    for pattern, models in sources.items():
        alternatives = split_top_level(pattern)
        variants = [(pattern, "pattern")]
        if len(alternatives) > 1:
            variants += [(alt, f"alternative {i}") for i, alt in enumerate(alternatives)]
        for variant, role in variants:
            if variant in seen:
                for tc in test_cases:
                    if tc["pattern"] == variant:
                        tc["models"] = sorted(set(tc["models"]) | set(models))
                continue
            seen.add(variant)
            rnd = random.Random(variant)
            try:
                subjects = make_subjects(variant, rnd)
            except regex.error as exc:
                oracle_errors.append({"pattern": variant, "models": models, "error": str(exc)})
                continue
            test_cases.append({
                "pattern": variant,
                "flags": "",
                "role": role,
                "models": sorted(models),
                "subjects": subjects,
            })

    output = {
        "summary": {
            "models": len(MODELS),
            "models_without_regex": no_regex,
            "distinct_patterns": len(sources),
            "test_cases": len(test_cases),
            "oracle": f"regex {regex.__version__}",
        },
        "oracle_errors": oracle_errors,
        "test_cases": test_cases,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
