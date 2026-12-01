from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

try:
    import xdist  # noqa: F401
except ImportError:
    HAS_XDIST = False
else:
    HAS_XDIST = True

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "tests" / "data"

# Fullmatch test suites: name -> (cases JSON, expected-errors JSON, test-id prefix).
# Both JSON files share the layout of ``re2_compat_results.json`` /
# ``re2_compat_errors.json``; regenerate the error files with
# ``python tests/update_codegen_errors.py``.
CODEGEN_SUITES: dict[str, tuple[Path, Path, str]] = {
    "re2": (DATA / "re2_compat_results.json", DATA / "re2_compat_errors.json", "tc"),
    "tokenizer": (
        DATA / "tokenizer_compat_results.json",
        DATA / "tokenizer_compat_errors.json",
        "tok",
    ),
}

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_codegen_cases() -> dict[str, list[dict]]:
    cases: dict[str, list[dict]] = {}
    for suite, (cases_json, _errors_json, _prefix) in CODEGEN_SUITES.items():
        with open(cases_json, encoding="utf-8") as fh:
            cases[suite] = json.load(fh)["test_cases"]
    return cases


def _load_codegen_errors() -> dict[tuple[str, str, int], str]:
    errors: dict[tuple[str, str, int], str] = {}
    for suite, (_cases_json, errors_json, _prefix) in CODEGEN_SUITES.items():
        with open(errors_json, encoding="utf-8") as fh:
            data = json.load(fh)
        for entry in data["errors"]:
            case_idx = entry["case_idx"]
            for engine in ("dfa", "bitnfa"):
                error = entry.get(f"{engine}_error")
                if error is not None:
                    errors[(suite, engine, case_idx)] = error
    return errors


def pytest_configure(config: pytest.Config) -> None:
    if hasattr(config, "workerinput"):
        config._codegen_cases = config.workerinput["codegen_cases"]
        config._codegen_errors = config.workerinput["codegen_errors"]
    else:
        config._codegen_cases = _load_codegen_cases()
        config._codegen_errors = _load_codegen_errors()


if HAS_XDIST:
    def pytest_configure_node(node) -> None:
        node.workerinput["codegen_cases"] = node.config._codegen_cases
        node.workerinput["codegen_errors"] = node.config._codegen_errors


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if metafunc.module.__name__ != "tests.test_codegen" or "case_key" not in metafunc.fixturenames:
        return

    params: list[pytest.ParameterSet] = []
    for suite, cases in metafunc.config._codegen_cases.items():
        prefix = CODEGEN_SUITES[suite][2]
        for idx, tc in enumerate(cases):
            if not tc["subjects"]:
                continue
            safe = tc["pattern"][:35].replace("\n", "\\n").replace("\r", "\\r")
            params.append(pytest.param((suite, idx), id=f"{prefix}{idx}_{safe}"))
    metafunc.parametrize("case_key", params)


@pytest.fixture(scope="session")
def codegen_cases(pytestconfig: pytest.Config) -> dict[str, list[dict]]:
    return pytestconfig._codegen_cases


@pytest.fixture(scope="session")
def codegen_errors(pytestconfig: pytest.Config) -> dict[tuple[str, str, int], str]:
    return pytestconfig._codegen_errors
