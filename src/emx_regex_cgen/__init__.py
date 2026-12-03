"""emx-regex-cgen: A regex to C code generator.

Generates portable, static C code that performs a fullmatch of a regular
expression (re2 syntax, or with ``syntax="oniguruma"`` that of Hugging
Face tokenizers).  Two engines are available: a table-driven,
minimised DFA and a bit-parallel position NFA; see :func:`generate`.
With ``scan=True`` the DFA instead searches text for the matches a
backtracking engine reports (as Hugging Face tokenizers split text).
"""

from .ast_nodes import PatternError
from .codegen import generate
from .compiler import DFAStateLimitExceeded, SizeLimitExceeded
from .result import GeneratedCode

__all__ = [
    "generate",
    "DFAStateLimitExceeded",
    "GeneratedCode",
    "PatternError",
    "SizeLimitExceeded",
]
