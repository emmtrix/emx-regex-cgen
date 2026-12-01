"""emx-regex-cgen: A regex to C code generator.

Generates portable, static C code that performs a fullmatch of a regular
expression (re2 syntax).  Two engines are available: a table-driven,
minimised DFA and a bit-parallel position NFA; see :func:`generate`.
"""

from .codegen import generate
from .compiler import DFAStateLimitExceeded
from .parser import PatternError
from .result import GeneratedCode

__all__ = ["generate", "DFAStateLimitExceeded", "GeneratedCode", "PatternError"]
