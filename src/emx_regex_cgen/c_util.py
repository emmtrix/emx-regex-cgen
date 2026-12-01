"""Helpers shared by the C code emitters."""

from __future__ import annotations


def comment_text(text: str) -> str:
    r"""Make *text* safe to embed inside a C block comment.

    ``*/`` would end the comment early and ``/*`` triggers ``-Wcomment``;
    both are broken up with a backslash.  Line breaks and other control
    characters are written as escapes so the comment keeps its layout.
    """
    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ch == "\x7f":
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out).replace("*/", "*\\/").replace("/*", "/\\*")
