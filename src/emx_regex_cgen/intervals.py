"""Code-point intervals: sorted, disjoint ``(lo, hi)`` lists, and their
UTF-8 byte-range sequences."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence

_MAX_CP = 0x10FFFF


def _normalize(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping or adjacent intervals."""
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(ivs):
        if lo > hi:
            continue
        if out and lo <= out[-1][1] + 1:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def _set_to_intervals(cps) -> list[tuple[int, int]]:
    return _normalize([(c, c) for c in cps])


def _in_intervals(ivs: Sequence[tuple[int, int]], code: int) -> bool:
    """True when *code* lies in the sorted, disjoint intervals *ivs*."""
    i = bisect_left(ivs, (code + 1,)) - 1
    return i >= 0 and ivs[i][1] >= code


def _clip(ivs: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    return [(max(a, lo), min(b, hi)) for a, b in ivs if b >= lo and a <= hi]


def _remove_surrogates(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return _clip(ivs, 0, 0xD7FF) + _clip(ivs, 0xE000, _MAX_CP)


def _intersect(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The intersection of two sorted, disjoint interval lists."""
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _complement(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Complement normalized *ivs* within all scalar values (no surrogates)."""
    out: list[tuple[int, int]] = []
    nxt = 0
    for lo, hi in ivs:
        if lo > nxt:
            out.append((nxt, lo - 1))
        nxt = max(nxt, hi + 1)
    if nxt <= _MAX_CP:
        out.append((nxt, _MAX_CP))
    return _remove_surrogates(out)


_UTF8_MAX = (0x7F, 0x7FF, 0xFFFF)


def _utf8_sequences(lo: int, hi: int) -> list[list[tuple[int, int]]]:
    """Split code-point interval [lo, hi] into UTF-8 byte-range sequences.

    Each returned sequence is a list of ``(byte_lo, byte_hi)`` ranges such
    that the concatenation matches exactly the UTF-8 encodings of the code
    points in the sub-interval (the classic utf8-ranges construction).
    """
    out: list[list[tuple[int, int]]] = []
    todo = [(lo, hi)]
    while todo:
        s, e = todo.pop()
        if s > e:
            continue
        split = False
        for m in _UTF8_MAX:
            if s <= m < e:
                todo.append((m + 1, e))
                todo.append((s, m))
                split = True
                break
        if split:
            continue
        n = len(chr(s).encode("utf-8"))
        for i in range(1, n):
            mask = (1 << (6 * i)) - 1
            if s & ~mask != e & ~mask:
                if s & mask:
                    todo.append(((s | mask) + 1, e))
                    todo.append((s, s | mask))
                    split = True
                    break
                if e & mask != mask:
                    todo.append((e & ~mask, e))
                    todo.append((s, (e & ~mask) - 1))
                    split = True
                    break
        if split:
            continue
        bs = chr(s).encode("utf-8")
        be = chr(e).encode("utf-8")
        out.append(list(zip(bs, be)))
    return out
