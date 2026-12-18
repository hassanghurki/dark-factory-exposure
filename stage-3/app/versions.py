"""Ecosystem definitions and exact version grammars/orders for Exposure Stage 2."""
from __future__ import annotations

import functools
import re

ECOSYSTEMS: tuple[str, ...] = ("plain", "wren", "heron", "crane")
ECOSYSTEM_SET: frozenset[str] = frozenset(ECOSYSTEMS)
MAX_VERSION_LEN: int = 64

# A number: non-negative decimal integer, <= 9 digits, no leading zero (except "0").
_N = r"(?:0|[1-9][0-9]{0,8})"
_N_RE = re.compile(_N, re.ASCII)

_PLAIN_RE = re.compile(rf"({_N})\.({_N})\.({_N})", re.ASCII)

_WREN_RE = re.compile(
    rf"({_N})\.({_N})\.({_N})"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?",
    re.ASCII,
)

_HERON_RE = re.compile(
    rf"(?:({_N})!)?({_N}(?:\.{_N}){{0,4}})(?:(a|b|rc)({_N})|\.(post|dev)({_N}))?",
    re.ASCII,
)
_HERON_RANK: dict[str | None, int] = {
    "dev": 0,
    "a": 1,
    "b": 2,
    "rc": 3,
    None: 4,
    "post": 5,
}

_CRANE_RE = re.compile(
    rf"(?:({_N}):)?([0-9][0-9A-Za-z.+~]*)(?:-([0-9A-Za-z.+~]+))?",
    re.ASCII,
)
_CRANE_LONG_DIGITS = re.compile(r"[0-9]{10}", re.ASCII)
_CRANE_RUNS = re.compile(r"([^0-9]*)([0-9]*)", re.ASCII)
_CRANE_END = ((0,), 0)
_CRANE_WEIGHT_MAP: dict[str, int] = {"~": -1, ".": 300, "+": 301}


def _parse_plain(text: str) -> tuple[int, int, int]:
    m = _PLAIN_RE.fullmatch(text)
    if not m:
        raise ValueError(f"not a plain version: {text!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _parse_wren(text: str) -> tuple:
    m = _WREN_RE.fullmatch(text)
    if not m:
        raise ValueError(f"not a wren version: {text!r}")
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    pre = m.group(4)
    if pre is None:
        return (core, 1, ())
    ids: list[tuple[int, int] | tuple[int, str]] = []
    for ident in pre.split("."):
        if ident.isdigit():
            if not _N_RE.fullmatch(ident):
                raise ValueError(f"not a wren version: {text!r}")
            # Spec Stage 2: numeric pre-release identifiers are newer than alphanumeric ones.
            ids.append((1, int(ident)))
        else:
            ids.append((0, ident))
    return (core, 0, tuple(ids))


def _parse_heron(text: str) -> tuple:
    m = _HERON_RE.fullmatch(text)
    if not m:
        raise ValueError(f"not a heron version: {text!r}")
    epoch, release, pre, pre_n, other, other_n = m.groups()
    nums = [int(n) for n in release.split(".")]
    while nums and nums[-1] == 0:
        nums.pop()
    if pre is not None:
        kind, n = pre, pre_n
    else:
        kind, n = other, other_n
    return (int(epoch) if epoch is not None else 0, tuple(nums), _HERON_RANK[kind], int(n) if n is not None else 0)


def _crane_part(part: str) -> tuple:
    wmap = _CRANE_WEIGHT_MAP
    runs = []
    for non_digits, digits in _CRANE_RUNS.findall(part):
        if not non_digits and not digits:
            continue
        nd_key = tuple(wmap.get(c, ord(c)) for c in non_digits) + (0,)
        d_key = int(digits) if digits else 0
        runs.append((nd_key, d_key))
    runs.append(_CRANE_END)
    return tuple(runs)


def _parse_crane(text: str) -> tuple:
    m = _CRANE_RE.fullmatch(text)
    if not m or _CRANE_LONG_DIGITS.search(text):
        raise ValueError(f"not a crane version: {text!r}")
    epoch, upstream, revision = m.groups()
    return (
        int(epoch) if epoch is not None else 0,
        _crane_part(upstream),
        _crane_part(revision if revision is not None else "0"),
    )


_PARSERS = {
    "plain": _parse_plain,
    "wren": _parse_wren,
    "heron": _parse_heron,
    "crane": _parse_crane,
}


@functools.lru_cache(maxsize=65536)
def version_order(ecosystem: str, text: str) -> tuple:
    """Return strictly comparable total-order tuple for `text` in `ecosystem`.

    Raises ValueError if `ecosystem` is unknown or `text` violates the grammar
    or max length (64 ASCII characters).
    """
    parser = _PARSERS.get(ecosystem)
    if (
        parser is None
        or type(text) is not str
        or not text
        or len(text) > MAX_VERSION_LEN
        or not text.isascii()
    ):
        raise ValueError(f"not a {ecosystem!r} version: {text!r}")
    return parser(text)


def same_version(ecosystem: str, a: str, b: str) -> bool:
    """Return True iff `a` and `b` represent the same version in `ecosystem`."""
    return version_order(ecosystem, a) == version_order(ecosystem, b)
