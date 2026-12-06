"""MeSH descriptor tree: term -> ancestor terms, from NLM's annual mtrees file.

Each line of the file is "Term;TreeNumber" (one line per tree position). A term's ancestors are
the terms at every dot-prefix of its tree numbers: "Carcinoma, Ductal" at C04.557.470.200.165
has ancestors C04.557.470.200, C04.557.470, C04.557 and C04. This covers every descriptor, unlike
the trial-derived fallback in labels.py, which only knows ancestors for terms that appear alone
on some trial (~57% of listed terms).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

DEFAULT_TREE = Path(__file__).resolve().parent.parent / "external" / "mesh" / "mtrees2025.bin"


def load_ancestors(path: Path = DEFAULT_TREE) -> dict[str, set[str]]:
    term_of: dict[str, str] = {}
    numbers_of: defaultdict[str, set[str]] = defaultdict(set)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        term, _, number = line.strip().partition(";")
        if term and number:
            term_of[number] = term
            numbers_of[term].add(number)
    out: dict[str, set[str]] = {}
    for term, numbers in numbers_of.items():
        ancestors: set[str] = set()
        for number in numbers:
            parts = number.split(".")
            ancestors.update(term_of[p] for i in range(1, len(parts))
                             if (p := ".".join(parts[:i])) in term_of)
        out[term] = ancestors - {term}
    return out
