"""Entity resolution: turn many names into one group per real-world company group.

Inputs are the names in the books plus 'same_group_as' links, which come from the
entity master (structured) and, for CROSS, from documents (LLM extraction).
Union-find merges them; a name the books don't know is matched by exact normalised
form, then by a unique token-subset match, then by close spelling.
"""

from __future__ import annotations

import difflib
import re

from .data import Link

LEGAL_WORDS = {"ltd", "limited", "plc", "inc", "gmbh", "llc", "sa", "ag", "the", "co", "company"}


def norm(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower())
    return " ".join(t for t in s.split() if t not in LEGAL_WORDS)


class Resolver:
    def __init__(self, book_names: list[str], parent_names: list[str], links: list[Link]):
        self._parent: dict[str, str] = {}
        self._display: dict[str, str] = {}
        self._priority: dict[str, int] = {}
        self._known: list[str] = []
        for n in book_names:
            self._add(n, priority=1, known=True)
        for n in parent_names:
            self._add(n, priority=2, known=True)
        for link in links:
            if link.relation == "same_group_as":
                self.union(self.key(link.subject), self.key(link.object))

    # ----------------------------------------------------------- union-find
    def _add(self, name: str, priority: int = 0, known: bool = False) -> str:
        k = norm(name)
        if k not in self._parent:
            self._parent[k] = k
            self._display[k] = name
            self._priority[k] = priority
            if known:
                self._known.append(k)
        elif priority > self._priority[k]:
            self._priority[k] = priority
            self._display[k] = name
        return k

    def find(self, k: str) -> str:
        while self._parent[k] != k:
            self._parent[k] = self._parent[self._parent[k]]
            k = self._parent[k]
        return k

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # keep the root with the best label
        if (self._priority[rb], -len(self._display[rb])) > (self._priority[ra], -len(self._display[ra])):
            ra, rb = rb, ra
        self._parent[rb] = ra

    # ------------------------------------------------------------- matching
    def key(self, name: str) -> str:
        k = norm(name)
        if k in self._parent:
            return k
        toks = set(k.split())
        # A full legal name ("... Ltd") is a different company unless spelled the same;
        # only short names ("Verdant", "Dunmore") are matched by their words.
        has_legal_suffix = any(t in LEGAL_WORDS for t in re.sub(r"[^a-z0-9 ]", " ", name.lower()).split())
        if toks and not has_legal_suffix:
            cands = [c for c in self._known if toks <= set(c.split())]
            roots = {self.find(c) for c in cands}
            if len(roots) == 1:
                return cands[0]
        close = difflib.get_close_matches(k, self._known, n=1, cutoff=0.88)
        if close:
            return close[0]
        return self._add(name)

    # --------------------------------------------------------------- output
    def group_of(self, name: str) -> str:
        return "G:" + self.find(self.key(name))

    def label(self, gid: str) -> str:
        return self._display[gid[2:]]

    def members(self, gid: str) -> list[str]:
        root = gid[2:]
        return sorted(self._display[k] for k in self._parent if self.find(k) == root)
