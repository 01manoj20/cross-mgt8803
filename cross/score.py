"""Group lens hits into clusters (one per company group) and score them.

score = worst structural severity
        x breadth   (more desks involved -> higher)
        x signals   (a high-severity warning on the group -> higher)
        x patterns  (several patterns on one group -> higher)
        x novelty   (a fast move today -> higher)

Speed on its own never makes a cluster: it only amplifies a structural finding.
The multipliers rank clusters; only a breached limit (severity >= 1) can become an alert.
That is the main way CROSS raises fewer alarms than a rules monitor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .aggregate import GroupImpact, Hit
from .config import BRIEF_TOP_K, SPEED_Z


@dataclass
class Cluster:
    gid: str
    label: str
    members: list[str]
    hits: list[Hit]
    desks: list[str]
    patterns: list[int]
    tags: list[str]
    score: float
    impact: GroupImpact | None = None
    signals: list = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    speed_z: float = 0.0
    max_severity: float = 0.0


TAG_PATTERN = {"step_in": 6, "conflict": 7, "wrong_way": 3, "liquidity": 4}


def build_clusters(hits: list[Hit], impacts: dict[str, GroupImpact], resolver, stressed: dict,
                   evidence: dict[str, list[str]]) -> list[Cluster]:
    by_g: dict[str, list[Hit]] = {}
    for h in hits:
        by_g.setdefault(h.gid, []).append(h)
    clusters = []
    for g, hs in by_g.items():
        structural = [h for h in hs if h.lens != "speed"]
        if not structural:
            continue
        sev = max(h.severity for h in structural)
        desks = sorted({d for h in hs for d in h.desks} |
                       (impacts[g].desks if g in impacts else set()))
        tags = sorted({t for h in hs for t in h.tags})
        patterns = sorted({h.pattern for h in structural if h.pattern} |
                          {TAG_PATTERN[t] for t in tags if t in TAG_PATTERN})
        speed = [h for h in hs if h.lens == "speed"]
        z = max((abs(h.value) for h in speed), default=0.0)
        sigs = stressed.get(g, [])
        score = (sev
                 * (1 + 0.25 * (len(desks) - 1))
                 * (1.25 if any(s.severity == "high" for s in sigs) else 1.0)
                 * (1 + 0.15 * (len(patterns) - 1))
                 * (1.3 if z >= SPEED_Z else 1.0))
        clusters.append(Cluster(g, resolver.label(g), resolver.members(g), hs, desks, patterns,
                                tags, round(score, 3), impacts.get(g), sigs,
                                evidence.get(g, [])[-3:], z, sev))
    clusters.sort(key=lambda c: -c.score)
    return clusters


def top_k(clusters: list[Cluster], k: int = BRIEF_TOP_K) -> list[Cluster]:
    return clusters[:k]
