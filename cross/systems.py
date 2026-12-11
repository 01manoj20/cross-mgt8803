"""Replay the 60 days for each system under test.

  desk_only      each desk checks its own limits (today's world)
  firm_rules     firm-level aggregation on structured data; every rule hit is an alert
  cross_no_docs  CROSS clustering, scoring and memory on structured data only
  cross          CROSS with document reading (links and warnings from memos, term sheets, news)

firm_rules -> cross_no_docs isolates what clustering and memory add (fewer alarms).
cross_no_docs -> cross isolates what reading documents adds (hidden links).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .aggregate import (build_atoms, compute_impacts, desk_checks, exposure_by_desk_group,
                        lens_conflict, lens_failure_impact, lens_liquidity, lens_single_point,
                        lens_speed, lens_wrong_way, stressed_groups)
from .config import FIRM_LIMITS, FIRM_NAME, FUND_NAME, MODEL, SPEED_Z
from .data import Firm, Link, Signal, structured_links, structured_signals
from .resolve import Resolver
from .score import build_clusters
from .triage import Memory, claude_triage, rules_triage


@dataclass
class SystemRun:
    name: str
    alerts: list[dict] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)        # watch / dismiss decisions
    series: dict = field(default_factory=dict)           # label -> {day: loss if it fails}
    daily_top: list[dict] = field(default_factory=list)  # day -> top clusters (for the report)
    usage: dict = field(default_factory=dict)


def _book_names(firm: Firm, up_to_day: int) -> list[str]:
    """Names in the books up to a day (no look-ahead)."""
    names = {FIRM_NAME, FUND_NAME}
    for d in range(up_to_day + 1):
        for r in firm.positions[d]:
            for k in ("counterparty", "issuer", "reference"):
                if r.get(k):
                    names.add(r[k])
    return sorted(names)


def run_desk_only(firm: Firm) -> SystemRun:
    run = SystemRun("desk_only")
    for d in range(firm.n_days):
        for h in desk_checks(d, firm):
            if h.severity >= 1.0:
                run.alerts.append({"day": d, "gid": h.gid, "label": h.gid, "members": h.members or [h.gid],
                                   "patterns": [h.pattern], "lenses": [h.lens], "score": round(h.severity, 2),
                                   "headline": h.detail, "kind": "", "desks": h.desks, "source": "desk"})
    return run


def run_firm(firm: Firm, name: str, policy: str, doc_links: dict | None = None,
             triage_mode: str = "rules", model: str = MODEL, log=print) -> SystemRun:
    run = SystemRun(name)
    parent_names = sorted({r["parent_name"] for r in firm.entity_master
                           if r["parent_name"] != r["name"]})
    master_names = [r["name"] for r in firm.entity_master]
    base_links, base_signals = structured_links(firm), structured_signals(firm)
    docs_by_day = defaultdict(list)
    for doc in firm.documents:
        docs_by_day[doc.day].append(doc)
    series: dict[str, dict[int, float]] = defaultdict(dict)
    memory = Memory()
    prev_scores: dict[str, float] = {}
    usage: dict = {}

    links: list[Link] = list(base_links)
    doc_signals: list[Signal] = []
    for d in range(firm.n_days):
        if doc_links is not None:
            for doc in docs_by_day.get(d, []):
                l, s = doc_links.get(doc.id, ([], []))
                links += l
                doc_signals += s
        signals = [s for s in base_signals if s.day <= d] + doc_signals
        resolver = Resolver(_book_names(firm, d) + master_names, parent_names, links)
        atoms = build_atoms(firm.positions[d], resolver, links)
        impacts, wrong_way, _ = compute_impacts(atoms, resolver, links)
        floor = 0.05 * FIRM_LIMITS["single_failure_impact_usd"]
        for g, gi in impacts.items():
            if gi.firm_impact >= floor or g in series:
                series[g][d] = gi.firm_impact
        sponsored = any(l.relation == "sponsor_of" for l in links)
        stressed = stressed_groups(signals, resolver)
        nav = firm.fund_flows[d]["nav_usd"]

        today = exposure_by_desk_group(atoms, resolver)
        past_cache: dict[int, dict] = {}

        def past(day: int) -> dict:
            if day not in past_cache:
                past_cache[day] = exposure_by_desk_group(
                    build_atoms(firm.positions[day], resolver, links), resolver)
            return past_cache[day]

        hits = (lens_failure_impact(impacts, sponsored) + lens_single_point(impacts, nav)
                + lens_wrong_way(wrong_way) + lens_liquidity(d, firm, atoms, resolver, stressed, sponsored)
                + lens_conflict(d, signals, resolver, today, past)
                + lens_speed(series, d, SPEED_Z))

        if policy == "rules":
            for h in hits:
                if h.severity >= 1.0:
                    run.alerts.append({"day": d, "gid": h.gid, "label": resolver.label(h.gid),
                                       "members": resolver.members(h.gid),
                                       "patterns": [h.pattern] if h.pattern else [],
                                       "lenses": [h.lens], "score": round(h.severity, 2),
                                       "headline": f"{resolver.label(h.gid)}: {h.detail}", "kind": "",
                                       "desks": h.desks, "source": "rules"})
            continue

        evidence = defaultdict(list)
        for l in links:
            if l.source.startswith("D"):
                txt = f"{l.source} (day {l.day}): {l.subject} {l.relation} {l.object}"
                if l.evidence:
                    txt += f' ("{l.evidence}")'
                evidence[resolver.group_of(l.subject)].append(txt)
                evidence[resolver.group_of(l.object)].append(txt)
        clusters = build_clusters(hits, impacts, resolver, stressed, evidence)
        if triage_mode == "rules":
            decisions = rules_triage(d, clusters, memory)
        else:
            decisions = claude_triage(d, firm.dates[d], clusters, memory, prev_scores,
                                      mode=triage_mode, model=model, log=log, usage=usage)
        prev_scores = {c.gid: c.score for c in clusters}
        run.daily_top.append({"day": d, "clusters": [
            {"label": c.label, "score": c.score, "patterns": c.patterns, "desks": c.desks}
            for c in clusters[:5]]})
        for dec in decisions:
            row = dec.to_dict()
            (run.alerts if dec.decision == "alert" else run.log).append(row)

    # keep the series of the groups that matter, by label
    final_resolver = resolver
    for g, s in series.items():
        if max(s.values()) >= 0.3 * FIRM_LIMITS["single_failure_impact_usd"]:
            run.series[final_resolver.label(g) if g[2:] in final_resolver._parent else g] = s
    run.usage = usage
    return run
