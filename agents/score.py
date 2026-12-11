"""Score the master agent's answers against the answer key.

A finding counts as caught on the first cycle, between the day its evidence first
exists and the incident day, where an answer has a risk that
  - names a company in one of the finding's corporate groups (any of its names),
  - tags the finding's pattern (strict) -- the loose score ignores the pattern,
  - cites at least one entry id that exists and was written on or after that day
    (so an older, broader answer cannot claim a finding whose evidence came later),
  - names the desks the finding needs, where the answer key lists them.
A false alarm is a risk whose companies resolve only to look-alike groups.
"""

from __future__ import annotations

import re


def _resolver(truth: dict):
    names: list[tuple[str, str]] = []
    for e in truth["entities"].values():
        names.append((e["name"].lower(), e["group"]))
        first = e["name"].split()[0]
        if len(first) >= 5 and first not in ("Rosemount", "Larkspur", "Cobalt"):
            names.append((first.lower(), e["group"]))
    for alias, ref in truth["aliases"].items():
        g = ref if ref.startswith("G_") else truth["entities"][ref]["group"]
        names.append((alias.lower(), g))
    for g, n in truth["groups"].items():
        names.append((n.lower(), g))
    names += [("rosemount funding spv 1", "G_SPV1"), ("rosemount funding spv 2", "G_SPV2"),
              ("rosemount funding spv 3", "G_SPV3"), ("cobalt", "G_COBALT"), ("fund", "G_FUND"),
              ("larkspur bank", "G_BANK")]

    def groups(texts: list[str]) -> set[str]:
        out = set()
        for t in texts:
            low = t.lower()
            for n, g in names:
                if re.search(r"\b" + re.escape(n) + r"\b", low):
                    out.add(g)
        return out
    return groups


def score(cycles: list[dict], truth: dict, entry_day: dict[str, int] | None = None) -> dict:
    groups_of = _resolver(truth)
    incident = truth["incident_day"]
    negatives = set().union(*[set(n["groups"]) for n in truth["negatives"]])
    findings = []
    for f in truth["findings"]:
        strict = loose = None
        for c in cycles:
            if c["day"] < f["window_start"] or c["day"] >= incident or not c.get("answer"):
                continue
            for r in c["answer"]["risks"]:
                ev = r.get("evidence_valid") or []
                if entry_day is not None:
                    ev = [x for x in ev if entry_day.get(x, -1) >= f["window_start"]]
                if not ev:
                    continue
                if not set(f.get("requires_desks", [])) <= set(r.get("desks", [])):
                    continue
                if groups_of(r["companies"] + [r["title"]]) & set(f["groups"]):
                    loose = loose or c
                    if f["pattern"] in r["patterns"]:
                        strict = strict or c
            if strict:
                break
        findings.append({
            "id": f["id"], "name": f["name"], "pattern": f["pattern"], "window_start": f["window_start"],
            "caught": bool(strict), "caught_day": strict["day"] if strict else None,
            "caught_time": strict["time"] if strict else None,
            "delay_days": strict["day"] - f["window_start"] if strict else None,
            "caught_loose": bool(loose), "loose_day": loose["day"] if loose else None,
        })
    false_alarms, fa_cycles = set(), 0
    for c in cycles:
        if not c.get("answer"):
            continue
        hit = False
        for r in c["answer"]["risks"]:
            g = groups_of(r["companies"]) - {"G_BANK", "G_FUND"}
            if g and g <= negatives:
                false_alarms.add(r["title"])
                hit = True
        fa_cycles += hit
    asked = [c for c in cycles if c.get("answer")]
    return {
        "findings": findings,
        "caught": sum(f["caught"] for f in findings),
        "caught_loose": sum(f["caught_loose"] for f in findings),
        "total": len(findings),
        "false_alarm_titles": sorted(false_alarms),
        "false_alarm_cycles": fa_cycles,
        "cycles_with_answer": len(asked),
        "cycles_risk_seen": sum(c["answer"]["risk_seen"] for c in asked),
    }
