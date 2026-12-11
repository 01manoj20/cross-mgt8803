"""Score each system against the scenario's answer key."""

from __future__ import annotations

from .resolve import norm


class TruthMap:
    """Maps any name an alert or the LLM uses to the true entity / group (scoring only)."""

    def __init__(self, truth: dict):
        self.truth = truth
        self.entity_of: dict[str, str] = {}
        self.group_of_id: dict[str, str] = {}
        for eid, e in truth["entities"].items():
            self.entity_of[norm(e["name"])] = eid
            self.group_of_id[eid] = e["group"]
        for gid, gname in truth["groups"].items():
            self.entity_of[norm(gname)] = gid
            self.group_of_id[gid] = gid
        for alias, target in truth["aliases"].items():
            self.entity_of.setdefault(norm(alias), target)

    def id_of(self, name: str) -> str | None:
        k = norm(name)
        if k in self.entity_of:
            return self.entity_of[k]
        toks = set(k.split())
        cands = {v for kk, v in self.entity_of.items() if toks and toks <= set(kk.split())}
        groups = {self.group_of_id[c] for c in cands}
        if len(cands) == 1:
            return cands.pop()
        if len(groups) == 1 and cands:
            return groups.pop()
        return None

    def group(self, name: str) -> str | None:
        i = self.id_of(name)
        return self.group_of_id.get(i) if i else None

    def groups(self, names) -> set[str]:
        return {g for g in (self.group(n) for n in names) if g}

    def entities(self, names) -> set[str]:
        return {i for i in (self.id_of(n) for n in names) if i and i in self.truth["entities"]}


def evaluate_run(run, truth: dict) -> dict:
    tm = TruthMap(truth)
    inc = truth["incident_day"]
    relevant = set(truth["incident_groups"]) | {"G_FUND"}
    negatives = {g for n in truth["negatives"] for g in n["groups"]}
    before = [a for a in run.alerts if a["day"] < inc]
    rows = []
    for a in before:
        gs = tm.groups(a["members"] + [a["label"]])
        rows.append((a, gs))
    true_alerts = [a for a, gs in rows if gs & relevant]
    neg_alerts = [a for a, gs in rows if gs & negatives and not gs & relevant]
    first = min((a["day"] for a in true_alerts), default=None)

    findings = {}
    for f in truth["findings"]:
        hit = None
        for a, gs in rows:
            if a["day"] < f["window_start"] or not gs & set(f["groups"]):
                continue
            if f["pattern"] not in a["patterns"]:
                continue
            if "requires_desks" in f and not set(f["requires_desks"]) <= set(a["desks"]):
                continue
            if "requires_lens" in f and f["requires_lens"] not in a["lenses"]:
                continue
            if "min_entities" in f:
                ents = {e for e in tm.entities(a["members"]) if tm.group_of_id[e] in f["groups"]}
                if len(ents) < f["min_entities"]:
                    continue
            hit = a["day"] if hit is None else min(hit, a["day"])
        findings[f["id"]] = hit
    delays = {f["id"]: findings[f["id"]] - f["window_start"] for f in truth["findings"]
              if findings[f["id"]] is not None}

    return {
        "system": run.name,
        "alerts_sent": len(before),
        "alert_days": len({a["day"] for a in before}),
        "distinct_issues": len({a["gid"] for a in before}),
        "true_alerts": len(true_alerts),
        "precision": round(len(true_alerts) / len(before), 2) if before else None,
        "lookalike_alerts": len(neg_alerts),
        "first_warning_day": first,
        "lead_days": (inc - first) if first is not None else None,
        "findings": findings,
        "findings_caught": sum(v is not None for v in findings.values()),
        # days between the information existing and the alert (0 = same day)
        "findings_delay": delays,
        "mean_delay_days": round(sum(delays.values()) / len(delays), 1) if delays else None,
    }


def evaluate_extraction(doc_links: dict, truth: dict) -> dict:
    """Precision / recall of what was read from documents, against the answer key."""
    tm = TruthMap(truth)
    role_tp = role_fp = role_fn = 0
    grp_tp = grp_fp = 0
    mem_found, mem_gold = set(), set()
    sig_tp = sig_fp = sig_fn = 0
    errors = []
    special = {"BANK": "BANK", "FUND": "FUND"}
    for doc_id, (links, signals) in doc_links.items():
        gold = truth["doc_gold"].get(doc_id, {"links": [], "signals": []})
        gold_roles = {(s, r, o) for s, r, o in gold["links"] if r != "same_group_as"}
        pred_roles = set()
        for l in links:
            if l.relation == "same_group_as":
                ga, gb = tm.group(l.subject), tm.group(l.object)
                if ga and ga == gb:
                    grp_tp += 1
                    mem_found |= {(doc_id, e) for e in tm.entities([l.subject, l.object])}
                else:
                    grp_fp += 1
                    errors.append(f"{doc_id}: wrong group link {l.subject} ~ {l.object}")
            else:
                s, o = tm.id_of(l.subject), tm.id_of(l.object)
                pred_roles.add((special.get(s, s), l.relation, special.get(o, o)))
        role_tp += len(pred_roles & gold_roles)
        role_fp += len(pred_roles - gold_roles)
        role_fn += len(gold_roles - pred_roles)
        for t in sorted(pred_roles - gold_roles, key=str):
            errors.append(f"{doc_id}: extra link {t}")
        for t in sorted(gold_roles - pred_roles):
            errors.append(f"{doc_id}: missed link {t}")
        for s, r, o in gold["links"]:
            if r == "same_group_as":
                mem_gold |= {(doc_id, e) for e in (s, o) if e in truth["entities"]}
        gold_sig = {(tm.group_of_id.get(e, e), t) for e, t, _ in gold["signals"]}
        pred_sig = {(tm.group(s.entity), s.signal_type) for s in signals}
        sig_tp += len(pred_sig & gold_sig)
        sig_fp += len(pred_sig - gold_sig)
        sig_fn += len(gold_sig - pred_sig)
        for t in sorted(gold_sig - pred_sig, key=str):
            errors.append(f"{doc_id}: missed signal {t}")

    def pr(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        return {"precision": round(p, 2) if p is not None else None,
                "recall": round(r, 2) if r is not None else None}

    mem_tp = len(mem_found & mem_gold)
    return {
        "role_links": pr(role_tp, role_fp, role_fn),
        "group_links": {"precision": round(grp_tp / (grp_tp + grp_fp), 2) if grp_tp + grp_fp else None,
                        "membership_recall": round(mem_tp / len(mem_gold), 2) if mem_gold else None},
        "signals": pr(sig_tp, sig_fp, sig_fn),
        "notes": errors[:40],
    }
