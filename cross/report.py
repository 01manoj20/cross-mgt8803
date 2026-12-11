"""Write the run's results: results.json, alerts.csv and report.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .aggregate import PATTERN_NAMES
from .config import FIRM_LIMITS, INCIDENT_DAY

SYSTEM_INFO = {
    "desk_only": "Desk limits only (today)",
    "firm_rules": "Firm-level rules, structured data",
    "cross_no_docs": "CROSS without documents",
    "cross": "CROSS (reads documents)",
}


def _day(firm, d):
    return "missed" if d is None else f"day {d} ({firm.dates[d]})"


def write(out_dir: Path, firm, truth, runs, evals, meta: dict, extraction_eval: dict | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"meta": meta, "evaluation": evals, "extraction": extraction_eval,
               "series_usd": {r.name: r.series for r in runs if r.series}}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))

    with open(out_dir / "alerts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "day", "date", "kind", "score", "patterns", "desks", "label", "headline",
                    "narrative", "action", "owner", "evidence", "source"])
        for r in runs:
            for a in r.alerts:
                w.writerow([r.name, a["day"], firm.dates[a["day"]], a.get("kind", ""), a["score"],
                            " ".join(map(str, a["patterns"])), " ".join(a["desks"]), a["label"],
                            a["headline"], a.get("narrative", ""), a.get("action", ""),
                            a.get("owner", ""), " | ".join(a.get("evidence", []) or []),
                            a.get("source", "")])

    L = []
    L.append("# CROSS demo: Greensill-style replay\n")
    L.append(f"Run `{meta['run']}` · document reading: **{meta['extract_label']}** · "
             f"triage: **{meta['triage_label']}** · {firm.n_days} business days "
             f"({firm.dates[0]} to {firm.dates[-1]}) · incident (fund suspended): day {INCIDENT_DAY} "
             f"({firm.dates[INCIDENT_DAY]})\n")
    if meta["extract"] == "oracle":
        L.append("> **Offline mode.** Links and warnings from documents come from the scenario's "
                 "hand-written answer key, not from an LLM. This shows what CROSS does with perfect "
                 "reading (an upper bound). Run with `--extract claude` and an API key to measure "
                 "the real LLM.\n")
    L.append("All names are fictional. The story is modelled on Greensill × Credit Suisse (2020–21); "
             "no figure is a real Credit Suisse or Greensill number.\n")

    L.append("## Headline\n")
    L.append("| System | Findings caught (of 7) | Days from information to alert (avg) | "
             "Alerts sent (days with an alert) | Share of alerts about the real problem | "
             "Alerts on look-alikes | First warning about the real problem |")
    L.append("|---|---|---|---|---|---|---|")
    for e in evals:
        prec = "n/a" if e["precision"] is None else f"{e['precision']:.0%}"
        delay = "n/a" if e["mean_delay_days"] is None else f"{e['mean_delay_days']}"
        L.append(f"| {SYSTEM_INFO[e['system']]} | {e['findings_caught']} | {delay} | "
                 f"{e['alerts_sent']} ({e['alert_days']}) | {prec} | {e['lookalike_alerts']} | "
                 f"{_day(firm, e['first_warning_day']).replace('missed', 'none')} |")
    L.append("\nAlerts are counted before the incident day. A rules monitor repeats an alert every "
             "day a rule stays breached; CROSS remembers open alerts and only re-alerts when a "
             "cluster grows 30% or gains a new pattern.\n")

    L.append("## Findings\n")
    L.append("| # | Pattern | Finding | Information exists from | " +
             " | ".join(SYSTEM_INFO[e["system"]] for e in evals) + " |")
    L.append("|---|---|---|---|" + "---|" * len(evals))
    for f in truth["findings"]:
        cells = [_day(firm, e["findings"][f["id"]]) for e in evals]
        L.append(f"| {f['id']} | {f['pattern']} {PATTERN_NAMES[f['pattern']]} | {f['name']} | "
                 f"day {f['window_start']} | " + " | ".join(cells) + " |")

    cross = next(r for r in runs if r.name == "cross")
    L.append("\n## What CROSS sent, day by day\n")
    L.append("| Day | Date | Type | Patterns | Desks | Alert |")
    L.append("|---|---|---|---|---|---|")
    for a in cross.alerts:
        pats = ", ".join(str(p) for p in a["patterns"])
        text = a["headline"].replace("|", "/")
        if a.get("action"):
            text += f" **Action:** {a['action']}".replace("|", "/")
        L.append(f"| {a['day']} | {firm.dates[a['day']]} | {a.get('kind', '')} | {pats} | "
                 f"{', '.join(a['desks'])} | {text} |")
    watch = [w for w in cross.log if w["day"] < INCIDENT_DAY]
    if watch:
        L.append("\nKept on watch or dismissed (not sent to a person): " + "; ".join(
            f"day {w['day']} {w['label']} ({w['decision']})" for w in watch[:15]) + ".\n")

    if extraction_eval:
        L.append("## Document reading accuracy (against the answer key)\n")
        L.append("| What | Precision | Recall |")
        L.append("|---|---|---|")
        ex = extraction_eval
        L.append(f"| Role links (originator, insurer, sponsor, depends on) | "
                 f"{ex['role_links']['precision']} | {ex['role_links']['recall']} |")
        L.append(f"| Group links (same group / alias) | {ex['group_links']['precision']} | "
                 f"{ex['group_links']['membership_recall']} |")
        L.append(f"| Warnings (signals) | {ex['signals']['precision']} | {ex['signals']['recall']} |")
        if ex["notes"]:
            L.append("\nDifferences from the answer key:\n")
            L += [f"- {n}" for n in ex["notes"]]
        L.append("")

    if cross.series:
        L.append("## Loss to the bank if each group fails (CROSS view, $M)\n")
        days = [0, 8, 12, 25, 35, 42, 47, 55]
        top = sorted(cross.series.items(), key=lambda kv: -max(kv[1].values()))[:6]
        L.append("| Group | " + " | ".join(f"day {d}" for d in days) + " |")
        L.append("|---|" + "---|" * len(days))
        for label, s in top:
            L.append(f"| {label} | " + " | ".join(
                f"{s[d] / 1e6:,.0f}" if d in s else "" for d in days) + " |")
        L.append(f"\nFirm limit: ${FIRM_LIMITS['single_failure_impact_usd'] / 1e6:,.0f}M.\n")

    L.append("## Assumptions and limits\n")
    L.append("- Synthetic data. We wrote the scenario and the answer key, so this is an illustration "
             "of the method, not evidence that it works on real books.")
    L.append("- Loss weights, the 25% step-in share and all limits are assumptions in `cross/config.py`.")
    L.append("- One incident and seven findings is a small test. The look-alikes (a second, "
             "diversified programme; a name held by two desks; a name in the fund and the loan book) "
             "check that CROSS does not alert on everything.")
    L.append("- The replay steps once per business day; the deck's design runs every 30 minutes.")
    if meta.get("usage"):
        L.append(f"- LLM usage this run: {json.dumps(meta['usage'])}")
    path = out_dir / "report.md"
    path.write_text("\n".join(L) + "\n")
    return path
