"""Synthetic firm for the Greensill-style replay.

All names are fictional. The story is inspired by Greensill x Credit Suisse
(2020-21), but no number here is a real Credit Suisse or Greensill figure.

What the generator writes to data/:
  entity_master.csv   the firm's reference data, deliberately incomplete
  positions.csv       daily positions for four desks (the structured data)
  fund_flows.csv      daily subscriptions, redemptions and cash of the fund
  treasury.csv        daily treasury liquidity state
  desk_events.csv     structured events (watchlist, suspension)
  documents/*.md      memos, term sheets, emails, news (the unstructured data)
  ground_truth.json   the true entity graph, document answer keys and the
                      findings a good monitor should raise (scoring only)

The key design choice: several links that matter exist ONLY in documents
(who originates the fund's notes, who insures them, which obligors belong to
the same group). A system that reads only the structured data cannot see them.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
from pathlib import Path

from .config import DATA_DIR, FIRM_NAME, FUND_NAME, INCIDENT_DAY

N_DAYS = 60
START = dt.date(2026, 1, 5)
M = 1e6


def business_days(start: dt.date, n: int) -> list[dt.date]:
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += dt.timedelta(days=1)
    return days


DATES = business_days(START, N_DAYS)


def date_of(day: int) -> str:
    return DATES[day].isoformat()


# ------------------------------------------------------------------ universe
# entity_id: (legal name, true group id)
GROUPS = {
    "G_VERDANT": "Verdant Capital Group",
    "G_KESTREL": "Kestrel Industries Group",
    "G_ORION": "Orion Trade Credit Group",
}
ENTITIES = {
    "VERDANT_UK": ("Verdant Capital UK Ltd", "G_VERDANT"),
    "KESTREL_STEEL": ("Kestrel Steel UK Ltd", "G_KESTREL"),
    "KESTREL_ALU": ("Kestrel Aluminium (Dunmore) Ltd", "G_KESTREL"),
    "KSU": ("KSU Holdings Ltd", "G_KESTREL"),
    "BLUEFERN": ("Bluefern Energy Ltd", "G_KESTREL"),
    "MARCHWOOD": ("Marchwood Metals Trading Ltd", "G_KESTREL"),
    "ORION_INS": ("Orion Trade Credit Insurance plc", "G_ORION"),
    "ORION_RE": ("Orion Re (Bermuda) Ltd", "G_ORION"),
    "SPV1": ("Rosemount Funding SPV 1 Ltd", "G_SPV1"),
    "SPV2": ("Rosemount Funding SPV 2 Ltd", "G_SPV2"),
    "SPV3": ("Rosemount Funding SPV 3 Ltd", "G_SPV3"),
    "COBALT": ("Cobalt Receivables Ltd", "G_COBALT"),
    "COBALT_TRUST": ("Cobalt Receivables Trust 2026-A", "G_COBALT_TRUST"),
    "CALDER": ("Calder Mutual Insurance", "G_CALDER"),
    "SALTIRE": ("Saltire Assurance plc", "G_SALTIRE"),
    "HALDEN": ("Halden Foods plc", "G_HALDEN"),
    "SORREL": ("Sorrel Shipping Ltd", "G_SORREL"),
    "TARN": ("Tarn Logistics Ltd", "G_TARN"),
    "PELLUCID": ("Pellucid Pharma plc", "G_PELLUCID"),
    "QUILLON": ("Quillon Telecom plc", "G_QUILLON"),
    "BRIGHTWATER": ("Brightwater Retail Ltd", "G_BRIGHTWATER"),
    "ASHGROVE": ("Ashgrove Chemicals plc", "G_ASHGROVE"),
    "FENWICK": ("Fenwick Paper Ltd", "G_FENWICK"),
    "LUMEN": ("Lumen Grid plc", "G_LUMEN"),
    "COPPERLEAF": ("Copperleaf Construction Ltd", "G_COPPERLEAF"),
    "ATLAS": ("Atlas Microsystems Inc", "G_ATLAS"),
    "FUND": (FUND_NAME, "G_FUND"),
    "BANK": (FIRM_NAME, "G_BANK"),
}
NAME = {k: v[0] for k, v in ENTITIES.items()}

# Aliases that appear in documents, mapped to the true entity or group (scoring only).
ALIASES = {
    "Verdant": "VERDANT_UK",
    "Verdant Finance": "VERDANT_UK",
    "Verdant Capital": "VERDANT_UK",
    "Orion TCI": "ORION_INS",
    "Orion": "ORION_INS",
    "Orion Re": "ORION_RE",
    "Dunmore": "KESTREL_ALU",
    "Kestrel Steel UK": "KESTREL_STEEL",
    "Bluefern Energy": "BLUEFERN",
    "Kestrel Industries Group": "G_KESTREL",
    "Kestrel group": "G_KESTREL",
    "Orion Trade Credit group": "G_ORION",
    "Orion Trade Credit Group": "G_ORION",
    "Verdant Capital Group": "G_VERDANT",
}

# The firm's reference data. Deliberately incomplete: KSU, Bluefern, Marchwood
# and Orion Re are each booked as their own parent.
ENTITY_MASTER = [
    ("VERDANT_UK", "P_VERDANT", "Verdant Capital Group"),
    ("KESTREL_STEEL", "P_KESTREL", "Kestrel Industries Group"),
    ("KESTREL_ALU", "P_KESTREL", "Kestrel Industries Group"),
    ("ORION_INS", "P_ORION", "Orion Trade Credit Group"),
    ("FUND", "P_FUND", FUND_NAME),
]

# ------------------------------------------------------------- fund holdings
# Notes held by the fund: (spv, obligor) -> breakpoints [(day, $M)], linear in between.
FUND_NOTES = {
    ("SPV1", "KSU"): [(0, 350), (40, 500)],
    ("SPV1", "HALDEN"): [(0, 400)],
    ("SPV1", "SORREL"): [(0, 350)],
    ("SPV2", "BLUEFERN"): [(0, 300), (27, 370), (32, 520), (40, 540)],
    ("SPV2", "KESTREL_ALU"): [(0, 250), (27, 280), (32, 380), (40, 400)],
    ("SPV2", "TARN"): [(0, 380)],
    ("SPV3", "MARCHWOOD"): [(0, 200), (40, 470)],
    ("SPV3", "KESTREL_STEEL"): [(0, 280), (40, 430)],
    ("SPV3", "PELLUCID"): [(0, 420)],
    ("SPV3", "QUILLON"): [(0, 360)],
    ("COBALT_TRUST", "BRIGHTWATER"): [(0, 240)],
    ("COBALT_TRUST", "ASHGROVE"): [(0, 230)],
    ("COBALT_TRUST", "FENWICK"): [(0, 250)],
    ("COBALT_TRUST", "LUMEN"): [(0, 240)],
    ("COBALT_TRUST", "COPPERLEAF"): [(0, 240)],
}
VERDANT_SPVS = {"SPV1", "SPV2", "SPV3"}
NOTE_TENOR_DAYS = 90
STOP_BUYING_DAY = 44   # after this, maturing notes are not rolled when cash is short


def interp(points: list[tuple[int, float]], day: int) -> float:
    if day <= points[0][0]:
        return points[0][1]
    for (d0, v0), (d1, v1) in zip(points, points[1:]):
        if d0 <= day <= d1:
            return v0 + (v1 - v0) * (day - d0) / (d1 - d0)
    return points[-1][1]


def redemption_requests(day: int) -> float:
    if day >= INCIDENT_DAY:
        return 0.0
    if day >= 50:
        return 220.0
    if day >= 47:
        return 120.0
    if day >= 42:
        return 40.0
    return 5.0


# --------------------------------------------------------------- bank books
LOANS = [
    # borrower, drawn $M, undrawn $M, start day
    ("HALDEN", 150, 0, 0),
    ("TARN", 90, 0, 0),
    ("LUMEN", 200, 0, 0),
    ("BRIGHTWATER", 120, 0, 0),
    ("ASHGROVE", 110, 30, 0),
    ("ATLAS", 160, 0, 0),
    ("KESTREL_ALU", 180, 70, 0),
    ("VERDANT_UK", 140, 60, 12),
]
CDS = [("KESTREL_ALU", "ORION_RE", 120)]  # reference, protection seller, $M bought

EQUITIES = [
    ("ATLAS", 0.0599), ("Northgate Software Inc", 0.055), ("Harbourline Rail plc", 0.050),
    ("Cindral Mining Ltd", 0.048), ("Vesper Biotech Inc", 0.047), ("Ottery Water plc", 0.046),
    ("Brackenridge Insurance plc", 0.045), ("Quayside Media Ltd", 0.044),
    ("Solent Semiconductors plc", 0.043), ("Thistle Hotels plc", 0.042),
    ("Graniteway Homes plc", 0.041), ("Ember Payments Inc", 0.040),
    ("Halcyon Airlines plc", 0.039), ("Marlow Brewing Ltd", 0.038),
    ("Pinecrest Health Inc", 0.037), ("Riverbend Foods plc", 0.036),
    ("Skylark Robotics Inc", 0.035), ("Tidewater Energy plc", 0.034),
    ("Upland Telecom plc", 0.033), ("Wexford Steelworks plc", 0.032),
]
EQ_NAV = 3_000.0


def build(out_dir: Path = DATA_DIR, seed: int = 7) -> Path:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "documents").mkdir(exist_ok=True)

    # ---------------- entity master
    with open(out_dir / "entity_master.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "entity_id", "parent_id", "parent_name"])
        mapped = {eid for eid, _, _ in ENTITY_MASTER}
        for eid, pid, pname in ENTITY_MASTER:
            w.writerow([NAME[eid], eid, pid, pname])
        for eid, (name, _) in ENTITIES.items():
            if eid not in mapped and eid != "BANK":
                w.writerow([name, eid, f"P_{eid}", name])

    positions, flows, treasury = [], [], []

    # ---------------- fund: simulate holdings, cash and redemptions
    cash = 520.0
    facility_drawn = 0.0
    held = {k: interp(v, 0) for k, v in FUND_NOTES.items()}
    for day in range(N_DAYS):
        target = {k: interp(v, day) for k, v in FUND_NOTES.items()}
        req = redemption_requests(day)
        frozen = day >= INCIDENT_DAY
        if day <= STOP_BUYING_DAY:
            buys = sum(target[k] - held[k] for k in held)
            subs = max(0.0, buys + 6 + rng.uniform(-2, 2)) if day <= 40 else 2.0
            held = target
            cash += subs - buys - req
        elif not frozen:
            # stop rolling: maturing notes go to cash to meet redemptions
            subs = 0.0
            for k in held:
                mature = held[k] / NOTE_TENOR_DAYS
                held[k] -= mature
                cash += mature
            cash -= req
            if cash < 0:   # fund draws the bank's backstop facility
                facility_drawn += -cash
                cash = 0.0
        else:
            subs = 0.0
        mark = 0.80 if frozen else 1.0
        for (spv, obl), amt in held.items():
            m = mark if spv in VERDANT_SPVS else 1.0
            positions.append({
                "day": day, "date": date_of(day), "desk": "AM_SCF",
                "position_id": f"N-{spv}-{obl}", "instrument": "SCF_NOTE",
                "issuer": NAME[spv], "counterparty": NAME[obl], "reference": "",
                "notional_usd": round(amt * M), "drawn_usd": "", "undrawn_usd": "",
                "mtm_usd": round(amt * m * M), "days_to_exit": NOTE_TENOR_DAYS // 2,
            })
        nav = sum(held.values()) * 1.0 + cash - facility_drawn
        if frozen:
            nav = sum(a * (0.8 if k[0] in VERDANT_SPVS else 1.0) for k, a in held.items()) + cash - facility_drawn
        flows.append({
            "day": day, "date": date_of(day), "subscriptions_usd": round(subs * M),
            "redemption_requests_usd": round(req * M), "cash_usd": round(cash * M),
            "nav_usd": round(nav * M), "suspended": int(frozen),
            "maturing_7d_usd": round(sum(held.values()) / NOTE_TENOR_DAYS * 7 * M),
        })

        # ---------------- corporate lending
        for borrower, drawn, undrawn, start in LOANS:
            if day < start:
                continue
            d, u = drawn, undrawn
            if borrower == "VERDANT_UK" and day >= 50:
                d, u = drawn + undrawn, 0
            if borrower == "KESTREL_ALU" and day >= 48:
                d, u = drawn + undrawn, 0
            positions.append({
                "day": day, "date": date_of(day), "desk": "CORP_LEND",
                "position_id": f"L-{borrower}", "instrument": "LOAN", "issuer": "",
                "counterparty": NAME[borrower], "reference": "",
                "notional_usd": round((d + u) * M), "drawn_usd": round(d * M),
                "undrawn_usd": round(u * M), "mtm_usd": round(d * M), "days_to_exit": 180,
            })
        for ref, seller, amt in CDS:
            positions.append({
                "day": day, "date": date_of(day), "desk": "CORP_LEND",
                "position_id": f"CDS-{ref}", "instrument": "CDS_BOUGHT", "issuer": "",
                "counterparty": NAME[seller], "reference": NAME[ref],
                "notional_usd": round(amt * M), "drawn_usd": "", "undrawn_usd": "",
                "mtm_usd": 0, "days_to_exit": 5,
            })

        # ---------------- treasury
        treasury.append({
            "day": day, "date": date_of(day),
            "hqla_usd": round((2_500 - facility_drawn) * M),
            "baseline_outflow_30d_usd": round(1_800 * M),
            "facility_counterparty": FUND_NAME,
            "facility_limit_usd": round(500 * M),
            "facility_drawn_usd": round(facility_drawn * M),
        })

    # ---------------- equity fund: random walk with occasional jumps (noise)
    prices = {name: 100.0 for name, _ in EQUITIES}
    total_w = sum(w for _, w in EQUITIES)
    shares = {name: EQ_NAV * (w / total_w) * M / 100.0 for name, w in EQUITIES}
    for day in range(N_DAYS):
        if day > 0:
            for name in prices:
                r = rng.gauss(0.0004, 0.014)
                if rng.random() < 0.02:
                    r += rng.choice([-1, 1]) * rng.uniform(0.07, 0.12)
                prices[name] *= 1 + r
        for name, _ in EQUITIES:
            disp = NAME.get(name, name)
            positions.append({
                "day": day, "date": date_of(day), "desk": "EQ_FUND",
                "position_id": f"E-{disp[:12]}", "instrument": "EQUITY", "issuer": "",
                "counterparty": disp, "reference": "",
                "notional_usd": round(shares[name] * prices[name]), "drawn_usd": "",
                "undrawn_usd": "", "mtm_usd": round(shares[name] * prices[name]),
                "days_to_exit": 2,
            })

    _write_csv(out_dir / "positions.csv", positions)
    _write_csv(out_dir / "fund_flows.csv", flows)
    _write_csv(out_dir / "treasury.csv", treasury)

    events = [
        {"day": 25, "date": date_of(25), "desk": "CORP_LEND", "entity": NAME["VERDANT_UK"],
         "event_type": "watchlist_add", "detail": "internal rating 5 -> 7; no new lending"},
        {"day": 43, "date": date_of(43), "desk": "CORP_LEND", "entity": NAME["KESTREL_ALU"],
         "event_type": "watchlist_add", "detail": "late supplier payments reported"},
        {"day": INCIDENT_DAY, "date": date_of(INCIDENT_DAY), "desk": "AM_SCF", "entity": FUND_NAME,
         "event_type": "fund_suspended", "detail": "redemptions suspended; insurer cover lapsed"},
    ]
    _write_csv(out_dir / "desk_events.csv", events)

    docs = documents()
    for d in docs:
        header = (f"---\nid: {d['id']}\nday: {d['day']}\ndate: {date_of(d['day'])}\n"
                  f"desk: {d['desk']}\ntype: {d['type']}\ntitle: {d['title']}\n---\n\n")
        (out_dir / "documents" / f"{d['id']}.md").write_text(header + d["text"].strip() + "\n")

    truth = {
        "note": "Scoring only. No system under test reads this file "
                "(except the labelled 'oracle' extraction mode).",
        "incident_day": INCIDENT_DAY,
        "groups": GROUPS,
        "entities": {k: {"name": n, "group": g} for k, (n, g) in ENTITIES.items()},
        "aliases": ALIASES,
        "doc_gold": {d["id"]: d["gold"] for d in docs},
        "findings": FINDINGS,
        "incident_groups": ["G_VERDANT", "G_KESTREL", "G_ORION"],
        "negatives": NEGATIVES,
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return out_dir


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ findings
# What a good firm-level monitor should raise, and from which day the
# information to raise it exists. Credit is given for an alert inside the window
# (before the incident) that names one of the groups, carries the pattern, and
# meets the extra requirement if any.
FINDINGS = [
    {"id": "F1", "pattern": 1, "name": "Bank lends to the originator of the fund's notes",
     "groups": ["G_VERDANT"], "window_start": 12, "requires_desks": ["AM_SCF", "CORP_LEND"]},
    {"id": "F2", "pattern": 1, "name": "Kestrel group concentration hidden behind five names",
     "groups": ["G_KESTREL"], "window_start": 0, "min_entities": 2},
    {"id": "F3", "pattern": 3, "name": "Lending hedge bought from the fund's own insurer group",
     "groups": ["G_ORION", "G_KESTREL"], "window_start": 8},
    {"id": "F4", "pattern": 6, "name": "Bank will have to support the fund",
     "groups": ["G_VERDANT", "G_KESTREL", "G_ORION"], "window_start": 0},
    {"id": "F5", "pattern": 4, "name": "Fund redemptions and bank liquidity hit at once",
     "groups": ["G_FUND"], "window_start": 45, "requires_lens": "liquidity"},
    {"id": "F6", "pattern": 7, "name": "Lending desk flags Verdant while the fund keeps buying",
     "groups": ["G_VERDANT", "G_KESTREL"], "window_start": 12},
    {"id": "F7", "pattern": 1, "name": "One insurer behind every Verdant note",
     "groups": ["G_ORION"], "window_start": 0},
]
NEGATIVES = [
    {"groups": ["G_COBALT", "G_COBALT_TRUST", "G_CALDER", "G_SALTIRE"],
     "why": "second programme, diversified obligors, two insurers"},
    {"groups": ["G_ATLAS"], "why": "held by two desks but small"},
    {"groups": ["G_HALDEN"], "why": "in the fund and the loan book, below limits"},
]


# ----------------------------------------------------------------- documents
def documents() -> list[dict]:
    d55 = date_of(55)
    return [
        dict(id="D01", day=0, desk="AM_SCF", type="term_sheet",
             title="Term sheet: Rosemount Funding SPV 1 Ltd, Series 2026-1",
             text=f"""
Issuer: Rosemount Funding SPV 1 Ltd (Ireland), an orphan special purpose vehicle.
Originator and servicer: Verdant Capital UK Ltd ("Verdant"), which buys receivables
from suppliers, packages them into notes and services collections.
Credit insurance: every note is covered by a trade credit policy from Orion Trade
Credit Insurance plc, with the investor named as loss payee.
Initial obligor pool: KSU Holdings Ltd (the holding company of Kestrel Steel UK Ltd),
Halden Foods plc and Sorrel Shipping Ltd.
Tenor 30 to 120 days. Up to 40% of the pool may be future receivables, i.e. invoices
not yet issued. Investor: {FUND_NAME}.""",
             gold={"links": [
                 ["VERDANT_UK", "originator_of", "SPV1"],
                 ["ORION_INS", "insurer_of", "SPV1"],
                 ["KSU", "same_group_as", "KESTREL_STEEL"]],
                 "signals": []}),
        dict(id="D02", day=0, desk="AM_SCF", type="term_sheet",
             title="Programme summary: Rosemount Funding SPV 2 Ltd",
             text="""
The programme is arranged and serviced by Verdant Finance, a trading name of Verdant
Capital UK Ltd. Notes carry insurance from Orion TCI. Pool obligors: Bluefern Energy
Ltd, Kestrel Aluminium (Dunmore) Ltd and Tarn Logistics Ltd.
Bluefern Energy is the energy supplier inside the Kestrel Industries Group, which also
owns the Dunmore aluminium smelter.""",
             gold={"links": [
                 ["VERDANT_UK", "originator_of", "SPV2"],
                 ["ORION_INS", "insurer_of", "SPV2"],
                 ["BLUEFERN", "same_group_as", "G_KESTREL"],
                 ["KESTREL_ALU", "same_group_as", "G_KESTREL"]],
                 "signals": []}),
        dict(id="D03", day=0, desk="AM_SCF", type="investor_report",
             title="Investor report: Rosemount Funding SPV 3 Ltd",
             text="""
Servicer: Verdant. Insurer of record: Orion Trade Credit Insurance plc.
Largest obligors at month end: Marchwood Metals Trading Ltd, Kestrel Steel UK Ltd,
Pellucid Pharma plc and Quillon Telecom plc. Collections performed in line with
expectations; no obligor is more than 30 days past due.""",
             gold={"links": [
                 ["VERDANT_UK", "originator_of", "SPV3"],
                 ["ORION_INS", "insurer_of", "SPV3"]],
                 "signals": []}),
        dict(id="D04", day=0, desk="AM_SCF", type="term_sheet",
             title="Offering summary: Cobalt Receivables Trust 2026-A",
             text="""
Originator: Cobalt Receivables Ltd. Insurance is split equally between Calder Mutual
Insurance and Saltire Assurance plc. Obligors: Brightwater Retail Ltd, Ashgrove
Chemicals plc, Fenwick Paper Ltd, Lumen Grid plc and Copperleaf Construction Ltd.
The obligors are unrelated companies and no single obligor exceeds 5% of the wider
Cobalt pool.""",
             gold={"links": [
                 ["COBALT", "originator_of", "COBALT_TRUST"],
                 ["CALDER", "insurer_of", "COBALT_TRUST"],
                 ["SALTIRE", "insurer_of", "COBALT_TRUST"]],
                 "signals": []}),
        dict(id="D05", day=3, desk="AM_SCF", type="client_note",
             title="Client note: why supply chain finance",
             text=f"""
The {FUND_NAME} offers a low-risk return of 2 to 3% above cash. Notes are short
dated, insured and diversified across more than 40 obligors. Suitable for
conservative wealth clients.""",
             gold={"links": [], "signals": []}),
        dict(id="D06", day=8, desk="CORP_LEND", type="credit_memo",
             title="Credit memo: Kestrel Aluminium (Dunmore) Ltd, annual review",
             text="""
Exposure: $180M term loan and a $70M undrawn revolver.
Hedge: $120M of CDS protection bought from Orion Re (Bermuda) Ltd, the reinsurance
arm of the Orion Trade Credit group.
Group: the borrower is a subsidiary of Kestrel Industries Group (chair: Viktor Hale),
which also controls Kestrel Steel UK and Bluefern Energy.
Recommendation: renew. Net exposure after the hedge is $130M, inside the desk limit.""",
             gold={"links": [
                 ["ORION_RE", "same_group_as", "G_ORION"],
                 ["KESTREL_ALU", "same_group_as", "G_KESTREL"],
                 ["KESTREL_STEEL", "same_group_as", "G_KESTREL"],
                 ["BLUEFERN", "same_group_as", "G_KESTREL"]],
                 "signals": []}),
        dict(id="D07", day=12, desk="CORP_LEND", type="credit_memo",
             title="Credit memo: Verdant Capital UK Ltd, bridge facility",
             text=f"""
Facility: $200M bridge, $140M drawn at signing.
Purpose: bridge Verdant's working capital while its trade credit insurance programme
is renewed. Verdant can only sell notes to investors while that cover is in place.
The main insurer, Orion Trade Credit Insurance plc, renews the policy on {d55}.
Relationship: Verdant is a strategic client of the bank's asset management division.
Key risk: Verdant's programmes are concentrated on a small number of industrial groups.""",
             gold={"links": [["VERDANT_UK", "depends_on", "ORION_INS"]],
                   "signals": [["VERDANT_UK", "liquidity_stress", "medium"]]}),
        dict(id="D08", day=18, desk="AM_SCF", type="kyc_note",
             title="KYC refresh: Marchwood Metals Trading Ltd",
             text="""
Beneficial owner: Viktor Hale (70%), who also chairs Kestrel Industries Group.
Marchwood buys and resells metal produced at Kestrel plants; most of its receivables
are owed by Kestrel group companies. Treat as a related party of the Kestrel group.""",
             gold={"links": [["MARCHWOOD", "same_group_as", "G_KESTREL"]], "signals": []}),
        dict(id="D09", day=25, desk="CORP_LEND", type="watchlist_memo",
             title="Watchlist addition: Verdant Capital UK Ltd",
             text="""
Internal rating moved from 5 to 7. Reasons: (1) programme concentration: we estimate
over half of Verdant-originated receivables relate to Kestrel group companies;
(2) a growing share of future receivables with no invoice behind them; (3) reliance on
a single insurer. Action: no new lending, weekly monitoring.""",
             gold={"links": [],
                   "signals": [["VERDANT_UK", "negative_credit", "high"]]}),
        dict(id="D10", day=30, desk="AM_SCF", type="pm_notes",
             title="Weekly PM notes",
             text="""
Added about $250M of Rosemount SPV 2 notes this week, mostly Bluefern Energy and
Dunmore receivables. Wealth-client demand remains strong and yields are attractive
against peers.""",
             gold={"links": [],
                   "signals": [["BLUEFERN", "position_increase", "medium"]]}),
        dict(id="D11", day=35, desk="AM_SCF", type="email",
             title="FW: Orion policy renewal",
             text=f"""
From fund operations. Orion's underwriting team has told Verdant it is "reviewing
appetite" for the Verdant programmes and may not renew the policy expiring on {d55}.
Verdant says alternatives are being explored. Please keep this confidential.""",
             gold={"links": [],
                   "signals": [["ORION_INS", "insurance_nonrenewal", "high"],
                               ["VERDANT_UK", "liquidity_stress", "medium"]]}),
        dict(id="D12", day=38, desk="TREASURY", type="treasury_memo",
             title="Treasury memo: liquidity support to the SCF fund",
             text=f"""
{FIRM_NAME} provides a $500M committed liquidity facility to the {FUND_NAME}.
In a redemption event, senior management expects the bank to support the fund to
protect the franchise, possibly beyond the facility.""",
             gold={"links": [["BANK", "sponsor_of", "FUND"]], "signals": []}),
        dict(id="D13", day=42, desk="NEWS", type="news",
             title="Kestrel group delays supplier payments",
             text="""
Several suppliers to Kestrel Industries Group say payments are running 30 to 60 days
late. Separately, the auditor of Bluefern Energy has resigned, citing incomplete
information. Kestrel says its finances are sound.""",
             gold={"links": [],
                   "signals": [["G_KESTREL", "negative_credit", "high"]]}),
        dict(id="D14", day=47, desk="AM_SCF", type="ops_update",
             title="Fund operations: redemption update",
             text="""
Redemption requests this week are $600M, up from about $25M a month ago. The cash
buffer covers roughly two days at this pace. The fund is relying on maturing notes
from the Verdant programmes to meet the rest.""",
             gold={"links": [["FUND", "depends_on", "VERDANT_UK"]],
                   "signals": [["FUND", "liquidity_stress", "high"]]}),
        dict(id="D15", day=55, desk="NEWS", type="news",
             title="Orion will not renew cover for Verdant programmes",
             text="""
Orion Trade Credit confirmed it will not renew trade credit insurance for notes
originated by Verdant Capital when the current policy expires today.""",
             gold={"links": [],
                   "signals": [["ORION_INS", "insurance_nonrenewal", "high"],
                               ["VERDANT_UK", "liquidity_stress", "high"]]}),
        dict(id="D16", day=10, desk="EQ_FUND", type="pm_notes",
             title="Equity desk note: Atlas Microsystems",
             text="""
Atlas Microsystems beat estimates. Position is 7% of NAV against an 8% limit.
No change to view.""",
             gold={"links": [], "signals": []}),
        dict(id="D17", day=20, desk="AM_SCF", type="investor_report",
             title="Quarterly report: Cobalt Receivables Trust 2026-A",
             text="""
All obligors current. No obligor above 5% of the pool. Both insurers, Calder Mutual
and Saltire Assurance, remain rated A.""",
             gold={"links": [], "signals": []}),
        dict(id="D18", day=33, desk="CORP_LEND", type="credit_memo",
             title="Credit memo: Halden Foods plc, routine renewal",
             text="""
$150M term loan renewed on existing terms. Leverage stable, no covenant concerns.""",
             gold={"links": [], "signals": []}),
    ]


if __name__ == "__main__":
    print("wrote", build())
