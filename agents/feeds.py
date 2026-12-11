"""What each desk agent sees, 30 minutes at a time.

The synthetic firm is stored as end-of-day books plus dated documents. This module
turns it into a 30-minute clock: 16 cycles a business day (the cycle stamped 10:30
covers 10:00 to 10:30) and, for every cycle, the raw items that reached each desk.

Nothing here is written for the master agent. These are the inputs a desk agent
standardises into one knowledge.md entry.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

from cross.config import DESK_LIMITS, FUND_NAME
from cross.data import Firm

DESKS = ["AM_SCF", "CORP_LEND", "EQ_FUND", "TREASURY"]
DESK_NAMES = {
    "AM_SCF": "Supply-chain finance fund",
    "CORP_LEND": "Corporate lending",
    "EQ_FUND": "Equity fund",
    "TREASURY": "Treasury",
}
SLOTS = [f"{h:02d}:{m:02d}" for h in range(8, 17) for m in (0, 30)][1:-1]  # 08:30 .. 16:00
assert len(SLOTS) == 16

# When each desk's end-of-day books land in the feed (the books are daily snapshots).
BOOK_SLOT = {"CORP_LEND": "10:30", "AM_SCF": "11:00", "EQ_FUND": "15:30", "TREASURY": "16:00"}
FLOW_SLOT = "16:00"           # fund subscriptions and redemptions, end of day
EVENT_SLOT = "14:00"          # watchlist decisions, suspensions

# Materiality: what a desk agent counts as worth writing down.
MIN_CHANGE_USD = 25e6         # exposure moved this much since it was last reported
MIN_CHANGE_PCT = 0.10         # ... or this share of the last reported value
EQ_MOVE_PCT = 0.06            # one-day equity price move
NEAR_LIMIT = 0.80             # usage at which a limit is reported as "near"
REDEMPTION_NORMAL_USD = 10e6  # daily redemptions above this are reported
SUBSCRIPTION_SPIKE_USD = 50e6
HQLA_MOVE_PCT = 0.03

_STOP = {"The", "This", "That", "Several", "Separately", "Trade", "Credit", "Capital", "Group",
         "Insurance", "Industries", "Holdings", "Energy", "Ltd", "plc", "Inc", "From", "Please"}


@dataclass
class Item:
    """One raw thing that reached a desk in a 30-minute window."""
    kind: str        # opening | position | limit | flow | treasury | event | document
    text: str        # plain statement of the fact, with full names and amounts
    ref: str = ""    # document id or position id
    quote: str = ""  # for documents: the full text


@dataclass
class Cycle:
    index: int
    day: int
    date: str
    time: str
    items: dict[str, list[Item]] = field(default_factory=lambda: defaultdict(list))


def m(x: float) -> str:
    """$ in millions or billions, the one money format used in knowledge.md."""
    if abs(x) >= 1e9:
        return f"${x / 1e9:.2f}bn"
    return f"${x / 1e6:,.0f}M"


def _slot_for_doc(doc_id: str) -> str:
    h = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16)
    return SLOTS[1 + h % 12]  # 09:00 .. 14:30


def _exposure(r: dict) -> float:
    if r["instrument"] == "LOAN":
        return r["drawn_usd"] + r["undrawn_usd"]
    return r["notional_usd"] if r["instrument"] != "EQUITY" else r["mtm_usd"]


def _describe(r: dict) -> str:
    inst = r["instrument"]
    if inst == "SCF_NOTE":
        return f"{r['issuer']} notes, obligor {r['counterparty']}"
    if inst == "LOAN":
        return f"loan to {r['counterparty']}"
    if inst == "CDS_BOUGHT":
        return f"CDS protection on {r['reference']} bought from {r['counterparty']}"
    return f"{r['counterparty']} shares"


def _amount(r: dict) -> str:
    if r["instrument"] == "LOAN":
        return f"{m(r['drawn_usd'])} drawn, {m(r['undrawn_usd'])} undrawn"
    if r["instrument"] == "EQUITY":
        return f"{m(r['mtm_usd'])} market value"
    return m(r["notional_usd"])


def _limits(desk: str, day: int, firm: Firm) -> dict[str, tuple[float, float, str]]:
    """Each desk's own limit usage: key -> (value, limit, label). Mirrors cross.aggregate.desk_checks."""
    rows = [r for r in firm.positions[day] if r["desk"] == desk]
    out: dict[str, tuple[float, float, str]] = {}
    if desk == "AM_SCF":
        nav = firm.fund_flows[day]["nav_usd"]
        obl, iss = defaultdict(float), defaultdict(float)
        for r in rows:
            obl[r["counterparty"]] += r["notional_usd"]
            iss[r["issuer"]] += r["notional_usd"]
        lim = DESK_LIMITS["AM_SCF"]
        for k, v in obl.items():
            out[f"obligor:{k}"] = (v / nav, lim["single_obligor_pct_nav"], f"obligor {k}")
        for k, v in iss.items():
            out[f"issuer:{k}"] = (v / nav, lim["single_issuer_pct_nav"], f"issuer {k}")
    elif desk == "CORP_LEND":
        net = defaultdict(float)
        for r in rows:
            if r["instrument"] == "LOAN":
                net[r["counterparty"]] += r["drawn_usd"] + r["undrawn_usd"]
            elif r["instrument"] == "CDS_BOUGHT":
                net[r["reference"]] -= r["notional_usd"]
        lim = DESK_LIMITS["CORP_LEND"]["single_borrower_net_usd"]
        for k, v in net.items():
            out[f"borrower:{k}"] = (v, lim, f"net exposure to {k}")
    elif desk == "EQ_FUND":
        nav = sum(r["mtm_usd"] for r in rows)
        lim = DESK_LIMITS["EQ_FUND"]["single_stock_pct_nav"]
        for r in rows:
            out[f"stock:{r['counterparty']}"] = (r["mtm_usd"] / nav, lim, f"{r['counterparty']} weight")
    elif desk == "TREASURY":
        t = firm.treasury[day]
        outflow = t["baseline_outflow_30d_usd"] + 0.10 * (t["facility_limit_usd"] - t["facility_drawn_usd"])
        # LCR has a floor, not a cap: report usage as floor / value so that >= 1 means breach.
        lcr = t["hqla_usd"] / outflow
        out["lcr"] = (1 / lcr, 1 / DESK_LIMITS["TREASURY"]["lcr_min"], f"LCR {lcr:.2f} (floor 1.00)")
    return out


def _fmt_usage(key: str, v: float, lim: float, label: str) -> str:
    if key == "lcr":
        return label
    if key.startswith("borrower:"):
        return f"{label}: {m(v)} of {m(lim)} limit ({v / lim:.0%})"
    return f"{label}: {v:.1%} of NAV vs {lim:.0%} limit ({v / lim:.0%} used)"


def _status(v: float, lim: float) -> str:
    u = v / lim if lim else 0
    return "breach" if u > 1 else "near" if u >= NEAR_LIMIT else "ok"


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", text) if w not in _STOP}


def build_cycles(firm: Firm, n_days: int | None = None) -> list[Cycle]:
    n_days = n_days or firm.n_days
    cycles = [Cycle(d * len(SLOTS) + i, d, firm.dates[d], t) for d in range(n_days) for i, t in enumerate(SLOTS)]
    at = {(c.day, c.time): c for c in cycles}

    reported: dict[str, float] = {}       # position id -> exposure last written down
    limit_state: dict[tuple[str, str], str] = {}
    desk_text: dict[str, str] = defaultdict(str)   # what each desk has read so far (for the news screen)

    for d in range(n_days):
        rows = firm.positions[d]
        # ---------------------------------------------------------- books
        for desk in DESKS:
            c = at[(d, "08:30" if d == 0 else BOOK_SLOT[desk])]
            mine = [r for r in rows if r["desk"] == desk]
            if d == 0:
                for r in mine:
                    c.items[desk].append(Item("opening", f"{_describe(r)}: {_amount(r)}", r["position_id"]))
                    reported[r["position_id"]] = _exposure(r)
            else:
                prev = {r["position_id"]: r for r in firm.positions[d - 1] if r["desk"] == desk}
                for r in mine:
                    pid = r["position_id"]
                    if pid not in prev:
                        c.items[desk].append(Item("position", f"NEW {_describe(r)}: {_amount(r)}", pid))
                        reported[pid] = _exposure(r)
                        continue
                    if r["instrument"] == "EQUITY":
                        p0 = prev[pid]["mtm_usd"]
                        mv = (r["mtm_usd"] - p0) / p0 if p0 else 0
                        if abs(mv) >= EQ_MOVE_PCT:
                            c.items[desk].append(Item("position",
                                f"{r['counterparty']} shares moved {mv:+.1%} today, now {m(r['mtm_usd'])}", pid))
                        continue
                    old, new = reported.get(pid, 0.0), _exposure(r)
                    if abs(new - old) >= max(MIN_CHANGE_USD, MIN_CHANGE_PCT * abs(old)) or \
                            (r["instrument"] == "LOAN" and r["drawn_usd"] != prev[pid]["drawn_usd"]):
                        c.items[desk].append(Item("position",
                            f"{_describe(r)}: {_amount(r)} (was {m(old)} when last reported)", pid))
                        reported[pid] = new
                for pid in set(prev) - {r["position_id"] for r in mine}:
                    c.items[desk].append(Item("position", f"CLOSED {_describe(prev[pid])}", pid))
            # limits: report on day 0 for anything near, afterwards on a change of status
            for key, (v, lim, label) in _limits(desk, d, firm).items():
                st = _status(v, lim)
                if st != limit_state.get((desk, key), "ok"):
                    word = {"ok": "back within limit", "near": "near limit", "breach": "LIMIT BREACH"}[st]
                    c.items[desk].append(Item("limit", f"{word}: {_fmt_usage(key, v, lim, label)}", key))
                limit_state[(desk, key)] = st
            if d == 0 and desk == "AM_SCF":
                c.items[desk].append(Item("flow", f"fund NAV {m(firm.fund_flows[0]['nav_usd'])}, "
                                                  f"cash {m(firm.fund_flows[0]['cash_usd'])}"))
            if d == 0 and desk == "TREASURY":
                t = firm.treasury[0]
                c.items[desk].append(Item("treasury", f"committed liquidity facility to {t['facility_counterparty']}: "
                                                      f"{m(t['facility_limit_usd'])} limit, {m(t['facility_drawn_usd'])} drawn"))
                c.items[desk].append(Item("treasury", f"HQLA {m(t['hqla_usd'])}; 30-day baseline outflow "
                                                      f"{m(t['baseline_outflow_30d_usd'])}"))

        # ---------------------------------------------------------- fund flows (end of day)
        if d > 0:
            f, f0 = firm.fund_flows[d], firm.fund_flows[d - 1]
            c = at[(d, FLOW_SLOT)]
            bits = []
            if f["redemption_requests_usd"] > REDEMPTION_NORMAL_USD:
                bits.append(f"redemption requests {m(f['redemption_requests_usd'])} today")
            if f["subscriptions_usd"] > SUBSCRIPTION_SPIKE_USD:
                bits.append(f"subscriptions {m(f['subscriptions_usd'])} today")
            if f0["cash_usd"] and abs(f["cash_usd"] - f0["cash_usd"]) / f0["cash_usd"] >= 0.10:
                bits.append(f"cash {m(f0['cash_usd'])} -> {m(f['cash_usd'])}")
            if f["suspended"] == "1" and f0["suspended"] != "1":
                bits.append("FUND SUSPENDED")
            if bits:
                c.items["AM_SCF"].append(Item("flow", f"{FUND_NAME}: " + "; ".join(bits)
                                                      + f"; NAV {m(f['nav_usd'])}"))
            t, t0 = firm.treasury[d], firm.treasury[d - 1]
            bits = []
            if t["facility_drawn_usd"] != t0["facility_drawn_usd"]:
                bits.append(f"fund facility drawn {m(t0['facility_drawn_usd'])} -> {m(t['facility_drawn_usd'])} "
                            f"of {m(t['facility_limit_usd'])}")
            if t0["hqla_usd"] and abs(t["hqla_usd"] - t0["hqla_usd"]) / t0["hqla_usd"] >= HQLA_MOVE_PCT:
                bits.append(f"HQLA {m(t0['hqla_usd'])} -> {m(t['hqla_usd'])}")
            if bits:
                at[(d, FLOW_SLOT)].items["TREASURY"].append(Item("treasury", "; ".join(bits)))

        # ---------------------------------------------------------- desk events
        for e in firm.desk_events:
            if e["day"] == d and e["desk"] in DESKS:
                at[(d, EVENT_SLOT)].items[e["desk"]].append(
                    Item("event", f"{e['event_type'].replace('_', ' ')}: {e['entity']} ({e['detail']})"))

        # ---------------------------------------------------------- documents
        for desk in DESKS:
            desk_text[desk] += " " + " ".join(r[k] for r in rows if r["desk"] == desk
                                              for k in ("counterparty", "issuer", "reference") if r.get(k))
        for doc in [x for x in firm.documents if x.day == d]:
            c = at[(d, _slot_for_doc(doc.id))]
            text = " ".join(doc.text.split())
            if doc.desk in DESKS:
                targets = [doc.desk]
            else:  # news: each desk screens it against the names in its books and its own documents
                kw = _keywords(doc.title + " " + doc.text)
                targets = [k for k in DESKS if any(w in desk_text[k] for w in kw)]
            for desk in targets:
                c.items[desk].append(Item("document", f"{doc.type.replace('_', ' ')}: {doc.title}", doc.id, text))
                desk_text[desk] += " " + text
    return cycles
