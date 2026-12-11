"""Load the firm's data: the structured books and the documents."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR, FIRM_NAME


@dataclass
class Document:
    id: str
    day: int
    date: str
    desk: str
    type: str
    title: str
    text: str


@dataclass
class Link:
    subject: str
    relation: str          # same_group_as | originator_of | insurer_of | sponsor_of | depends_on
    object: str
    source: str            # document id, "entity_master" or "booking"
    day: int
    evidence: str = ""


@dataclass
class Signal:
    entity: str
    signal_type: str       # negative_credit | insurance_nonrenewal | liquidity_stress | position_increase
    severity: str          # low | medium | high
    source: str
    day: int
    desk: str = ""
    evidence: str = ""


@dataclass
class Firm:
    positions: dict[int, list[dict]]
    fund_flows: dict[int, dict]
    treasury: dict[int, dict]
    entity_master: list[dict]
    desk_events: list[dict]
    documents: list[Document]
    n_days: int
    dates: list[str] = field(default_factory=list)


def _num(v: str) -> float:
    return float(v) if v not in ("", None) else 0.0


def load(data_dir: Path = DATA_DIR) -> Firm:
    positions: dict[int, list[dict]] = {}
    for r in csv.DictReader(open(data_dir / "positions.csv")):
        for k in ("notional_usd", "drawn_usd", "undrawn_usd", "mtm_usd", "days_to_exit"):
            r[k] = _num(r[k])
        r["day"] = int(r["day"])
        positions.setdefault(r["day"], []).append(r)

    def by_day(name: str) -> dict[int, dict]:
        out = {}
        for r in csv.DictReader(open(data_dir / name)):
            row = {k: (_num(v) if k.endswith("_usd") else v) for k, v in r.items()}
            row["day"] = int(r["day"])
            out[row["day"]] = row
        return out

    flows = by_day("fund_flows.csv")
    treasury = by_day("treasury.csv")
    master = list(csv.DictReader(open(data_dir / "entity_master.csv")))
    events = [dict(r, day=int(r["day"])) for r in csv.DictReader(open(data_dir / "desk_events.csv"))]

    docs = []
    for p in sorted((data_dir / "documents").glob("*.md")):
        raw = p.read_text()
        _, head, body = raw.split("---", 2)
        meta = dict(line.split(": ", 1) for line in head.strip().splitlines())
        docs.append(Document(id=meta["id"], day=int(meta["day"]), date=meta["date"],
                             desk=meta["desk"], type=meta["type"], title=meta["title"],
                             text=body.strip()))
    docs.sort(key=lambda d: (d.day, d.id))
    n_days = max(positions) + 1
    dates = [flows[d]["date"] for d in range(n_days)]
    return Firm(positions, flows, treasury, master, events, docs, n_days, dates)


def load_truth(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "ground_truth.json").read_text())


def structured_links(firm: Firm) -> list[Link]:
    """What the firm already knows without reading any document."""
    links = []
    for r in firm.entity_master:
        if r["parent_name"] and r["parent_name"] != r["name"]:
            links.append(Link(r["name"], "same_group_as", r["parent_name"], "entity_master", 0))
    # The treasury facility is a booked contract: the bank backs its own fund.
    t0 = firm.treasury[0]
    links.append(Link(FIRM_NAME, "sponsor_of", t0["facility_counterparty"], "booking", 0))
    return links


def structured_signals(firm: Firm) -> list[Signal]:
    out = []
    for e in firm.desk_events:
        if e["event_type"] == "watchlist_add":
            out.append(Signal(e["entity"], "negative_credit", "high", f"event:{e['desk']}",
                              e["day"], desk=e["desk"], evidence=e["detail"]))
    return out
