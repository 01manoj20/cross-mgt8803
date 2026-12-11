"""Aggregation engine: plain code, no LLM.

1. build_atoms: every position becomes an exposure record with *roles*
   (borrower, obligor, originator, insurer, protection seller, ...).
2. compute_impacts: the "if X fails" view. For every group, add up across all
   desks what the firm loses if that group fails, in any role.
3. lenses: one function per risk pattern. Each returns Hits; severity 1.0 means
   "at the firm limit".
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from .config import (CDS_LGD, CONFLICT_MIN_INCREASE_USD, CONFLICT_WINDOW_DAYS, CONTAGION_WEIGHT,
                     DESK_LIMITS, FIRM_LIMITS, FUND_NAME, ROLE_WEIGHTS, RUN_MULTIPLIER, SPEED_WINDOW,
                     STEP_IN_WEIGHT, STRESS_SIGNAL_TYPES, UNDRAWN_CCF)
from .data import Link, Signal
from .resolve import Resolver

BANK_DESKS = {"CORP_LEND", "TREASURY"}
NOTE_TENOR_DAYS = 90
PATTERN_NAMES = {
    1: "Same counterparty", 2: "Same risk factor", 3: "Hedge becomes risk",
    4: "Liquidity at once", 5: "Crowded trade / wrong-way", 6: "Parent steps in",
    7: "Contradicting signals",
}


@dataclass
class Atom:
    desk: str
    position_id: str
    instrument: str
    book: str                                   # bank | client
    roles: list[tuple[str, str, float]]         # (role, entity name, share)
    notional: float
    drawn: float = 0.0
    undrawn: float = 0.0
    mtm: float = 0.0
    reference: str = ""

    def base(self, role: str) -> float:
        if role == "borrower":
            return self.drawn + UNDRAWN_CCF * self.undrawn
        if role == "equity_issuer":
            return self.mtm
        return self.notional


def build_atoms(rows: list[dict], resolver: Resolver, links: list[Link]) -> list[Atom]:
    # issuer group -> role -> {subject group: subject name}
    roles_by_issuer: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for l in links:
        if l.relation in ("originator_of", "insurer_of"):
            role = "originator" if l.relation == "originator_of" else "insurer"
            roles_by_issuer[resolver.group_of(l.object)][role][resolver.group_of(l.subject)] = l.subject

    atoms = []
    for r in rows:
        book = "bank" if r["desk"] in BANK_DESKS else "client"
        inst, cp = r["instrument"], r["counterparty"]
        if inst == "SCF_NOTE":
            roles = [("obligor", cp, 1.0), ("issuer", r["issuer"], 1.0)]
            for role, subjects in roles_by_issuer.get(resolver.group_of(r["issuer"]), {}).items():
                for name in subjects.values():
                    roles.append((role, name, 1.0 / len(subjects)))
        elif inst == "LOAN":
            roles = [("borrower", cp, 1.0)]
        elif inst == "CDS_BOUGHT":
            roles = [("protection_seller", cp, 1.0)]
        elif inst == "EQUITY":
            roles = [("equity_issuer", cp, 1.0)]
        else:
            continue
        atoms.append(Atom(r["desk"], r["position_id"], inst, book, roles, r["notional_usd"],
                          r["drawn_usd"], r["undrawn_usd"], r["mtm_usd"], r.get("reference", "")))
    return atoms


@dataclass
class GroupImpact:
    gid: str
    bank_loss: float = 0.0
    client_loss: float = 0.0
    frozen: float = 0.0
    hedge_offset: float = 0.0
    hedge_disallowed: float = 0.0
    contagion: float = 0.0
    desks: set = field(default_factory=set)
    contributions: list = field(default_factory=list)   # (desk, role, name, base, loss)

    @property
    def firm_impact(self) -> float:
        return self.bank_loss + STEP_IN_WEIGHT * self.client_loss


def compute_impacts(atoms: list[Atom], resolver: Resolver, links: list[Link]):
    impacts: dict[str, GroupImpact] = {}

    def imp(g: str) -> GroupImpact:
        if g not in impacts:
            impacts[g] = GroupImpact(g)
        return impacts[g]

    insured: dict[tuple[str, str], float] = defaultdict(float)   # (insurer group, obligor group)
    borrower_loss: dict[str, float] = defaultdict(float)
    for a in atoms:
        obligor_g = None
        for role, name, share in a.roles:
            g = resolver.group_of(name)
            loss_w, frozen_w = ROLE_WEIGHTS[role]
            base = a.base(role) * share
            loss = base * loss_w
            gi = imp(g)
            if a.book == "bank":
                gi.bank_loss += loss
            else:
                gi.client_loss += loss
            gi.frozen += base * frozen_w
            gi.desks.add(a.desk)
            gi.contributions.append((a.desk, role, name, base, loss))
            if role == "obligor":
                obligor_g = g
            if role == "borrower":
                borrower_loss[g] += loss
        if obligor_g:
            for role, name, share in a.roles:
                if role == "insurer":
                    insured[(resolver.group_of(name), obligor_g)] += a.notional * share

    # Hedges: a bought CDS offsets the reference group's loss, unless the seller
    # is exposed to the same group (wrong-way), in which case it won't pay.
    wrong_way = []
    for a in atoms:
        if a.instrument != "CDS_BOUGHT":
            continue
        seller = a.roles[0][1]
        g_ref, g_sel = resolver.group_of(a.reference), resolver.group_of(seller)
        offset = CDS_LGD * a.notional
        overlap = insured.get((g_sel, g_ref), 0.0)
        gi = imp(g_ref)
        gi.desks.add(a.desk)
        if g_sel == g_ref or overlap >= FIRM_LIMITS["wrong_way_insured_usd"]:
            gi.hedge_disallowed += offset
            wrong_way.append({"seller_gid": g_sel, "ref_gid": g_ref, "seller": seller,
                              "reference": a.reference, "notional": a.notional,
                              "insured_overlap": overlap, "desk": a.desk})
        else:
            gi.bank_loss -= offset
            gi.hedge_offset += offset

    # Contagion: if A depends on B, B's failure also hits what the bank lent to A.
    for l in links:
        if l.relation != "depends_on":
            continue
        g_a, g_b = resolver.group_of(l.subject), resolver.group_of(l.object)
        if g_a == g_b or borrower_loss.get(g_a, 0) <= 0:
            continue
        extra = CONTAGION_WEIGHT * borrower_loss[g_a]
        gi = imp(g_b)
        gi.contagion += extra
        gi.bank_loss += extra
        gi.desks.add("CORP_LEND")
    return impacts, wrong_way, insured


# ---------------------------------------------------------------- lenses
@dataclass
class Hit:
    lens: str
    gid: str
    pattern: int
    severity: float
    value: float
    limit: float
    detail: str
    desks: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    members: list = field(default_factory=list)

    def __post_init__(self):
        self.severity = min(self.severity, MAX_SEVERITY)


MAX_SEVERITY = 5.0


def _fmt(x: float) -> str:
    return f"${x / 1e6:,.0f}M"


def lens_failure_impact(impacts, sponsored: bool) -> list[Hit]:
    limit = FIRM_LIMITS["single_failure_impact_usd"]
    hits = []
    for g, gi in impacts.items():
        fi = gi.firm_impact
        if fi <= 0.3 * limit:
            continue
        tags = []
        if len(gi.desks) >= 2:
            tags.append("cross_desk")
        if sponsored and gi.client_loss > 0 and gi.bank_loss > 0 and \
                STEP_IN_WEIGHT * gi.client_loss >= 0.25 * fi:
            tags.append("step_in")
        detail = (f"loss if it fails {_fmt(fi)} vs limit {_fmt(limit)}: bank {_fmt(gi.bank_loss)}"
                  f" + {STEP_IN_WEIGHT:.0%} of fund losses {_fmt(gi.client_loss)}")
        if gi.hedge_disallowed:
            detail += f"; {_fmt(gi.hedge_disallowed)} of hedges not counted (wrong-way)"
        if gi.contagion:
            detail += f"; includes {_fmt(gi.contagion)} knock-on to borrowers that depend on it"
        hits.append(Hit("failure_impact", g, 1, fi / limit, fi, limit, detail,
                        sorted(gi.desks), tags))
    return hits


def lens_single_point(impacts, fund_nav: float) -> list[Hit]:
    limit = FIRM_LIMITS["single_point_frozen_pct_nav"]
    hits = []
    for g, gi in impacts.items():
        if gi.frozen <= 0 or fund_nav <= 0:
            continue
        pct = gi.frozen / fund_nav
        if pct <= 0.3 * limit:
            continue
        hits.append(Hit("single_point", g, 1, pct / limit, pct, limit,
                        f"{pct:.0%} of fund NAV ({_fmt(gi.frozen)}) freezes if it fails or "
                        f"walks away (limit {limit:.0%})", sorted(gi.desks)))
    return hits


def lens_wrong_way(wrong_way: list[dict]) -> list[Hit]:
    limit = FIRM_LIMITS["wrong_way_insured_usd"]
    return [Hit("wrong_way", w["seller_gid"], 3, max(1.0, w["insured_overlap"] / limit),
                w["insured_overlap"], limit,
                f"{w['desk']} hedged {w['reference']} with {_fmt(w['notional'])} of CDS from "
                f"{w['seller']}, whose group already insures {_fmt(w['insured_overlap'])} of the "
                f"same group's notes in the fund", [w["desk"], "AM_SCF"], ["wrong_way"])
            for w in wrong_way]


def stressed_groups(signals: list[Signal], resolver: Resolver) -> dict[str, list[Signal]]:
    out: dict[str, list[Signal]] = defaultdict(list)
    for s in signals:
        if s.signal_type in STRESS_SIGNAL_TYPES and s.severity in ("medium", "high"):
            out[resolver.group_of(s.entity)].append(s)
    return out


def lens_liquidity(day: int, firm, atoms: list[Atom], resolver: Resolver,
                   stressed: dict, sponsored: bool) -> list[Hit]:
    flow, tre = firm.fund_flows[day], firm.treasury[day]
    if flow["suspended"] == "1":
        return []
    req = flow["redemption_requests_usd"]
    recent = [firm.fund_flows[d]["redemption_requests_usd"] for d in range(max(0, day - 20), day)]
    avg = statistics.mean(recent) if recent else req
    fund_g = resolver.group_of(FUND_NAME)
    run = req >= 3 * avg or fund_g in stressed
    need = 5 * req * (RUN_MULTIPLIER if run else 1.0)
    maturing, blocked = 0.0, 0.0
    for a in atoms:
        if a.instrument != "SCF_NOTE":
            continue
        m = a.notional * 5 / NOTE_TENOR_DAYS
        if any(resolver.group_of(n) in stressed for role, n, _ in a.roles if role != "issuer"):
            blocked += m
        else:
            maturing += m
    fund_gap = max(0.0, need - flow["cash_usd"] - maturing)
    draws = sum(a.undrawn for a in atoms if a.instrument == "LOAN"
                and resolver.group_of(a.roles[0][1]) in stressed)
    bank_need = (fund_gap if sponsored else 0.0) + draws
    surplus = tre["hqla_usd"] - tre["baseline_outflow_30d_usd"]
    if bank_need <= 0.3 * surplus:
        return []
    detail = (f"5-day stressed need {_fmt(bank_need)} vs treasury surplus {_fmt(surplus)}: fund "
              f"redemptions {_fmt(need)} minus cash {_fmt(flow['cash_usd'])} and usable maturities "
              f"{_fmt(maturing)} ({_fmt(blocked)} blocked by stressed originator/insurer/obligor), "
              f"plus {_fmt(draws)} of undrawn lines to stressed borrowers")
    sev = bank_need / surplus if surplus > 0 else MAX_SEVERITY
    return [Hit("liquidity", fund_g, 4, sev, bank_need, surplus,
                detail, ["AM_SCF", "TREASURY", "CORP_LEND"], ["liquidity"])]


def exposure_by_desk_group(atoms: list[Atom], resolver: Resolver) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = defaultdict(float)
    for a in atoms:
        seen = set()
        for role, name, share in a.roles:
            if role in ("issuer", "protection_seller"):
                continue
            g = resolver.group_of(name)
            if (a.desk, g) in seen:
                continue
            seen.add((a.desk, g))
            out[(a.desk, g)] += a.base(role)
    return out


def lens_conflict(day: int, signals: list[Signal], resolver: Resolver, today: dict,
                  past_exposure) -> list[Hit]:
    """A desk flags a group as a worry while another desk keeps adding to it."""
    best: dict[str, Hit] = {}
    for s in signals:
        if s.signal_type not in STRESS_SIGNAL_TYPES or s.severity not in ("medium", "high"):
            continue
        if not (0 <= day - s.day <= CONFLICT_WINDOW_DAYS):
            continue
        g = resolver.group_of(s.entity)
        before = past_exposure(s.day)
        for (desk, gg), now in today.items():
            if gg != g or desk == s.desk:
                continue
            inc = now - before.get((desk, g), 0.0)
            if inc < CONFLICT_MIN_INCREASE_USD:
                continue
            sev = inc / CONFLICT_MIN_INCREASE_USD * (1.5 if s.severity == "high" else 1.0)
            hit = Hit("conflict", g, 7, min(sev, 3.0), inc, CONFLICT_MIN_INCREASE_USD,
                      f"{s.desk or s.source} flagged {s.entity} ({s.signal_type}, day {s.day}); "
                      f"since then {desk} added {_fmt(inc)} of exposure to the same group",
                      sorted({desk, s.desk or "NEWS"}), ["conflict"])
            if g not in best or hit.severity > best[g].severity:
                best[g] = hit
    return list(best.values())


def lens_speed(series: dict[str, dict[int, float]], day: int, z_min: float) -> list[Hit]:
    hits = []
    for g, s in series.items():
        if day not in s or day - 1 not in s:
            continue
        changes = [s[d] - s[d - 1] for d in range(max(1, day - SPEED_WINDOW), day)
                   if d in s and d - 1 in s]
        if len(changes) < 5:
            continue
        sd = max(statistics.pstdev(changes), 0.005 * abs(s[day - 1]), 0.25e6)
        z = (s[day] - s[day - 1] - statistics.mean(changes)) / sd
        if abs(z) >= z_min and abs(s[day] - s[day - 1]) >= 1e6:
            hits.append(Hit("speed", g, 0, abs(z) / z_min, z, z_min,
                            f"loss-if-fails moved {_fmt(s[day] - s[day - 1])} in a day (z={z:+.1f})"))
    return hits


# ------------------------------------------------------------ desk limits
def desk_checks(day: int, firm) -> list[Hit]:
    """Each desk's own limits, the way each desk sees itself."""
    rows = firm.positions[day]
    flow = firm.fund_flows[day]
    hits = []
    fund_rows = [r for r in rows if r["desk"] == "AM_SCF"]
    nav = flow["nav_usd"]
    lim = DESK_LIMITS["AM_SCF"]
    by_obl, by_iss = defaultdict(float), defaultdict(float)
    for r in fund_rows:
        by_obl[r["counterparty"]] += r["notional_usd"]
        by_iss[r["issuer"]] += r["notional_usd"]
    for name, v in by_obl.items():
        if v / nav > lim["single_obligor_pct_nav"]:
            hits.append(Hit("desk_limit", name, 1, v / nav / lim["single_obligor_pct_nav"], v / nav,
                            lim["single_obligor_pct_nav"], f"AM_SCF: {name} is {v / nav:.1%} of NAV",
                            ["AM_SCF"]))
    for name, v in by_iss.items():
        if v / nav > lim["single_issuer_pct_nav"]:
            hits.append(Hit("desk_limit", name, 1, v / nav / lim["single_issuer_pct_nav"], v / nav,
                            lim["single_issuer_pct_nav"], f"AM_SCF: {name} is {v / nav:.1%} of NAV",
                            ["AM_SCF"]))
    if flow["suspended"] != "1":
        recent = sum(firm.fund_flows[d]["redemption_requests_usd"] for d in range(max(0, day - 4), day + 1))
        avail = flow["cash_usd"] + flow["maturing_7d_usd"]
        if recent > avail:
            hits.append(Hit("desk_limit", FUND_NAME, 4, recent / avail, recent, avail,
                            f"AM_SCF: 5-day redemptions {_fmt(recent)} exceed cash + 7-day maturities "
                            f"{_fmt(avail)}", ["AM_SCF"]))
    else:
        hits.append(Hit("desk_limit", FUND_NAME, 4, 2.0, 0, 0, "AM_SCF: fund suspended", ["AM_SCF"]))

    lim = DESK_LIMITS["CORP_LEND"]
    net = defaultdict(float)
    for r in rows:
        if r["desk"] != "CORP_LEND":
            continue
        if r["instrument"] == "LOAN":
            net[r["counterparty"]] += r["drawn_usd"] + r["undrawn_usd"]
        elif r["instrument"] == "CDS_BOUGHT":
            net[r["reference"]] -= r["notional_usd"]
    for name, v in net.items():
        if v > lim["single_borrower_net_usd"]:
            hits.append(Hit("desk_limit", name, 1, v / lim["single_borrower_net_usd"], v,
                            lim["single_borrower_net_usd"], f"CORP_LEND: {name} net {_fmt(v)}",
                            ["CORP_LEND"]))
    watch = {e["entity"] for e in firm.desk_events
             if e["event_type"] == "watchlist_add" and e["day"] <= day}
    wl = sum(r["drawn_usd"] + r["undrawn_usd"] for r in rows
             if r["desk"] == "CORP_LEND" and r["instrument"] == "LOAN" and r["counterparty"] in watch)
    if wl > lim["watchlist_total_usd"]:
        hits.append(Hit("desk_limit", "watchlist", 1, wl / lim["watchlist_total_usd"], wl,
                        lim["watchlist_total_usd"], f"CORP_LEND: watchlist total {_fmt(wl)}",
                        ["CORP_LEND"], members=sorted(watch)))

    eq = [r for r in rows if r["desk"] == "EQ_FUND"]
    eq_nav = sum(r["mtm_usd"] for r in eq)
    for r in eq:
        w = r["mtm_usd"] / eq_nav
        if w > DESK_LIMITS["EQ_FUND"]["single_stock_pct_nav"]:
            hits.append(Hit("desk_limit", r["counterparty"], 1,
                            w / DESK_LIMITS["EQ_FUND"]["single_stock_pct_nav"], w,
                            DESK_LIMITS["EQ_FUND"]["single_stock_pct_nav"],
                            f"EQ_FUND: {r['counterparty']} is {w:.1%} of NAV", ["EQ_FUND"]))

    tre = firm.treasury[day]
    outflow = tre["baseline_outflow_30d_usd"] + 0.10 * (tre["facility_limit_usd"] - tre["facility_drawn_usd"])
    lcr = tre["hqla_usd"] / outflow
    if lcr < DESK_LIMITS["TREASURY"]["lcr_min"]:
        hits.append(Hit("desk_limit", "treasury", 4, 1 / lcr, lcr, 1.0,
                        f"TREASURY: LCR {lcr:.2f}", ["TREASURY"]))
    return hits
