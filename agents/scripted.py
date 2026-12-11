"""SCRIPTED master answers, for the replay page only, until a real Claude run exists.

These are NOT model output. They are hand-written answers a plausible naive master
agent might give, tied to real entry ids in the template-mode knowledge.md, so the
page can show the mechanism end to end. run_agents.py --master scripted labels every
output file "scripted". Replace with --master claude for real results.

The script deliberately includes one miss (the Orion Re hedge, limitation 2), one
late catch (step-in, only once a memo says it) and one false alarm (Atlas).
"""

from __future__ import annotations

from .desk import Entry


def _find(entries: list[Entry], doc: str | None = None, desk: str | None = None, day: int | None = None,
          text: str | None = None) -> str | None:
    for e in entries:
        if doc and doc not in e.doc_ids:
            continue
        if desk and e.desk != desk:
            continue
        if day is not None and e.day != day:
            continue
        if text and text not in e.markdown():
            continue
        return e.id
    return None


def ask_scripted(entries: list[Entry], day: int, time: str) -> dict:
    f = lambda **k: _find(entries, **k)
    open_scf, open_lend, open_tre = f(desk="AM_SCF", day=0), f(desk="CORP_LEND", day=0), f(desk="TREASURY", day=0)
    d01, d02, d03 = f(doc="D01"), f(doc="D02"), f(doc="D03")
    risks = []

    def add(trigger_ok, **r):
        if trigger_ok:
            r["evidence"] = [x for x in r["evidence"] if x]
            r["evidence_valid"] = list(r["evidence"])
            risks.append(r)

    add(d01 and d02,
        title="Kestrel group spread across the fund and the loan book",
        patterns=[1], severity="high", owner="Chief Risk Officer",
        companies=["Kestrel Industries Group", "KSU Holdings Ltd", "Kestrel Steel UK Ltd",
                   "Kestrel Aluminium (Dunmore) Ltd", "Bluefern Energy Ltd"],
        desks=["AM_SCF", "CORP_LEND"],
        why_firm_level="Four of the fund's obligors ($1.18bn of notes) and a $250M loan facility are one "
                       "corporate group under different names; each desk sees only its own slice.",
        evidence=[open_scf, open_lend, d01, d02])
    add(d01 and d02 and d03,
        title="One originator and one insurer behind every Rosemount note",
        patterns=[1, 2], severity="high", owner="Chief Risk Officer",
        companies=["Verdant Capital UK Ltd (\"Verdant Finance\")", "Orion Trade Credit Insurance plc (\"Orion TCI\")"],
        desks=["AM_SCF", "CORP_LEND"],
        why_firm_level="All $3.29bn of Rosemount notes depend on Verdant to service them and on Orion to "
                       "insure them; lending also buys protection from an Orion company.",
        evidence=[open_scf, d01, d02, d03, open_lend])
    loan = f(desk="CORP_LEND", text="NEW loan to Verdant")
    add(loan,
        title="Bank now lends to the company its fund depends on",
        patterns=[1, 6], severity="high", owner="Chief Risk Officer",
        companies=["Verdant Capital UK Ltd (\"Verdant Finance\")"],
        desks=["AM_SCF", "CORP_LEND", "TREASURY"],
        why_firm_level="The fund's notes all come from Verdant and lending has just committed $200M to it. "
                       "If Verdant fails the bank loses on the loan while likely supporting its own fund.",
        evidence=[d01, loan, f(doc="D07"), open_tre])
    add(f(doc="D16"),
        title="Atlas Microsystems held by two desks",
        patterns=[1], severity="low", owner="Head of Market Risk",
        companies=["Atlas Microsystems Inc"], desks=["EQ_FUND", "CORP_LEND"],
        why_firm_level="The equity fund holds 7% of NAV in Atlas and lending has a $160M loan to it.",
        evidence=[f(doc="D16"), open_lend, f(desk="EQ_FUND", day=0)])
    add(f(doc="D10"),
        title="Lending has Verdant on its watchlist while the fund keeps buying its notes",
        patterns=[7], severity="high", owner="Chief Risk Officer",
        companies=["Verdant Capital UK Ltd", "Bluefern Energy Ltd", "Kestrel Aluminium (Dunmore) Ltd"],
        desks=["CORP_LEND", "AM_SCF"],
        why_firm_level="Lending moved Verdant to rating 7 and stopped new lending; the fund added about "
                       "$250M of Verdant-originated SPV 2 notes the same month.",
        evidence=[f(doc="D09"), f(doc="D10")])
    add(f(doc="D12"),
        title="Bank expected to support the fund beyond its $500M facility",
        patterns=[6], severity="high", owner="Chief Financial Officer",
        companies=["Larkspur Supply Chain Finance Fund", "Verdant Capital UK Ltd", "Kestrel Industries Group"],
        desks=["TREASURY", "AM_SCF"],
        why_firm_level="Treasury expects to support the fund in a redemption event; the fund's risk is "
                       "concentrated on Verdant, Orion and Kestrel, so their failure lands on the bank.",
        evidence=[f(doc="D12"), open_tre, d01, d02])
    add(f(doc="D14"),
        title="Fund redemptions and the bank's facility need cash at the same time",
        patterns=[4], severity="high", owner="Head of Treasury",
        companies=["Larkspur Supply Chain Finance Fund", "Verdant Capital UK Ltd"],
        desks=["AM_SCF", "TREASURY"],
        why_firm_level="Redemptions are $600M a week and cash covers two days; the fund will draw the "
                       "bank's facility while relying on Verdant maturities that may not arrive.",
        evidence=[f(doc="D14"), open_tre, f(doc="D12"), f(desk="AM_SCF", text="redemption requests")])
    add(f(doc="D15"),
        title="Orion will not renew: Verdant notes lose their insurance today",
        patterns=[1, 7], severity="high", owner="Chief Risk Officer",
        companies=["Orion Trade Credit Insurance plc", "Verdant Capital UK Ltd"],
        desks=["AM_SCF", "CORP_LEND"],
        why_firm_level="Without cover Verdant cannot sell notes, the fund's notes become uninsured and "
                       "lending's $200M Verdant loan loses its repayment source.",
        evidence=[f(doc="D15"), d01, loan, f(doc="D07")])
    return {"risk_seen": bool(risks), "risks": risks,
            "summary": f"{len(risks)} cross-desk risk(s) open." if risks else "Nothing seen."}
