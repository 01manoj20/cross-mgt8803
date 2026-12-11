"""Tests for the CROSS demo. Run: .venv/bin/python -m pytest -q"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from cross import extract as extract_mod
from cross import scenario
from cross import triage as triage_mod
from cross.aggregate import build_atoms, compute_impacts, desk_checks
from cross.data import Link, load, load_truth
from cross.evaluate import evaluate_extraction, evaluate_run
from cross.resolve import Resolver
from cross.systems import run_desk_only, run_firm


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    scenario.build(d)
    return load(d), load_truth(d)


# ------------------------------------------------------------- resolution
def test_aliases_merge_into_one_group():
    r = Resolver(["Kestrel Steel UK Ltd", "KSU Holdings Ltd", "Bluefern Energy Ltd"],
                 ["Kestrel Industries Group"],
                 [Link("KSU Holdings Ltd", "same_group_as", "Kestrel Steel UK Ltd", "D01", 0),
                  Link("Bluefern Energy", "same_group_as", "Kestrel Industries Group", "D02", 0),
                  Link("Kestrel Steel UK Ltd", "same_group_as", "Kestrel Industries Group", "em", 0)])
    g = r.group_of("KSU Holdings Ltd")
    assert g == r.group_of("Bluefern Energy Ltd") == r.group_of("Kestrel Steel UK Ltd")
    assert r.label(g) == "Kestrel Industries Group"


def test_full_legal_name_is_not_merged_by_shared_words():
    r = Resolver(["Cobalt Receivables Trust 2026-A"], [], [])
    assert r.group_of("Cobalt Receivables Ltd") != r.group_of("Cobalt Receivables Trust 2026-A")


def test_short_name_matches_unique_company():
    r = Resolver(["Kestrel Aluminium (Dunmore) Ltd", "Tarn Logistics Ltd"], [], [])
    assert r.group_of("Dunmore") == r.group_of("Kestrel Aluminium (Dunmore) Ltd")


# ------------------------------------------------------------- aggregation
def _row(desk, inst, cp, notional, issuer="", reference="", drawn=0.0, undrawn=0.0):
    return {"desk": desk, "instrument": inst, "counterparty": cp, "issuer": issuer,
            "reference": reference, "notional_usd": notional, "drawn_usd": drawn,
            "undrawn_usd": undrawn, "mtm_usd": notional, "position_id": f"{desk}-{cp}"}


def test_failure_impact_adds_roles_across_desks():
    rows = [_row("AM_SCF", "SCF_NOTE", "Obligor A Ltd", 1000e6, issuer="SPV One Ltd"),
            _row("CORP_LEND", "LOAN", "Originator X Ltd", 100e6, drawn=100e6)]
    links = [Link("Originator X Ltd", "originator_of", "SPV One Ltd", "D", 0)]
    r = Resolver(["Obligor A Ltd", "SPV One Ltd", "Originator X Ltd"], [], links)
    impacts, _, _ = compute_impacts(build_atoms(rows, r, links), r, links)
    x = impacts[r.group_of("Originator X Ltd")]
    assert x.desks == {"AM_SCF", "CORP_LEND"}
    assert x.bank_loss == pytest.approx(60e6)        # 60% of the loan
    assert x.client_loss == pytest.approx(100e6)     # 10% of the notes it originated
    assert x.frozen == pytest.approx(1000e6)         # notes freeze if the originator fails


def test_wrong_way_hedge_is_not_counted():
    rows = [_row("AM_SCF", "SCF_NOTE", "Borrower B Ltd", 400e6, issuer="SPV One Ltd"),
            _row("CORP_LEND", "LOAN", "Borrower B Ltd", 100e6, drawn=100e6),
            _row("CORP_LEND", "CDS_BOUGHT", "Insurer Re Ltd", 50e6, reference="Borrower B Ltd")]
    links = [Link("Insurer Co plc", "insurer_of", "SPV One Ltd", "D", 0),
             Link("Insurer Re Ltd", "same_group_as", "Insurer Co plc", "D", 0)]
    names = ["Borrower B Ltd", "SPV One Ltd", "Insurer Re Ltd", "Insurer Co plc"]
    r = Resolver(names, [], links)
    impacts, wrong_way, _ = compute_impacts(build_atoms(rows, r, links), r, links)
    b = impacts[r.group_of("Borrower B Ltd")]
    assert wrong_way and b.hedge_offset == 0 and b.hedge_disallowed == pytest.approx(30e6)
    # without the group link the same hedge looks fine
    r2 = Resolver(names, [], links[:1])
    impacts2, ww2, _ = compute_impacts(build_atoms(rows, r2, links[:1]), r2, links[:1])
    assert not ww2 and impacts2[r2.group_of("Borrower B Ltd")].hedge_offset == pytest.approx(30e6)


# ------------------------------------------------------------- scenario
def test_every_desk_passes_its_own_limits_for_six_weeks(world):
    firm, _ = world
    first = min(d for d in range(firm.n_days) if any(h.severity >= 1 for h in desk_checks(d, firm)))
    assert first >= 40


def test_oracle_reading_scores_perfectly(world):
    firm, truth = world
    ex = evaluate_extraction(extract_mod.extract_oracle(firm, truth), truth)
    assert ex["role_links"] == {"precision": 1.0, "recall": 1.0}
    assert ex["group_links"]["precision"] == 1.0 and ex["group_links"]["membership_recall"] == 1.0
    assert ex["signals"]["recall"] == 1.0


def test_end_to_end_ordering(world):
    firm, truth = world
    ox = extract_mod.extract_oracle(firm, truth)
    e = {r.name: evaluate_run(r, truth) for r in [
        run_desk_only(firm), run_firm(firm, "firm_rules", "rules"),
        run_firm(firm, "cross_no_docs", "cluster"), run_firm(firm, "cross", "cluster", doc_links=ox)]}
    assert e["desk_only"]["findings_caught"] == 0
    assert e["firm_rules"]["findings_caught"] < e["cross"]["findings_caught"] == 7
    assert e["cross_no_docs"]["alerts_sent"] < e["firm_rules"]["alerts_sent"] / 3
    assert e["cross"]["lookalike_alerts"] == 0


# ------------------------------------------------------- LLM plumbing (fake)
class FakeMessages:
    def __init__(self, truth, firm):
        self.truth, self.firm, self.calls = truth, firm, 0

    def parse(self, model, max_tokens, system, messages, output_format):
        self.calls += 1
        user = messages[0]["content"]
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0)
        if output_format is extract_mod.DocExtraction:
            doc_id = re.search(r'id="(D\d+)"', user).group(1)
            doc = next(d for d in self.firm.documents if d.id == doc_id)
            links, signals = extract_mod.extract_oracle(self.firm, self.truth)[doc.id]
            out = extract_mod.DocExtraction(
                links=[extract_mod.ExtractedLink(subject=l.subject, relation=l.relation,
                                                 object=l.object, evidence="quote") for l in links],
                signals=[extract_mod.ExtractedSignal(entity=s.entity, signal_type=s.signal_type,
                                                     severity=s.severity, evidence="quote")
                         for s in signals])
        else:
            ids = re.findall(r"\[cluster_id=([^\]]+)\]  CANDIDATE", user)
            out = triage_mod.TriageOutput(decisions=[triage_mod.TriageDecision(
                cluster_id=i, decision="alert", severity="high", patterns=[1], headline=f"alert {i}",
                why_firm_level="spans desks", recommended_action="cut exposure", owner="CRO",
                evidence_refs=["D07"], what_would_change_my_mind="new collateral") for i in ids],
                links_noticed=[])
        return SimpleNamespace(stop_reason="end_turn", parsed_output=out, usage=usage)


def test_claude_paths_cache_and_replay(world, tmp_path, monkeypatch):
    import anthropic
    firm, truth = world
    fake = FakeMessages(truth, firm)
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: SimpleNamespace(messages=fake))
    monkeypatch.setattr(extract_mod, "LLM_CACHE_DIR", tmp_path)
    monkeypatch.setattr(triage_mod, "LLM_CACHE_DIR", tmp_path)

    links, usage = extract_mod.extract_claude(firm, mode="claude", log=lambda *_: None)
    assert usage["calls"] == len(firm.documents)
    run = run_firm(firm, "cross", "cluster", doc_links=links, triage_mode="claude", log=lambda *_: None)
    calls = fake.calls
    assert run.alerts and all(a["source"] == "claude" for a in run.alerts)

    # replay from cache: no new calls, same alerts
    links2, _ = extract_mod.extract_claude(firm, mode="cache")
    run2 = run_firm(firm, "cross", "cluster", doc_links=links2, triage_mode="cache")
    assert fake.calls == calls
    assert [a["headline"] for a in run2.alerts] == [a["headline"] for a in run.alerts]
