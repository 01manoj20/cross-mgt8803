"""Tests for the naive agent framework (no API key needed: Claude is stubbed)."""

import re

import pytest

from agents.desk import DeskAgents
from agents.feeds import SLOTS, build_cycles
from agents.llm import LLM
from agents.master import _blocks, ask_master
from agents.score import score
from cross.data import load, load_truth


@pytest.fixture(scope="module")
def firm():
    return load()


@pytest.fixture(scope="module")
def run(firm):
    cycles = build_cycles(firm)
    desks = DeskAgents()
    entries = []
    for c in cycles:
        entries += desks.run(c)
    return cycles, entries


def test_clock(run):
    cycles, _ = run
    assert len(SLOTS) == 16 and SLOTS[0] == "08:30" and SLOTS[-1] == "16:00"
    assert len(cycles) == 60 * 16


def test_documents_reach_the_right_desks(run):
    _, entries = run
    by_doc = {}
    for e in entries:
        for d in e.doc_ids:
            by_doc.setdefault(d, set()).add(e.desk)
    assert len(by_doc) == 18
    assert by_doc["D07"] == {"CORP_LEND"} and by_doc["D12"] == {"TREASURY"}
    assert by_doc["D13"] == {"AM_SCF", "CORP_LEND"}        # news screened against each desk's names
    assert "AM_SCF" in by_doc["D15"]


def test_entry_format(run):
    _, entries = run
    for e in entries:
        md = e.markdown().splitlines()
        assert re.match(r"## K-\d{4} · Day \d+ · \d\d:\d\d · [A-Z_]+$", md[0])
        fields = [l.split(":")[0] for l in md if re.match(r"^(Positions|Limits|Documents|Desk view):", l)]
        assert fields == ["Positions", "Limits", "Documents", "Desk view"]
    verdant = next(e for e in entries if e.day == 12 and e.desk == "CORP_LEND" and e.positions)
    assert "NEW loan to Verdant Capital UK Ltd: $140M drawn, $60M undrawn" in verdant.positions


def test_quiet_desks_write_nothing(run):
    cycles, entries = run
    assert len(entries) < len(cycles)               # most cycles have nothing new
    assert len({(e.cycle, e.desk) for e in entries}) == len(entries)


def test_master_request_caches_finished_days(run):
    _, entries = run
    upto = [e for e in entries if e.day <= 12]
    blocks = _blocks(upto, 12)
    marked = [i for i, b in enumerate(blocks) if "cache_control" in b]
    assert len(marked) == 1
    assert "Day 11" in blocks[marked[0]]["text"] and "Day 12" in blocks[-1]["text"]


def _stub(monkeypatch):
    def ask(self, kind, key_parts, system, content, schema, max_tokens=16000):
        text = "".join(b["text"] for b in content)
        risks = []
        if "K-0019" in text:
            risks.append({"title": "Bank lends to the fund's originator", "patterns": [1, 6],
                          "companies": ["Verdant Capital UK Ltd"], "desks": ["AM_SCF", "CORP_LEND"],
                          "why_firm_level": "x", "evidence": ["K-0005", "K-0019", "K-9999"],
                          "owner": "CRO", "severity": "high"})
        if "D04" in text:
            risks.append({"title": "Cobalt programme", "patterns": [1], "companies": ["Cobalt Receivables Ltd"],
                          "desks": ["AM_SCF"], "why_firm_level": "x", "evidence": ["K-0008"],
                          "owner": "CRO", "severity": "low"})
        return {"risk_seen": bool(risks), "risks": risks, "summary": "s"}
    monkeypatch.setattr(LLM, "ask", ask)


def test_master_and_scoring(run, monkeypatch):
    _stub(monkeypatch)
    cycles, _ = run
    desks, llm, entries, log = DeskAgents(), LLM("cache", "stub"), [], []
    for c in cycles:
        entries += desks.run(c)
        ans = ask_master(llm, entries, c.day, c.time) if entries else None
        log.append({"day": c.day, "time": c.time, "answer": ans})
    r = log[-1]["answer"]["risks"][0]
    assert r["evidence_valid"] == ["K-0005", "K-0019"]          # made-up ids are dropped
    s = score(log, load_truth(), {e.id: e.day for e in entries})
    f1 = next(f for f in s["findings"] if f["id"] == "F1")
    assert f1["caught"] and f1["caught_day"] == 12 and f1["delay_days"] == 0
    assert "Cobalt programme" in s["false_alarm_titles"]
    assert not next(f for f in s["findings"] if f["id"] == "F5")["caught"]
