"""The master agent: read the brief, decide what reaches a person.

The brief follows the deck's slide 8 design:
  Rules       (procedural memory)  firm limits and who to escalate to
  What changed (working memory)    top clusters by score, now vs before, evidence
  History     (episodic memory)    earlier alerts on these groups
  The graph   (semantic memory)    not in the brief; the engine holds it

Two triage modes:
  rules   deterministic: alert on new or growing clusters above the alert score
  claude  Claude reads the brief and decides alert / watch / dismiss with reasons
          (structured output, cached on disk so runs can be replayed)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel

from .aggregate import PATTERN_NAMES
from .config import (ALERT_SCORE, BANK_CAPITAL_USD, ESCALATE_RATIO, FIRM_LIMITS, FIRM_NAME,
                     LLM_CACHE_DIR, MODEL, STEP_IN_WEIGHT, WATCH_SCORE)
from .score import Cluster, top_k

PROMPT_VERSION = "triage-v1"


@dataclass
class MemoryItem:
    gid: str
    label: str
    status: str            # alert | watch | dismissed
    first_day: int
    last_day: int
    score: float
    patterns: list[int]
    headline: str


@dataclass
class Memory:
    items: dict[str, MemoryItem] = field(default_factory=dict)

    def get(self, gid: str) -> MemoryItem | None:
        return self.items.get(gid)

    def record(self, day: int, c: Cluster, status: str, headline: str) -> None:
        prev = self.items.get(c.gid)
        self.items[c.gid] = MemoryItem(c.gid, c.label, status, prev.first_day if prev else day,
                                       day, c.score, c.patterns, headline)


@dataclass
class Decision:
    day: int
    gid: str
    label: str
    members: list[str]
    decision: str          # alert | watch | dismiss
    kind: str              # new | escalation | ""
    score: float
    patterns: list[int]
    lenses: list[str]
    desks: list[str]
    headline: str
    narrative: str = ""
    action: str = ""
    owner: str = ""
    evidence: list[str] = field(default_factory=list)
    source: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


def headline(c: Cluster, prev: MemoryItem | None = None) -> str:
    """Top finding; on an escalation, lead with the lens that carries the new pattern."""
    pats = ", ".join(PATTERN_NAMES[p] for p in c.patterns) or "watch"
    structural = sorted((h for h in c.hits if h.lens != "speed"), key=lambda h: -h.severity)
    lead = structural[0]
    if prev is not None:
        new = set(c.patterns) - set(prev.patterns)
        fresh = [h for h in structural if h.pattern in new or {6: "step_in", 7: "conflict",
                 3: "wrong_way"}.get(next(iter(new), 0)) in h.tags]
        if fresh:
            lead = fresh[0]
    parts = [lead.detail] + [h.detail for h in structural if h is not lead][:1]
    return f"{c.label} [{pats}]: " + "; ".join(parts)


def candidates(day: int, clusters: list[Cluster], memory: Memory) -> list[tuple[Cluster, str, str]]:
    """Which clusters need a decision today: (cluster, proposed decision, kind)."""
    out = []
    for c in clusters:
        prev = memory.get(c.gid)
        grew = prev is not None and c.score >= prev.score * ESCALATE_RATIO
        new_pattern = prev is not None and not set(c.patterns) <= set(prev.patterns)
        if c.score >= ALERT_SCORE and c.max_severity >= 1.0:
            if prev is None or prev.status in ("watch",):
                out.append((c, "alert", "new"))
            elif grew or new_pattern:
                out.append((c, "alert", "escalation"))
        elif c.score >= WATCH_SCORE and (prev is None or (prev.status == "dismissed" and grew)):
            out.append((c, "watch", "new"))
    return out


def _decision(day: int, c: Cluster, decision: str, kind: str, source: str, **kw) -> Decision:
    return Decision(day, c.gid, c.label, c.members, decision, kind, c.score, c.patterns,
                    sorted({h.lens for h in c.hits}), c.desks,
                    kw.pop("headline", None) or headline(c, kw.pop("prev", None)),
                    source=source, evidence=kw.pop("evidence", c.evidence), **kw)


def rules_triage(day: int, clusters: list[Cluster], memory: Memory) -> list[Decision]:
    out = []
    for c, dec, kind in candidates(day, clusters, memory):
        d = _decision(day, c, dec, kind, "rules", prev=memory.get(c.gid))
        memory.record(day, c, dec, d.headline)
        out.append(d)
    return out


# ------------------------------------------------------------------ brief
def _m(x: float) -> str:
    return f"${x / 1e6:,.0f}M"


def build_brief(day: int, date: str, clusters: list[Cluster], cands: dict[str, tuple[str, str]],
                memory: Memory, prev_scores: dict[str, float]) -> str:
    lim = FIRM_LIMITS
    lines = [
        f"# CROSS brief, {date} (day {day})",
        "",
        "## Rules",
        f"- Loss to the bank if any one group fails must stay below {_m(lim['single_failure_impact_usd'])} "
        f"(bank capital {_m(BANK_CAPITAL_USD)}). Loss counts the bank's own books plus "
        f"{STEP_IN_WEIGHT:.0%} of fund losses, because sponsors usually step in.",
        f"- No more than {lim['single_point_frozen_pct_nav']:.0%} of fund NAV may freeze if one group fails or walks away.",
        f"- A hedge does not count if its seller already insures {_m(lim['wrong_way_insured_usd'])}+ of the same group.",
        "- The 5-day stressed liquidity need must stay below the treasury surplus.",
        "- Escalation: firm-level alerts go to the Chief Risk Officer; the owning desk head is copied.",
        "",
        "## What changed (most important first)",
    ]
    for i, c in enumerate(clusters, 1):
        status = "CANDIDATE" if c.gid in cands else (
            f"OPEN ({memory.get(c.gid).status})" if memory.get(c.gid) else "context")
        prev = prev_scores.get(c.gid)
        lines += ["", f"### {i}. {c.label}  [cluster_id={c.gid}]  {status}",
                  f"score {c.score:.2f}" + (f" (yesterday {prev:.2f})" if prev is not None else " (new)"),
                  f"desks: {', '.join(c.desks)}",
                  f"patterns: {', '.join(f'{p} {PATTERN_NAMES[p]}' for p in c.patterns) or 'none'}",
                  f"members: {', '.join(c.members[:8])}"]
        for h in sorted(c.hits, key=lambda h: -h.severity):
            lines.append(f"- {h.lens} (severity {h.severity:.2f}): {h.detail}")
        if c.impact:
            contrib = sorted(c.impact.contributions, key=lambda t: -t[4])[:4]
            if contrib:
                lines.append("- largest contributions: " + "; ".join(
                    f"{d} {role} {name} {_m(base)} -> loss {_m(loss)}" for d, role, name, base, loss in contrib))
        for s in c.signals[-3:]:
            lines.append(f"- warning: {s.source} (day {s.day}) {s.signal_type} {s.severity}: {s.evidence}")
        for e in c.evidence:
            lines.append(f"- source: {e}")
    lines += ["", "## History (earlier decisions)"]
    hist = sorted(memory.items.values(), key=lambda m: m.last_day)[-10:]
    if not hist:
        lines.append("- none yet")
    for m in hist:
        lines.append(f"- day {m.first_day}-{m.last_day}: {m.status.upper()} {m.label} "
                     f"(score {m.score:.2f}): {m.headline[:160]}")
    return "\n".join(lines)


class TriageDecision(BaseModel):
    cluster_id: str
    decision: Literal["alert", "watch", "dismiss"]
    severity: Literal["low", "medium", "high", "critical"]
    patterns: list[int]
    headline: str
    why_firm_level: str
    recommended_action: str
    owner: str
    evidence_refs: list[str]
    what_would_change_my_mind: str


class TriageOutput(BaseModel):
    decisions: list[TriageDecision]
    links_noticed: list[str]


TRIAGE_SYSTEM = f"""You are CROSS, the firm-wide risk monitor at {FIRM_NAME}. Each desk checks its own \
limits; your job is the risk that only shows up when the desks are added together. You receive a \
brief built by the aggregation engine. The numbers in it are computed by code: do not recompute or \
second-guess them, reason about what they mean.

The seven patterns: 1 Same counterparty, 2 Same risk factor, 3 Hedge becomes risk, 4 Liquidity at \
once, 5 Crowded trade / wrong-way, 6 Parent steps in, 7 Contradicting signals.

For every cluster marked CANDIDATE, decide:
- alert: a named person must act now. Use it when a firm limit is breached, or a breach is likely \
soon and the desks involved cannot see it on their own.
- watch: real but not yet actionable; keep it in memory.
- dismiss: noise or already handled. Say why.
Alarm fatigue is a real cost: the Chief Risk Officer reads every alert. Prefer one clear alert over \
several overlapping ones, but never dismiss a breached firm limit without a concrete reason.

For each decision give a one-line headline, why it is firm-level (what no single desk sees), a \
concrete action and owner, the evidence ids you relied on (document ids like D07, or lens names), \
and what would change your mind. You may also decide on OPEN or context clusters if the brief \
shows something new about them. In links_noticed, list connections between clusters that the \
engine did not join (for example, one company appearing in two clusters in different roles). \
Use only facts in the brief."""


def claude_triage(day: int, date: str, clusters: list[Cluster], memory: Memory,
                  prev_scores: dict[str, float], mode: str = "claude", model: str = MODEL,
                  log=print, usage: dict | None = None) -> list[Decision]:
    cands = {c.gid: (dec, kind) for c, dec, kind in candidates(day, clusters, memory)}
    if not cands:
        return []
    shown = top_k(clusters)
    for c in clusters:                      # every candidate is in the brief
        if c.gid in cands and c not in shown:
            shown.append(c)
    brief = build_brief(day, date, shown, cands, memory, prev_scores)
    cache_dir = LLM_CACHE_DIR / "triage"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{model}|{PROMPT_VERSION}|{TRIAGE_SYSTEM}|{brief}".encode()).hexdigest()[:16]
    path = cache_dir / f"day{day:02d}-{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
    elif mode == "cache":
        from .extract import MissingCache
        raise MissingCache(f"no cached triage for day {day}; run once with --triage claude")
    else:
        import anthropic
        log(f"  triage day {day} with {model} ({len(cands)} candidates) ...")
        resp = anthropic.Anthropic().messages.parse(
            model=model,
            max_tokens=16000,
            system=[{"type": "text", "text": TRIAGE_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": brief}],
            output_format=TriageOutput,
        )
        if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
            raise RuntimeError(f"triage day {day}: no usable output (stop_reason={resp.stop_reason})")
        u = resp.usage
        data = {"model": model, "day": day, "brief": brief,
                "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens},
                "output": resp.parsed_output.model_dump()}
        path.write_text(json.dumps(data, indent=2))
        if usage is not None:
            usage["calls"] = usage.get("calls", 0) + 1
    if usage is not None:
        for k in ("input_tokens", "output_tokens"):
            usage[k] = usage.get(k, 0) + data.get("usage", {}).get(k, 0)

    by_id = {c.gid: c for c in shown}
    out = []
    for td in data["output"]["decisions"]:
        c = by_id.get(td["cluster_id"])
        if c is None:
            continue
        kind = cands.get(c.gid, ("", "escalation" if memory.get(c.gid) else "new"))[1]
        d = _decision(day, c, td["decision"], kind, "claude", headline=td["headline"],
                      narrative=td["why_firm_level"], action=td["recommended_action"],
                      owner=td["owner"], evidence=td["evidence_refs"])
        d.patterns = sorted({p for p in td["patterns"] if 1 <= p <= 7} | set(c.patterns))
        status = {"alert": "alert", "watch": "watch", "dismiss": "dismissed"}[td["decision"]]
        memory.record(day, c, status, d.headline)
        out.append(d)
    # Candidates Claude skipped are remembered as watch so they are not re-sent daily.
    decided = {d.gid for d in out}
    for gid in cands:
        if gid not in decided and gid in by_id:
            memory.record(day, by_id[gid], "watch", headline(by_id[gid]))
    return out
