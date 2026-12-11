"""Run the naive agent framework over the Greensill-style replay.

Every 30 minutes (16 cycles a business day, 60 days):
  1. each desk agent that has something new appends one standard entry to knowledge.md
  2. the master agent reads all of knowledge.md and says whether it sees a cross-desk risk
Then the answers are scored against the answer key.

Examples
  python run_agents.py --master none            # build knowledge.md only (no API key needed)
  python run_agents.py                          # template desk agents + Claude master agent
  python run_agents.py --desk claude            # Claude writes the desk entries too
  python run_agents.py --master cache           # replay saved Claude answers, no key
  python run_agents.py --days 15                # first 15 days only
  python run_agents.py --master scripted        # SCRIPTED example answers (not a model), for the replay page
  python run_agents.py --master answers --answers-dir DIR   # saved answers (DIR/day-XX/answer.json, 16:00)

The master agent is only called when knowledge.md has changed since its last answer;
otherwise its previous answer stands for that cycle (same input, same question).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agents.desk import DeskAgents
from agents.feeds import build_cycles
from agents.llm import LLM, MissingCache
from agents.master import ask_master, knowledge_md, load_answer
from agents.scripted import ask_scripted
from agents.score import score
from cross.config import MODEL, RUNS_DIR
from cross.data import load, load_truth


def write_replay(out_dir, entries, log, result, truth, master_mode, args) -> None:
    """One JSON file for the replay page: entries, every master answer, the score."""
    asks = [{"cycle": r["cycle"], "answer": r["answer"]} for r in log if r["asked"]]
    data = {
        "meta": {"master": master_mode, "scripted": master_mode == "scripted", "desk": args.desk,
                 "model": args.model if master_mode in ("claude", "cache") else
                          (args.answers_label if master_mode == "answers" else None),
                 "cycles": len(log), "slots_per_day": 16},
        "dates": sorted({(r["day"], r["date"]) for r in log}),
        "entries": [{"id": e.id, "cycle": e.cycle, "day": e.day, "time": e.time, "desk": e.desk,
                     "md": e.markdown()} for e in entries],
        "asks": asks,
        "findings": [dict(f, groups=next(t["groups"] for t in truth["findings"] if t["id"] == f["id"]))
                     for f in result["findings"]],
        "false_alarms": result["false_alarm_titles"],
    }
    (out_dir / "replay.json").write_text(json.dumps(data, separators=(",", ":")))


def main() -> int:
    ap = argparse.ArgumentParser(description="Desk agents + master agent replay")
    ap.add_argument("--desk", choices=["template", "claude", "cache"], default="template",
                    help="who writes desk entries (template: deterministic code, no key)")
    ap.add_argument("--master", choices=["auto", "claude", "cache", "scripted", "answers", "none"], default="auto",
                    help="auto: claude if ANTHROPIC_API_KEY is set, else cache, else none")
    ap.add_argument("--model", default=MODEL, help="master agent model")
    ap.add_argument("--desk-model", default=MODEL)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--master-every", type=int, default=1, help="ask the master every N cycles")
    ap.add_argument("--out", default="latest")
    ap.add_argument("--answers-dir", default=None, help="for --master answers")
    ap.add_argument("--answers-label", default="saved answers", help="who produced the saved answers")
    ap.add_argument("--data", default=None, help="data folder (default: data/); e.g. data_f8 for the F8 stress test")
    args = ap.parse_args()

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if (args.desk == "claude" or args.master == "claude") and not has_key:
        print("ANTHROPIC_API_KEY is not set. Use --desk template and --master cache/none, or set the key.",
              file=sys.stderr)
        return 2
    master_mode = args.master
    if master_mode == "auto":
        master_mode = "claude" if has_key else "cache"

    data_dir = Path(args.data) if args.data else None
    firm, truth = (load(data_dir), load_truth(data_dir)) if data_dir else (load(), load_truth())
    cycles = build_cycles(firm, args.days)
    desk_llm = LLM("cache" if args.desk == "cache" else "claude", args.desk_model) if args.desk != "template" else None
    desks = DeskAgents("template" if args.desk == "template" else "claude", desk_llm)
    master = LLM(master_mode, args.model) if master_mode in ("claude", "cache") else \
        (master_mode if master_mode in ("scripted", "answers") else None)

    out_dir = RUNS_DIR / "agents" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    entries, log = [], []
    last_answer, last_n = None, -1
    for c in cycles:
        new = desks.run(c)
        entries += new
        rec = {"cycle": c.index, "day": c.day, "date": c.date, "time": c.time,
               "new_entries": [e.id for e in new], "n_entries": len(entries), "asked": False}
        if master == "answers":
            path = Path(args.answers_dir) / f"day-{c.day:02d}" / "answer.json"
            if c.time == "16:00" and path.exists():
                last_answer, rec["asked"] = load_answer(path, entries), True
        elif master and len(entries) != last_n and c.index % args.master_every == 0:
            try:
                last_answer = ask_scripted(entries, c.day, c.time) if master == "scripted" else \
                    ask_master(master, entries, c.day, c.time)
            except MissingCache:
                if args.master == "auto":
                    print("No saved master answers and no API key: building knowledge.md only.")
                    master = None
                else:
                    print("No saved master answer for this cycle; run once with --master claude.",
                          file=sys.stderr)
                    return 2
            else:
                last_n, rec["asked"] = len(entries), True
                flag = "RISK" if last_answer["risk_seen"] else "  - "
                print(f"day {c.day:2d} {c.time}  {len(entries):3d} entries  {flag}  "
                      f"{'; '.join(r['title'] for r in last_answer['risks'])[:110]}")
        rec["answer"] = last_answer
        log.append(rec)

    (out_dir / "knowledge.md").write_text(knowledge_md(entries))
    (out_dir / "entries.json").write_text(json.dumps([e.__dict__ for e in entries], indent=1))
    with open(out_dir / "cycles.jsonl", "w") as fh:
        for r in log:  # an answer is written only on cycles where the master was asked
            fh.write(json.dumps(r if r["asked"] else {**r, "answer": None}) + "\n")
    print(f"\n{len(entries)} entries, {len(knowledge_md(entries)) // 4:,} tokens (approx) "
          f"in {out_dir / 'knowledge.md'}")

    if master is None and not any(r["answer"] for r in log):
        return 0
    result = score(log, truth, {e.id: e.day for e in entries})
    result["usage"] = {"master": master.usage if isinstance(master, LLM) else {},
                       "desk": desk_llm.usage if desk_llm else {}}
    result["settings"] = vars(args) | {"master_mode": master_mode}
    (out_dir / "score.json").write_text(json.dumps(result, indent=2))
    write_replay(out_dir, entries, log, result, truth, master_mode, args)
    print(f"\nCaught {result['caught']}/{result['total']} findings "
          f"(loose: {result['caught_loose']}), false alarms: {len(result['false_alarm_titles'])}")
    for f in result["findings"]:
        when = f"day {f['caught_day']} {f['caught_time']} (+{f['delay_days']}d)" if f["caught"] else "missed"
        print(f"  {f['id']}  {f['name'][:58]:58s}  {when}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
