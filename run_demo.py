"""Run the CROSS Greensill-style replay.

Examples
  python run_demo.py                      # offline: answer-key reading, rules triage
  python run_demo.py --extract claude     # Claude reads the documents (needs ANTHROPIC_API_KEY)
  python run_demo.py --extract claude --triage claude   # Claude also triages the daily brief
  python run_demo.py --extract cache --triage cache     # replay an earlier Claude run, no key
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

from cross import scenario
from cross.config import DATA_DIR, MODEL, RUNS_DIR
from cross.data import load, load_truth
from cross.evaluate import evaluate_extraction, evaluate_run
from cross.extract import MissingCache, extract_claude, extract_oracle
from cross.report import SYSTEM_INFO, write
from cross.systems import run_desk_only, run_firm


def main() -> int:
    ap = argparse.ArgumentParser(description="CROSS Greensill-style replay")
    ap.add_argument("--extract", choices=["auto", "oracle", "claude", "cache"], default="auto",
                    help="how documents are read (auto: claude if a key is set, else cache, else oracle)")
    ap.add_argument("--triage", choices=["rules", "claude", "cache"], default="rules",
                    help="who decides what reaches a person")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--regen", action="store_true", help="rebuild the synthetic data")
    ap.add_argument("--out", default="latest", help="folder name under runs/")
    args = ap.parse_args()

    if args.regen or not (DATA_DIR / "ground_truth.json").exists():
        scenario.build()
        print(f"built synthetic firm in {DATA_DIR}")
    firm, truth = load(), load_truth()
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

    mode = args.extract
    if mode == "auto":
        if has_key:
            mode = "claude"
        else:
            try:
                extract_claude(firm, mode="cache", model=args.model, log=lambda *_: None)
                mode = "cache"
            except MissingCache:
                mode = "oracle"
    if (mode == "claude" or args.triage == "claude") and not has_key:
        print("ANTHROPIC_API_KEY is not set. Use --extract oracle/cache and --triage rules/cache, "
              "or set the key.", file=sys.stderr)
        return 2

    usage = {}
    extraction_eval = None
    if mode == "oracle":
        doc_links = extract_oracle(firm, truth)
        extract_label = "answer key (oracle, upper bound)"
    else:
        print(f"reading {len(firm.documents)} documents ({mode}, {args.model}) ...")
        doc_links, usage["extract"] = extract_claude(firm, mode=mode, model=args.model)
        extraction_eval = evaluate_extraction(doc_links, truth)
        extract_label = f"{args.model} ({'live' if mode == 'claude' else 'cached'})"

    print("replaying 60 days for 4 systems ...")
    runs = [
        run_desk_only(firm),
        run_firm(firm, "firm_rules", "rules"),
        run_firm(firm, "cross_no_docs", "cluster"),
        run_firm(firm, "cross", "cluster", doc_links=doc_links, triage_mode=args.triage,
                 model=args.model),
    ]
    if runs[-1].usage:
        usage["triage"] = runs[-1].usage
    evals = [evaluate_run(r, truth) for r in runs]

    run_id = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    meta = {"run": run_id, "extract": mode, "extract_label": extract_label,
            "triage": args.triage,
            "triage_label": "rules" if args.triage == "rules" else f"{args.model} ({args.triage})",
            "model": args.model, "usage": usage}
    path = write(RUNS_DIR / args.out, firm, truth, runs, evals, meta, extraction_eval)

    print()
    print(f"{'system':<34}{'findings':>9}{'avg delay':>11}{'alerts':>8}{'precision':>11}")
    for e in evals:
        prec = "n/a" if e["precision"] is None else f"{e['precision']:.0%}"
        delay = "n/a" if e["mean_delay_days"] is None else f"{e['mean_delay_days']}d"
        print(f"{SYSTEM_INFO[e['system']]:<34}{e['findings_caught']:>7}/7{delay:>11}"
              f"{e['alerts_sent']:>8}{prec:>11}")
    if mode == "oracle":
        print("\nnote: documents read from the answer key (upper bound), not by an LLM")
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
