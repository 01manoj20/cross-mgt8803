# CROSS demo: Greensill-style replay

A working demo of the CROSS methodology for the MGT 8803 final project: a firm-wide risk
monitor that adds up risk across desks and finds what no single desk can see.

The demo replays 60 business days at a fictional bank, **Larkspur Bank**, with four desks.
Every desk stays inside its own limits for six weeks. The firm still ends up with one bet on
one originator, one insurer and one borrower group, and its supply-chain finance fund is
suspended on day 56. We test whether each monitoring approach would have raised the alarm in
time.

All names are fictional. The story is modelled on Greensill × Credit Suisse (2020–21), but no
figure is a real Credit Suisse or Greensill number.

## Quick start

```bash
cd "Final_Group_Project "
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run_demo.py --regen        # offline: no API key needed
.venv/bin/python -m pytest -q               # 9 tests
```

The report lands in `runs/latest/report.md` (plus `alerts.csv` and `results.json`).

With an Anthropic API key, Claude reads the documents and triages the daily brief:

```bash
export ANTHROPIC_API_KEY=...
.venv/bin/python run_demo.py --extract claude                   # Claude reads 18 documents
.venv/bin/python run_demo.py --extract claude --triage claude   # Claude also decides the alerts
.venv/bin/python run_demo.py --extract cache --triage cache     # replay that run later, no key
```

Each Claude answer is cached in `runs/llm_cache/`, so you pay once and can replay for the
presentation. The default model is `claude-opus-5-5` (`--model` to change).

## The scenario

| Desk | What it holds | What it checks (and passes) |
|---|---|---|
| AM_SCF: supply-chain finance fund (~$5bn) | Notes issued by four SPVs, booked by SPV and obligor | No obligor above 10% of NAV, no SPV above 35% |
| CORP_LEND: corporate lending | Loans, incl. a $200M bridge to Verdant from day 12; a Kestrel loan hedged with CDS from Orion Re | No borrower above $250M net of hedges |
| EQ_FUND: equity fund ($3bn) | 20 stocks; random daily moves with jumps (noise) | No stock above 8% of NAV |
| TREASURY | $2.5bn liquid assets; a $500M backstop line to the fund | Liquidity coverage at least 100% |

What only the **documents** reveal (memos, term sheets, emails, news in `data/documents/`):

- Verdant Capital originates and services three of the four SPVs. The books show only the SPV names.
- Orion insures all of them, and Orion Re, which sold the lending desk its hedge, is part of the same group.
- KSU Holdings, Bluefern Energy and Marchwood Metals belong to the Kestrel group. The reference data lists them as separate companies.
- The lending desk's own memos flag Verdant's dependence on Orion and later put Verdant on the watchlist, while the fund keeps buying.

## Methodology

```
desk books + documents
  → 1. common format   every position becomes exposure records with roles
  → 2. resolve         names → company groups (reference data + links read from documents)
  → 3. aggregate       one lens per risk pattern, computed in code
  → 4. score & group   one cluster per company group, ranked
  → 5. triage          decide what reaches a person (rules or Claude)
  → 6. memory          open alerts, re-alert only on growth or a new pattern
```

| Step | What it does | Code |
|---|---|---|
| Common format | Each note, loan, CDS and stock becomes an exposure record with **roles**: borrower, obligor, originator, insurer, issuer, protection seller. A note is exposure to its obligor *and* its originator *and* its insurer. | `aggregate.build_atoms` |
| Resolve | Union-find over names. Inputs: reference-data parents, plus `same_group_as` links read from documents. Short names ("Verdant", "Dunmore") match by their words; full legal names must match exactly. | `resolve.py` |
| Read documents | Claude extracts links (`same_group_as`, `originator_of`, `insurer_of`, `sponsor_of`, `depends_on`) and warnings (`negative_credit`, `insurance_nonrenewal`, `liquidity_stress`, `position_increase`) as structured output, with a short quote as evidence. | `extract.py` |
| "If X fails" | For every group, the loss to the bank if it fails, in any role across all desks: bank losses + 25% of fund losses (sponsors usually step in) + knock-on to borrowers that depend on it. Hedges don't count when the seller is exposed to the same group. | `aggregate.compute_impacts` |
| Lenses | One per pattern: same counterparty (loss if it fails; share of the fund that freezes), hedge becomes risk (wrong-way hedge), liquidity at once (fund redemptions + backstop + credit-line draws vs treasury surplus), contradicting signals (one desk warns, another adds), speed (z-score of daily change). | `aggregate.lens_*` |
| Score & group | Hits about the same group become one cluster. Score = worst severity × desks involved × warnings × patterns × speed. Speed alone never makes an alert; only a breached limit can. | `score.py` |
| Triage | The brief follows slide 8: rules, what changed (top clusters with numbers and evidence), history. The rules mode alerts on new or growing clusters. In Claude mode, Claude decides alert / watch / dismiss and writes the headline, the reason it's firm-level, the action, the owner and the evidence. | `triage.py` |

Numbers are computed in code; the LLM reads documents and judges. It never adds up exposures.

## How we test it

Four systems replay the same 60 days. Each comparison isolates one part of the design:

| System | Data | Policy | Isolates |
|---|---|---|---|
| Desk limits only | each desk's own books | each desk's own limits | today's world |
| Firm-level rules | all books, reference data | every rule breach is an alert, every day | adding up alone |
| CROSS without documents | same as firm rules | clusters, scoring, memory | what clustering adds (fewer alarms) |
| CROSS | + documents | same as above | what reading documents adds (hidden links) |

Seven findings make up the answer key (`data/ground_truth.json`). Each has a pattern and the
day its information first exists. Three look-alikes must *not* alert: a second, diversified
programme with two insurers; a stock held by two desks; and a company that is both in the
fund and on the loan book but below limits.

## Results (offline run: documents read from the answer key)

| System | Findings caught (of 7) | Avg days from information to alert | Alerts sent | Share of alerts about the real problem | First warning |
|---|---|---|---|---|---|
| Desk limits only | 0 | n/a | 27 | 96% | day 43 |
| Firm-level rules | 2 | 17.5 | 55 | 65% | day 28 |
| CROSS without documents | 3 | 22.0 | 6 | 100% | day 31 |
| CROSS | 7 | 0.7 | 12 | 100% | day 0 |

How to read this honestly:

- The CROSS row uses **perfect document reading** (an upper bound). Run `--extract claude` to
  measure the real LLM; the report then adds precision and recall for document reading.
- Clustering and memory cut alerts from 55 to 6 on the same data. Reading documents takes
  CROSS from 3 to 7 findings. These are the two claims the deck can make.
- We wrote the scenario and the answer key. This illustrates the method; it is not evidence on
  real books.

## Files

```
run_demo.py          command line: build data, run four systems, write the report
cross/config.py      every assumption: loss weights, limits, thresholds, model
cross/scenario.py    the synthetic firm, documents and answer key
cross/data.py        loaders; links and signals from structured data
cross/resolve.py     entity resolution (union-find)
cross/extract.py     document reading: claude / cache / oracle
cross/aggregate.py   exposure records, "if X fails", the lenses, desk limits
cross/score.py       clusters and scores
cross/triage.py      memory, the brief, rules and Claude triage
cross/systems.py     the four systems, day by day
cross/evaluate.py    scoring against the answer key
cross/report.py      report.md, alerts.csv, results.json
tests/test_cross.py  unit and end-to-end tests (a fake client covers the Claude path)
```

## Limits

- One synthetic incident, seven findings, three look-alikes. A small test.
- Loss weights, the 25% step-in share and all limits are assumptions (`cross/config.py`).
- The replay steps once per business day; the deck's design runs every 30 minutes.
- The agent gets the brief but no drill-down tools yet: the "graph" memory stays in code.

## Naive agent framework (`agents/`, `run_agents.py`)

A simpler design kept alongside CROSS: one agent per desk writes a standard entry to a shared
`knowledge.md` every 30 minutes; a master agent reads the whole file with a fixed prompt (the seven
cross-desk patterns) and says whether it sees a risk, citing entry ids. Answers are scored against the
same answer key.

- `agents/feeds.py`: the 30-minute clock (16 cycles a day, 08:30 to 16:00) and what reaches each desk:
  book changes above a materiality threshold, limit status changes, fund flows, treasury, desk events,
  documents (news is screened against each desk's names).
- `agents/desk.py`: the desk agents and the standard entry format (Positions, Limits, Documents, Desk view).
  `template` mode is deterministic code; `claude` mode has Claude write the entry.
- `agents/master.py`: the master prompt and answer schema. knowledge.md is sent one block per day with a
  prompt-cache breakpoint after the last finished day.
- `agents/score.py`: caught / delay / false alarms.

```bash
python run_agents.py --master none     # build knowledge.md only, no key
python run_agents.py                   # Claude master agent (needs ANTHROPIC_API_KEY)
python run_agents.py --desk claude     # Claude desk agents too
python run_agents.py --master cache    # replay saved answers, no key
```

Output in `runs/agents/<name>/`: `knowledge.md`, `entries.json`, `cycles.jsonl` (every cycle's answer),
`score.json`. The master agent is called only when knowledge.md changed since its last answer.

## Report and presentation

| Folder | What it holds |
|---|---|
| `report/cross_report.tex` | Final report in LaTeX (pdflatex, run twice). Diagrams are TikZ, so no image files are needed. |
| `presentation/deck/` | Source of the final slide deck: `deck.json` (slide order), `deck.css`, one HTML file per slide (speaker notes in each `<aside>`), and `img/` with slides 1–7 as images. |
| `presentation/replay/` | Replay page of the agent run (`index.html` + `replay.json`, the F8 stress-test run). |

Results from the agent run (`runs/agents/subagents`, `runs/agents/subagents-f8`): 7 of 7 original findings caught at
the first daily checkpoint after their evidence appeared; the F8 stress test (`data_f8/`, added after the main run)
was missed; one look-alike (Atlas) was flagged on 47 of 49 checkpoints.
