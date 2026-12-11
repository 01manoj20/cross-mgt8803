"""Firm policy, role weights and thresholds.

Every number here is an assumption for the demo. They are kept in one place so
the team can explain (and change) each one.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
LLM_CACHE_DIR = RUNS_DIR / "llm_cache"

# ---------------------------------------------------------------- the firm
FIRM_NAME = "Larkspur Bank"
BANK_CAPITAL_USD = 3_000e6          # bank's loss-absorbing capital
FUND_NAME = "Larkspur Supply Chain Finance Fund"

# ------------------------------------------------- loss if an entity fails
# Fraction of the exposure lost if the entity fails *in that role*.
# "client" losses fall on fund investors, "bank" losses on the bank's capital.
ROLE_WEIGHTS = {
    # role: (loss_fraction, frozen_fraction)
    "borrower": (0.60, 0.0),        # bank loan: drawn + CCF * undrawn
    "obligor": (0.45, 0.0),         # fund note: the company that owes the invoice
    "originator": (0.10, 1.0),      # fund note: the firm that sources and services it
    "insurer": (0.05, 1.0),         # fund note: credit insurer; without cover the notes freeze
    "issuer": (0.00, 0.0),          # SPV wrapper, no economic loss on its own
    "equity_issuer": (0.50, 0.0),   # listed stock
    "protection_seller": (0.10, 0.0),  # CDS replacement cost in normal times
}
UNDRAWN_CCF = 0.75                  # share of undrawn commitments drawn before default
CDS_LGD = 0.60                      # a bought CDS offsets this share of protection notional

# The bank is not legally liable for fund losses, but sponsors usually step in
# (Bear Stearns AM 2007, Credit Suisse 2021). Share of fund losses we count
# against the bank.
STEP_IN_WEIGHT = 0.25

# If company A depends on company B (funding, insurance), B's failure also hits
# what we lent to A. Share of A's bank loss counted in B's failure.
CONTAGION_WEIGHT = 0.5

# Liquidity: when the fund is under redemption stress, project the next five days
# at this multiple of today's pace (runs accelerate).
RUN_MULTIPLIER = 2.0
STRESS_SIGNAL_TYPES = {"negative_credit", "insurance_nonrenewal", "liquidity_stress"}
CONFLICT_MIN_INCREASE_USD = 50e6
CONFLICT_WINDOW_DAYS = 15

# ------------------------------------------------------- firm risk appetite
FIRM_LIMITS = {
    "single_failure_impact_usd": 150e6,   # loss to the bank if any one group fails
    "single_point_frozen_pct_nav": 0.30,  # fund assets frozen if any one group fails
    "wrong_way_insured_usd": 250e6,       # seller already insures this much of the hedged group
    "liquidity_gap_usd": 0.0,             # 5-day stressed need must stay below treasury surplus
}
SPEED_Z = 3.0                       # z-score of a day-over-day change that counts as "fast"
SPEED_WINDOW = 20

# ----------------------------------------------------------- desk limits
DESK_LIMITS = {
    "AM_SCF": {"single_obligor_pct_nav": 0.10, "single_issuer_pct_nav": 0.35},
    "CORP_LEND": {"single_borrower_net_usd": 250e6, "watchlist_total_usd": 300e6},
    "EQ_FUND": {"single_stock_pct_nav": 0.08},
    "TREASURY": {"lcr_min": 1.0},
}

# ----------------------------------------------------------- scoring
BRIEF_TOP_K = 8
ALERT_SCORE = 1.0                   # cluster score at which CROSS sends an alert
WATCH_SCORE = 0.5                   # logged for the analyst, not pushed
ESCALATE_RATIO = 1.3                # re-alert an open cluster if its score grows 30%

# ----------------------------------------------------------- the LLM
MODEL = "claude-opus-5-5"
INCIDENT_DAY = 56                   # fund suspended (used only for scoring)
