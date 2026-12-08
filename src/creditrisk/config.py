"""Business definitions of the project. Everything that defines the case lives here."""

SEED = 2026

# Portfolio: personal loans of a (fictional) fintech, originated Jan 2024 - Dec 2025.
N_LOANS = 60_000
FIRST_MONTH = "2024-01"
N_MONTHS = 24

# Target definition: a loan is "NPL" (non-performing) if it reaches 90+ days past due
# within the first 12 months on book. All loans here have a complete 12-month window.
TARGET = "npl_90"
TARGET_NPL_RATE = 0.085  # average NPL rate of the simulated portfolio

# Columns that must NEVER be used as model inputs.
NON_FEATURES = ["loan_id", "origination_month", TARGET]


# Unit economics (assumptions, USD per loan)
PROFIT_GOOD = 120.0  # net profit of a loan that is repaid
LOSS_DEFAULT = 900.0  # net loss of a loan that reaches NPL, after recoveries
