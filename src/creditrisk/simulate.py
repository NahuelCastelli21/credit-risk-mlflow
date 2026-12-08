"""Simulated loan portfolio with a KNOWN default probability for every loan.

Why simulate? Real credit data is confidential. Here the true probability of default (`true_pd`) is
generated first and the outcome is drawn from it, so later we can ask: how close is our model to the
best score anyone could build with these variables? (the "oracle" AUC).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config as C

REGION_EFFECT = {"AMBA": 0.0, "Centro": -0.10, "Norte": 0.20, "Sur": 0.05}
CHANNEL_EFFECT = {"organic": 0.0, "paid": 0.35, "referral": -0.25}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def simulate(n: int = C.N_LOANS, seed: int = C.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (loans, truth). `loans` has features + target; `truth` has the true PD per loan."""
    rng = np.random.default_rng(seed)

    # ---- origination date ------------------------------------------------------------------------
    month_idx = rng.integers(0, C.N_MONTHS, n)
    months = pd.period_range(C.FIRST_MONTH, periods=C.N_MONTHS, freq="M").astype(str)

    # ---- applicant profile -----------------------------------------------------------------------
    age = np.clip(rng.normal(36, 10, n), 21, 70).round()
    income = rng.lognormal(np.log(1200), 0.55, n).round(0)  # monthly income, USD-equivalent
    employment_years = np.minimum(rng.gamma(2.0, 3.0, n), age - 18).round(1)
    history = np.clip((age - 20) * 12 * rng.uniform(0.2, 0.9, n), 0, None).round()  # months of credit history
    thin_file = rng.random(n) < 0.06  # no bureau history available

    utilization = rng.beta(2, 3, n).round(3)  # share of credit lines in use
    dti = np.clip(rng.beta(2, 5, n) * 1.2, 0, 1).round(3)  # existing debt payments / income
    prev_delinq = rng.poisson(0.15 + 0.5 * utilization**2)
    inquiries = rng.poisson(0.8 + 1.2 * utilization)
    prior_loans = rng.poisson(0.7, n)

    channel = rng.choice(list(CHANNEL_EFFECT), n, p=[0.45, 0.35, 0.20])
    region = rng.choice(list(REGION_EFFECT), n, p=[0.40, 0.25, 0.20, 0.15])

    lti = np.clip(rng.lognormal(np.log(1.5), 0.5, n), 0.3, 8.0)  # loan amount / monthly income
    loan_amount = (income * lti).round(0)
    term = rng.choice([6, 12, 18, 24, 36], n, p=[0.15, 0.30, 0.20, 0.20, 0.15])

    # ---- true risk (log-odds) --------------------------------------------------------------------
    hist_for_risk = np.where(thin_file, 90.0, history)
    z = (
        1.6 * (dti - 0.25)
        + 2.2 * np.maximum(dti - 0.35, 0)  # risk accelerates above 35% debt-to-income
        + 1.4 * (utilization - 0.4)
        + 0.55 * prev_delinq
        - 0.55 * (np.log(income) - np.log(1200))
        + 0.35 * lti
        - 0.006 * (hist_for_risk - 90)
        + 0.12 * inquiries
        - 0.30 * (prior_loans > 0)
        + 0.015 * (term - 18)
        + 0.50 * thin_file
        + np.array([CHANNEL_EFFECT[c] for c in channel])
        + np.array([REGION_EFFECT[r] for r in region])
        + 0.8 * ((prev_delinq >= 2) & (utilization > 0.6))  # interaction
        + 0.35 * (month_idx >= 18)  # macro stress from Jul 2025: a drift the model must survive
    )
    # Choose the intercept so the portfolio's average NPL rate equals the business target.
    intercept = brentq(lambda b: _sigmoid(z + b).mean() - C.TARGET_NPL_RATE, -15, 15)
    true_pd = _sigmoid(z + intercept)
    default = (rng.random(n) < true_pd).astype(int)

    # ---- missing values (what a real extract looks like) -----------------------------------------
    income_obs = income.astype(float)
    income_obs[rng.random(n) < 0.03] = np.nan
    history_obs = history.astype(float)
    history_obs[thin_file] = np.nan

    ids = [f"L{i:06d}" for i in range(1, n + 1)]
    loans = pd.DataFrame(
        {
            "loan_id": ids,
            "origination_month": months[month_idx],
            "age": age.astype(int),
            "monthly_income": income_obs,
            "employment_years": employment_years,
            "credit_history_months": history_obs,
            "utilization": utilization,
            "dti": dti,
            "previous_delinquencies": prev_delinq,
            "inquiries_6m": inquiries,
            "prior_loans_with_us": prior_loans,
            "loan_amount": loan_amount,
            "term_months": term,
            "channel": channel,
            "region": region,
            C.TARGET: default,
        }
    )
    truth = pd.DataFrame({"loan_id": ids, "true_pd": true_pd.round(6)})
    return loans, truth
