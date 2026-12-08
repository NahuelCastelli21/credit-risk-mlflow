"""Turn probabilities into money: what is each approval policy worth?"""

from __future__ import annotations

import numpy as np

from . import config as C


def breakeven_pd(profit_good: float = C.PROFIT_GOOD, loss_default: float = C.LOSS_DEFAULT) -> float:
    """Approving a loan pays off on average when its PD is below this value."""
    return profit_good / (profit_good + loss_default)


def total_profit(y, approved) -> float:
    y, approved = np.asarray(y), np.asarray(approved, dtype=bool)
    good = int(((y == 0) & approved).sum())
    bad = int(((y == 1) & approved).sum())
    return good * C.PROFIT_GOOD - bad * C.LOSS_DEFAULT


def profit_curve(y, p) -> tuple[np.ndarray, np.ndarray]:
    """Approve from the safest to the riskiest. Returns (share approved, cumulative profit)."""
    y = np.asarray(y)
    order = np.argsort(p, kind="stable")
    gain = np.where(y[order] == 0, C.PROFIT_GOOD, -C.LOSS_DEFAULT)
    return np.arange(1, len(y) + 1) / len(y), np.cumsum(gain)


def policy_row(name: str, y, approved) -> dict:
    y, approved = np.asarray(y), np.asarray(approved, dtype=bool)
    n_app = int(approved.sum())
    profit = total_profit(y, approved)
    return {
        "politica": name,
        "aprobacion_%": round(n_app / len(y) * 100, 1),
        "mora_aprobados_%": round(float(y[approved].mean()) * 100, 2) if n_app else float("nan"),
        "ganancia_total": round(profit),
        "ganancia_por_solicitud": round(profit / len(y), 1),
    }