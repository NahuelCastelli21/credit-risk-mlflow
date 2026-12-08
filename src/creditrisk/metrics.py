"""Metrics used in credit risk to judge a score: AUC, Gini, KS and the decile table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, score) -> float:
    """Probability that a random defaulter gets a higher score than a random good payer."""
    return float(roc_auc_score(y, score))


def gini(y, score) -> float:
    """Gini = 2 * AUC - 1. Same information as AUC, on the scale the credit industry uses."""
    return 2 * auc(y, score) - 1


def ks(y, score) -> float:
    """Largest gap between the cumulative share of defaulters and of good payers, ordered by score."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def evaluate(y, score) -> dict:
    return {"auc": auc(y, score), "gini": gini(y, score), "ks": ks(y, score)}


def decile_table(y, score, n: int = 10) -> pd.DataFrame:
    """Sort clients from riskiest to safest, cut into n equal groups and see how defaults distribute."""
    df = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    g = df.groupby("decile", observed=True)["y"].agg(loans="size", npls="sum")
    overall = df["y"].mean()
    g["npl_rate_%"] = (g["npls"] / g["loans"] * 100).round(2)
    g["lift"] = (g["npls"] / g["loans"] / overall).round(2)
    g["cum_npl_captured_%"] = (g["npls"].cumsum() / g["npls"].sum() * 100).round(1)
    return g