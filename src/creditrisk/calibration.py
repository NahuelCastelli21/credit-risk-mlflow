"""Calibration: make a predicted 10% mean that 10 out of 100 clients really default."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Recalibrator:
    """Re-scales probabilities with recent data: p_new = sigmoid(a + b * logit(p_old))."""

    def fit(self, score, y) -> Recalibrator:
        self.lr_ = LogisticRegression(C=1e12, max_iter=1000).fit(_logit(score), y)
        return self

    def predict(self, score) -> np.ndarray:
        return self.lr_.predict_proba(_logit(score))[:, 1]

    @property
    def intercept_slope(self) -> tuple[float, float]:
        return float(self.lr_.intercept_[0]), float(self.lr_.coef_[0][0])


def brier(y, p) -> float:
    """Mean squared error of the probabilities. Lower is better."""
    return float(brier_score_loss(y, p))


def calibration_table(y, p, n: int = 10) -> pd.DataFrame:
    """Predicted vs real default rate by decile of predicted probability (decile 1 = safest)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decil"] = pd.qcut(df["p"].rank(method="first"), n, labels=range(1, n + 1))
    g = df.groupby("decil", observed=True).agg(pd_predicha=("p", "mean"), npl_real=("y", "mean"))
    return (g * 100).round(2)



class ScoreModel:
    """Model + recalibrator packed together: this is the object we version and deploy.

    predict(X) returns the calibrated probability of NPL for each row of X.
    """

    def __init__(self, pipeline, recalibrator):
        self.pipeline = pipeline
        self.recalibrator = recalibrator

    def predict(self, X) -> np.ndarray:
        return self.recalibrator.predict(self.pipeline.predict_proba(X)[:, 1])