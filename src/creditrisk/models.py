"""Second model: gradient boosting (trees built one after another, each fixing the previous errors)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config as C


def build_gbm(num: list[str], cat: list[str], seed: int = C.SEED) -> Pipeline:
    # numeric columns pass untouched: this model handles missing values by itself
    prep = ColumnTransformer(
        [("num", "passthrough", num), ("cat", OneHotEncoder(drop="first", sparse_output=False), cat)]
    )
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    return Pipeline([("prep", prep), ("model", model)])