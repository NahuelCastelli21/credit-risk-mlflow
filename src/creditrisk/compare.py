"""Compare two models under two validation schemes: random split vs. out-of-time split."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import baseline, metrics, models
from . import config as C

TEMPORAL_CUTOFF = "2025-07"  # train before this month, test from this month on


def temporal_split(loans: pd.DataFrame, cutoff: str = TEMPORAL_CUTOFF):
    month = pd.PeriodIndex(loans["origination_month"], freq="M")
    return loans[month < pd.Period(cutoff)], loans[month >= pd.Period(cutoff)]


def run(loans: pd.DataFrame, truth: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    num, cat = baseline.feature_columns(loans)
    true_pd = truth.set_index("loan_id")["true_pd"]
    splits = {
        "aleatoria": train_test_split(loans, test_size=0.30, stratify=loans[C.TARGET], random_state=seed),
        "temporal": temporal_split(loans),
    }
    builders = {"logistica": baseline.build_pipeline, "gradient_boosting": models.build_gbm}
    rows = []
    for split_name, (tr, te) in splits.items():
        for model_name, build in builders.items():
            pipe = build(num, cat).fit(tr[num + cat], tr[C.TARGET])
            score = pipe.predict_proba(te[num + cat])[:, 1]
            y = te[C.TARGET]
            rows.append(
                {
                    "split": split_name,
                    "modelo": model_name,
                    "n_train": len(tr),
                    "n_test": len(te),
                    **metrics.evaluate(y, score),
                    "techo_auc": metrics.auc(y, true_pd.loc[te["loan_id"]].to_numpy()),
                    "pd_media_%": score.mean() * 100,
                    "npl_real_%": y.mean() * 100,
                }
            )
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in ["auc", "gini", "ks", "techo_auc"]:
        out[c] = out[c].round(3)
    for c in ["pd_media_%", "npl_real_%"]:
        out[c] = out[c].round(2)
    return "\n".join(["=" * 72, "PARTICIÓN ALEATORIA vs TEMPORAL", "", out.to_string(index=False), "=" * 72])