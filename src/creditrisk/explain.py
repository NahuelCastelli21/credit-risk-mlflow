"""Explainability: which variables drive the score, globally and for one client."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import baseline, decision
from . import config as C


def run(loans: pd.DataFrame, seed: int = C.SEED, n_repeats: int = 10) -> dict:
    num, cat = baseline.feature_columns(loans)
    cols = num + cat
    train, _, test = decision.split_three(loans)
    pipe = baseline.build_pipeline(num, cat).fit(train[cols], train[C.TARGET])

    # shuffle one variable at a time in the test set and see how much the AUC falls
    perm = permutation_importance(
        pipe, test[cols], test[C.TARGET], scoring="roc_auc", n_repeats=n_repeats, random_state=seed
    )
    importance = (
        pd.DataFrame({"variable": cols, "caida_auc": perm.importances_mean, "desvio": perm.importances_std})
        .sort_values("caida_auc", ascending=False)
        .reset_index(drop=True)
    )
    coefs = pd.DataFrame({"feature": pipe["prep"].get_feature_names_out(), "coef": pipe["model"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs["coef"])
    coefs = coefs.sort_values("coef", key=abs, ascending=False).reset_index(drop=True)
    return {"pipeline": pipe, "cols": cols, "test": test, "importance": importance, "coefs": coefs}


def reasons(pipe, row: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Variables that push THIS client's risk up the most (contribution in log-odds)."""
    x = pipe["prep"].transform(row)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    contrib = x[0] * pipe["model"].coef_[0]
    out = pd.DataFrame(
        {"feature": pipe["prep"].get_feature_names_out(), "contribucion_logit": contrib.round(3)}
    )
    return out.sort_values("contribucion_logit", ascending=False).head(top).reset_index(drop=True)


def report(r: dict) -> str:
    pipe, cols, test = r["pipeline"], r["cols"], r["test"]
    scores = pipe.predict_proba(test[cols])[:, 1]
    worst = test.iloc[[int(np.argmax(scores))]]
    imp = r["importance"].copy()
    imp[["caida_auc", "desvio"]] = imp[["caida_auc", "desvio"]].round(4)
    coefs = r["coefs"].head(10).round(3)
    lines = [
        "=" * 72,
        "1) IMPORTANCIA POR PERMUTACIÓN (caída del AUC al desordenar cada variable, en test)",
        imp.to_string(index=False),
        "",
        "2) ODDS RATIOS (por cada +1 desvío estándar de la variable, el riesgo relativo se multiplica por...)",
        coefs.to_string(index=False),
        "",
        f"3) EL CLIENTE MÁS RIESGOSO DEL PERÍODO DE PRUEBA (PD estimada: {scores.max():.1%})",
        worst[cols].T.rename(columns={worst.index[0]: "valor"}).to_string(),
        "",
        "   Razones principales (lo que más empuja su riesgo hacia arriba):",
        reasons(pipe, worst[cols]).to_string(index=False),
        "=" * 72,
    ]
    return "\n".join(lines)