"""First model: logistic regression. Simple, explainable, and the benchmark every other model must beat."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from . import metrics

CATEGORICAL = ["channel", "region"]


def feature_columns(loans: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric and categorical model inputs: everything except ids, dates and the target."""
    cols = [c for c in loans.columns if c not in C.NON_FEATURES]
    cat = [c for c in cols if c in CATEGORICAL]
    num = [c for c in cols if c not in cat]
    return num, cat


def build_pipeline(num: list[str], cat: list[str]) -> Pipeline:
    numeric = Pipeline(
        [
            # fill gaps with the median AND add a 0/1 column saying "this value was missing"
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),  # same scale for all, so coefficients are comparable
        ]
    )
    prep = ColumnTransformer([("num", numeric, num), ("cat", OneHotEncoder(drop="first"), cat)])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])


def fit_baseline(loans: pd.DataFrame, truth: pd.DataFrame, seed: int = C.SEED) -> dict:
    num, cat = feature_columns(loans)
    X, y = loans[num + cat], loans[C.TARGET]
    # PROVISIONAL: random split. In step 3 we will see why this is too optimistic.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)

    pipe = build_pipeline(num, cat).fit(X_tr, y_tr)
    s_tr, s_te = pipe.predict_proba(X_tr)[:, 1], pipe.predict_proba(X_te)[:, 1]

    coefs = pd.Series(
        pipe["model"].coef_[0], index=pipe["prep"].get_feature_names_out(), name="coef"
    ).sort_values(key=abs, ascending=False)
    oracle = metrics.auc(y_te, truth.set_index("loan_id").loc[loans.loc[y_te.index, "loan_id"], "true_pd"])
    return {
        "pipeline": pipe,
        "train": metrics.evaluate(y_tr, s_tr),
        "test": metrics.evaluate(y_te, s_te),
        "oracle_auc_test": oracle,
        "coefficients": coefs,
        "deciles": metrics.decile_table(y_te, s_te),
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "y_test": y_te,
        "score_test": s_te,
    }


def report(r: dict) -> str:
    tr, te = r["train"], r["test"]
    coefs = r["coefficients"]
    lines = [
        "=" * 64,
        f"MODELO BASE: regresión logística   (train: {r['n_train']:,} | test: {r['n_test']:,})",
        "",
        "1) MÉTRICAS            train     test",
        f"   AUC               {tr['auc']:.3f}    {te['auc']:.3f}",
        f"   Gini              {tr['gini']:.3f}    {te['gini']:.3f}",
        f"   KS                {tr['ks']:.3f}    {te['ks']:.3f}",
        f"   Techo teórico (AUC con la probabilidad verdadera, en test): {r['oracle_auc_test']:.3f}",
        f"   Nos falta {r['oracle_auc_test'] - te['auc']:.3f} de AUC para el techo.",
        "",
        "2) VARIABLES QUE MÁS PESAN (coeficientes sobre variables estandarizadas)",
        "   positivo = más riesgo | negativo = menos riesgo",
        coefs.head(8).round(3).to_string(),
        "",
        "3) TABLA DE DECILES EN TEST (decil 1 = los clientes que el modelo juzga más riesgosos)",
        r["deciles"].to_string(),
        "=" * 64,
    ]
    return "\n".join(lines)