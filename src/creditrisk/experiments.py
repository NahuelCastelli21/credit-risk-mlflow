"""Step 6: track experiments and version the model with MLflow."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from . import baseline, calibration, decision, economics, models, plots
from . import config as C

EXPERIMENT = "credit-risk-npl"
REGISTERED_MODEL = "credit-risk-npl-scorecard"
TRACKING_URI = "sqlite:///mlflow.db"
ARTIFACT_DIR = Path("mlartifacts")

MODELS = {"logistica": baseline.build_pipeline, "gradient_boosting": models.build_gbm}
FEATURE_SETS = {"base": False, "con_loan_to_income": True}  # name -> add the loan_to_income ratio?


def add_features(loans: pd.DataFrame) -> pd.DataFrame:
    """Loan amount relative to income: the ratio the logistic model was trying to rebuild by itself."""
    return loans.assign(loan_to_income=loans["loan_amount"] / loans["monthly_income"])


def _setup(tracking_uri: str) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        ARTIFACT_DIR.mkdir(exist_ok=True)
        client.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_DIR.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)


def _run_one(loans: pd.DataFrame, model_name: str, build, feature_set: str, with_ratio: bool) -> dict:
    data = add_features(loans) if with_ratio else loans
    run_name = f"{model_name}__{feature_set}"
    with mlflow.start_run(run_name=run_name) as run:
        r = decision.run(data, build)
        cols = r["cols"]
        pol = r["policies"].iloc[2]  # cutoff at the break-even PD, with recalibrated probabilities

        mlflow.set_tags({"project": "credit-risk", "target": C.TARGET, "model_type": model_name})
        mlflow.log_params(
            {
                "model": model_name,
                "feature_set": feature_set,
                "n_features": len(cols),
                "train_until": f"before {decision.TRAIN_END}",
                "calibrate_until": f"before {decision.CALIB_END}",
                "recalibration": "logistic (intercept + slope)",
                "breakeven_pd": round(economics.breakeven_pd(), 4),
                "profit_good": C.PROFIT_GOOD,
                "loss_default": C.LOSS_DEFAULT,
                "n_train": r["n_train"],
                "n_calib": r["n_calib"],
                "n_test": r["n_test"],
            }
        )
        metrics = {
            "test_auc": r["auc_after"],
            "test_gini": 2 * r["auc_after"] - 1,
            "test_ks": r["ks"],
            "test_brier_raw": r["brier_before"],
            "test_brier_recalibrated": r["brier_after"],
            "test_pd_mean_raw": r["mean_before"],
            "test_pd_mean_recalibrated": r["mean_after"],
            "test_npl_real": r["npl_real"],
            "profit_total": pol["ganancia_total"],
            "profit_per_application": pol["ganancia_por_solicitud"],
            "approval_rate": pol["aprobacion_%"],
            "npl_of_approved": pol["mora_aprobados_%"],
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mlflow.log_artifact(str(plots.plot_decision(r, tmp / "decision.png")))
            mlflow.log_artifact(str(plots.plot_gini_ks(r["y_test"], r["p_test"], tmp / "gini_ks.png")))
            r["calibration"].to_csv(tmp / "calibration_table.csv")
            mlflow.log_artifact(str(tmp / "calibration_table.csv"))

        scorer = calibration.ScoreModel(r["pipeline"], r["recalibrator"])
        sample = decision.split_three(data)[2][cols].head(5)
        sample = sample.astype({c: "float64" for c in sample.select_dtypes("integer").columns})
        info = mlflow.sklearn.log_model(
            scorer,
            name="model",
            signature=infer_signature(sample, scorer.predict(sample)),
            input_example=sample,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        return {"run_id": run.info.run_id, "run_name": run_name, "model_uri": info.model_uri, **metrics}


def run_all(loans: pd.DataFrame, tracking_uri: str = TRACKING_URI) -> dict:
    _setup(tracking_uri)
    rows = [
        _run_one(loans, model_name, build, feature_set, with_ratio)
        for model_name, build in MODELS.items()
        for feature_set, with_ratio in FEATURE_SETS.items()
    ]
    runs = pd.DataFrame(rows).sort_values("profit_total", ascending=False).reset_index(drop=True)
    best = runs.iloc[0]

    version = mlflow.register_model(best["model_uri"], REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "selected_by", "profit_total, out-of-time test")
    return {"runs": runs, "champion": best["run_name"], "version": version.version}


def report(out: dict) -> str:
    cols = ["run_name", "test_auc", "test_gini", "test_ks", "test_brier_recalibrated", "profit_total"]
    df = out["runs"][cols].copy()
    for c in ["test_auc", "test_gini", "test_ks"]:
        df[c] = df[c].round(3)
    df["test_brier_recalibrated"] = df["test_brier_recalibrated"].round(4)
    return "\n".join(
        [
            "=" * 84,
            "EXPERIMENTOS (ordenados por ganancia en el período de prueba)",
            df.to_string(index=False),
            "",
            f"Campeón: {out['champion']}  ->  modelo '{REGISTERED_MODEL}' versión {out['version']} (alias: champion)",
            "Para verlo:  mlflow ui --backend-store-uri sqlite:///mlflow.db   y abrí http://127.0.0.1:5000",
            "=" * 84,
        ]
    )