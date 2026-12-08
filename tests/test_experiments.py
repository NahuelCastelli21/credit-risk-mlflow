from mlflow import MlflowClient

from creditrisk import baseline, experiments, simulate


def test_run_registers_a_champion(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(experiments, "MODELS", {"logistica": baseline.build_pipeline})
    monkeypatch.setattr(experiments, "FEATURE_SETS", {"base": False})
    loans, _ = simulate.simulate(n=30_000, seed=8)

    out = experiments.run_all(loans, f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    assert len(out["runs"]) == 1 and out["runs"].loc[0, "test_auc"] > 0.65
    mv = MlflowClient().get_model_version_by_alias(experiments.REGISTERED_MODEL, "champion")
    assert mv.version == out["version"]