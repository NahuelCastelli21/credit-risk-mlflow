import pandas as pd

from creditrisk import config as C
from creditrisk import eda, simulate


def test_same_seed_same_data():
    a, ta = simulate.simulate(n=3_000, seed=1)
    b, tb = simulate.simulate(n=3_000, seed=1)
    assert a.equals(b) and ta.equals(tb)
    assert not a.equals(simulate.simulate(n=3_000, seed=2)[0])


def test_portfolio_shape_and_target_rate():
    loans, truth = simulate.simulate(n=40_000, seed=3)
    assert loans["loan_id"].is_unique and (loans["loan_id"] == truth["loan_id"]).all()
    assert abs(loans[C.TARGET].mean() - C.TARGET_NPL_RATE) < 0.006
    assert abs(truth["true_pd"].mean() - C.TARGET_NPL_RATE) < 1e-3  # calibrated by construction


def test_features_are_sane_and_truth_is_not_a_feature():
    loans, _ = simulate.simulate(n=10_000, seed=4)
    assert "true_pd" not in loans.columns
    assert loans["dti"].between(0, 1).all() and loans["utilization"].between(0, 1).all()
    assert (loans["age"] >= 21).all() and (loans["loan_amount"] > 0).all()
    assert 0.02 < loans["monthly_income"].isna().mean() < 0.04
    assert 0.05 < loans["credit_history_months"].isna().mean() < 0.07
    assert loans["origination_month"].min() == "2024-01" and loans["origination_month"].max() == "2025-12"


def test_planted_risk_signals_point_the_right_way():
    loans, truth = simulate.simulate(n=60_000, seed=5)
    top = loans["dti"] > loans["dti"].quantile(0.8)
    low = loans["dti"] < loans["dti"].quantile(0.2)
    assert loans.loc[top, C.TARGET].mean() > 2 * loans.loc[low, C.TARGET].mean()
    s = eda.summarize(loans, truth)
    assert 0.70 < s["oracle_auc"] < 0.90
    assert s["npl_when_history_missing"] > s["npl_when_history_present"]  # thin files are riskier


def test_drift_after_mid_2025():
    loans, _ = simulate.simulate(n=60_000, seed=6)
    month = pd.PeriodIndex(loans["origination_month"], freq="M")
    late = loans[month >= pd.Period("2025-07")][C.TARGET].mean()
    early = loans[month < pd.Period("2025-07")][C.TARGET].mean()
    assert late > early


def test_report_runs(tmp_path):
    loans, truth = simulate.simulate(n=5_000, seed=7)
    text = eda.report(loans, truth)
    assert "TECHO TEÓRICO" in text and "NPL POR CANAL" in text
    assert eda.plot(loans, tmp_path / "eda.png").exists()
