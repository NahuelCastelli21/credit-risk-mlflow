import numpy as np

from creditrisk import baseline, metrics, simulate


def test_metrics_on_known_cases():
    y = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert metrics.auc(y, perfect) == 1.0 and metrics.gini(y, perfect) == 1.0 and metrics.ks(y, perfect) == 1.0
    assert metrics.auc(y, np.full(6, 0.5)) == 0.5 and metrics.gini(y, np.full(6, 0.5)) == 0.0
    assert metrics.auc(y, perfect[::-1]) == 0.0


def test_decile_table_sums_and_orders():
    rng = np.random.default_rng(0)
    score = rng.random(10_000)
    y = (rng.random(10_000) < score * 0.3).astype(int)  # higher score -> more defaults
    t = metrics.decile_table(y, score)
    assert t["loans"].sum() == 10_000 and t["npls"].sum() == y.sum()
    assert t["npl_rate_%"].iloc[0] > t["npl_rate_%"].iloc[-1]
    assert t["cum_npl_captured_%"].iloc[-1] == 100.0


def test_baseline_beats_chance_and_respects_the_ceiling():
    loans, truth = simulate.simulate(n=30_000, seed=11)
    r = baseline.fit_baseline(loans, truth)
    assert 0.65 < r["test"]["auc"] <= r["oracle_auc_test"] + 0.01
    assert abs(r["train"]["auc"] - r["test"]["auc"]) < 0.03  # a simple model does not memorise
    assert r["deciles"]["npl_rate_%"].iloc[0] > 2 * r["deciles"]["npl_rate_%"].iloc[-1]
    assert "TABLA DE DECILES" in baseline.report(r)


def test_target_and_ids_are_never_features():
    loans, _ = simulate.simulate(n=2_000, seed=1)
    num, cat = baseline.feature_columns(loans)
    assert not {"loan_id", "origination_month", "npl_90"} & set(num + cat)