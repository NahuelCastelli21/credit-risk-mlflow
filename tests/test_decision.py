import numpy as np

from creditrisk import calibration, decision, economics, simulate


def test_breakeven():
    assert abs(economics.breakeven_pd() - 120 / 1020) < 1e-12


def test_profit_arithmetic():
    y = np.array([0, 0, 1, 0])
    assert economics.total_profit(y, [True, True, True, False]) == 2 * 120 - 900


def test_recalibrator_fixes_a_biased_score():
    rng = np.random.default_rng(0)
    true_p = rng.beta(2, 18, 20_000)
    y = (rng.random(20_000) < true_p).astype(int)
    biased = true_p * 0.6
    fixed = calibration.Recalibrator().fit(biased, y).predict(biased)
    assert abs(biased.mean() - y.mean()) > 0.02
    assert abs(fixed.mean() - y.mean()) < 0.003


def test_decision_run_on_simulated_data():
    loans, _ = simulate.simulate(n=60_000, seed=3)
    r = decision.run(loans)
    assert abs(r["mean_after"] - r["npl_real"]) < 2.0
    assert abs(r["auc_before"] - r["auc_after"]) < 1e-9
    profits = r["policies"]["ganancia_total"]
    assert profits.iloc[-1] >= profits.max() - 1