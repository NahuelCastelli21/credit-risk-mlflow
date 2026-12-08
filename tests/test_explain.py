from creditrisk import explain, simulate


def test_noise_variable_matters_less_than_real_drivers():
    loans, _ = simulate.simulate(n=60_000, seed=4)
    r = explain.run(loans, n_repeats=3)
    imp = r["importance"].set_index("variable")["caida_auc"]
    assert imp["employment_years"] < imp.max() / 3  # this variable has no effect in the simulation


def test_reasons_are_sorted_and_have_the_requested_size():
    loans, _ = simulate.simulate(n=20_000, seed=5)
    r = explain.run(loans, n_repeats=2)
    out = explain.reasons(r["pipeline"], r["test"][r["cols"]].iloc[[0]], top=3)
    assert len(out) == 3 and out["contribucion_logit"].is_monotonic_decreasing