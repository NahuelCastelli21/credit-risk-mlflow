from creditrisk import compare, simulate


def test_temporal_split_has_no_overlap():
    loans, _ = simulate.simulate(n=5_000, seed=1)
    tr, te = compare.temporal_split(loans)
    assert tr["origination_month"].max() < te["origination_month"].min()
    assert len(tr) + len(te) == len(loans)


def test_compare_returns_four_rows():
    loans, truth = simulate.simulate(n=20_000, seed=2)
    df = compare.run(loans, truth)
    assert len(df) == 4 and set(df["split"]) == {"aleatoria", "temporal"}
    assert (df["auc"] > 0.6).all()