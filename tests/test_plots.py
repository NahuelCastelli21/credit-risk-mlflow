import numpy as np

from creditrisk import plots


def test_plot_is_created(tmp_path):
    rng = np.random.default_rng(0)
    score = rng.random(2_000)
    y = (rng.random(2_000) < score * 0.3).astype(int)
    out = plots.plot_gini_ks(y, score, tmp_path / "g.png")
    assert out.exists() and out.stat().st_size > 0