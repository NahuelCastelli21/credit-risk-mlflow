"""Command line: simulate, explore, train-baseline and compare."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import baseline, compare, decision, eda, experiments, explain, plots, simulate
from . import config as C


def _load(data: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = Path(data)
    return pd.read_csv(path / "loans.csv"), pd.read_csv(path / "truth.csv")


def _simulate(args) -> int:
    loans, truth = simulate.simulate(n=args.n, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    loans.to_csv(out / "loans.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    print(f"Listo: {len(loans):,} préstamos guardados en {out / 'loans.csv'}")
    print(f"       (la probabilidad verdadera está aparte, en {out / 'truth.csv'}: no es una variable del modelo)")
    return 0


def _explore(args) -> int:
    loans, truth = _load(args.data)
    print(eda.report(loans, truth))
    png = eda.plot(loans, Path(args.reports) / "eda.png")
    print(f"Gráficos guardados en {png}")
    return 0


def _train_baseline(args) -> int:
    loans, truth = _load(args.data)
    r = baseline.fit_baseline(loans, truth)
    print(baseline.report(r))
    png = plots.plot_gini_ks(r["y_test"], r["score_test"], Path(args.reports) / "baseline_gini_ks.png")
    print(f"Gráfico de Gini y KS guardado en {png}")
    return 0


def _compare(args) -> int:
    loans, truth = _load(args.data)
    print(compare.report(compare.run(loans, truth)))
    return 0

def _decide(args) -> int:
    loans, _ = _load(args.data)
    r = decision.run(loans)
    print(decision.report(r))
    png = plots.plot_decision(r, Path(args.reports) / "decision.png")
    print(f"Gráfico guardado en {png}")
    return 0

def _explain(args) -> int:
    loans, _ = _load(args.data)
    r = explain.run(loans)
    print(explain.report(r))
    png = plots.plot_importance(r["importance"], Path(args.reports) / "importance.png")
    print(f"Gráfico guardado en {png}")
    return 0

def _track(args) -> int:
    loans, _ = _load(args.data)
    print(experiments.report(experiments.run_all(loans, args.tracking_uri)))
    return 0

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="creditrisk", description="Credit risk scoring on a simulated portfolio.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="generate the simulated loan portfolio")
    s.add_argument("--n", type=int, default=C.N_LOANS)
    s.add_argument("--seed", type=int, default=C.SEED)
    s.add_argument("--out", default="data")
    s.set_defaults(func=_simulate)

    e = sub.add_parser("explore", help="first look at the data (tables and charts)")
    e.add_argument("--data", default="data")
    e.add_argument("--reports", default="reports")
    e.set_defaults(func=_explore)

    b = sub.add_parser("train-baseline", help="train the logistic regression baseline and print metrics")
    b.add_argument("--data", default="data")
    b.add_argument("--reports", default="reports")
    b.set_defaults(func=_train_baseline)

    c = sub.add_parser("compare", help="random vs temporal validation, logistic vs gradient boosting")
    c.add_argument("--data", default="data")
    c.set_defaults(func=_compare)

    d = sub.add_parser("decide", help="make decisions based on the model's predictions")
    d.add_argument("--data", default="data")
    d.add_argument("--reports", default="reports")
    d.set_defaults(func=_decide)
    x = sub.add_parser("explain", help="which variables drive the score (global and per client)")
    x.add_argument("--data", default="data")
    x.add_argument("--reports", default="reports")
    x.set_defaults(func=_explain)
    t = sub.add_parser("track", help="track experiments and version the model with MLflow")
    t.add_argument("--data", default="data")
    t.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    t.set_defaults(func=_track)
    args = p.parse_args(argv)
    return args.func(args)