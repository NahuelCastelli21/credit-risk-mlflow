"""Charts to SEE the Gini and the KS of a score."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import metrics  # noqa: E402

BLUE, GRAY, RED = "#257de0", "#8a8a8a", "#d64545"


def plot_gini_ks(y, score, out: Path) -> Path:
    y, score = np.asarray(y), np.asarray(score)
    auc, gini, ks = metrics.auc(y, score), metrics.gini(y, score), metrics.ks(y, score)

    # --- KS: order clients from highest to lowest risk and accumulate bad and good payers
    order = np.argsort(-score)
    y_sorted, score_sorted = y[order], score[order]
    cum_bad = np.cumsum(y_sorted) / y_sorted.sum()
    cum_good = np.cumsum(1 - y_sorted) / (1 - y_sorted).sum()
    share = np.arange(1, len(y) + 1) / len(y)
    i = int(np.argmax(cum_bad - cum_good))  # position of the largest gap

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    # --- left panel: ROC curve (Gini)
    fpr, tpr, _ = roc_curve(y, score)
    ax[0].plot(fpr, tpr, color=BLUE, lw=2.5, label="Modelo")
    ax[0].plot([0, 1], [0, 1], color=GRAY, ls="--", label="Azar (Gini = 0)")
    ax[0].fill_between(fpr, fpr, tpr, color=BLUE, alpha=0.15)
    ax[0].set_title(f"Curva ROC   AUC = {auc:.3f}   Gini = {gini:.3f}")
    ax[0].set_xlabel("% de buenos pagadores marcados como riesgosos")
    ax[0].set_ylabel("% de morosos detectados")
    ax[0].legend(loc="lower right")

    # --- right panel: the two cumulative curves and their largest gap (KS)
    ax[1].plot(share, cum_bad, color=BLUE, lw=2.5, label="Morosos (acumulado)")
    ax[1].plot(share, cum_good, color=GRAY, lw=2.5, label="Buenos pagadores (acumulado)")
    ax[1].vlines(share[i], cum_good[i], cum_bad[i], color=RED, lw=3)
    ax[1].annotate(
        f"KS = {ks:.3f}\ncorte en el {share[i]:.0%} más riesgoso\n(score ≈ {score_sorted[i]:.3f})",
        xy=(share[i], (cum_bad[i] + cum_good[i]) / 2),
        xytext=(share[i] + 0.08, 0.35),
        arrowprops={"arrowstyle": "->", "color": RED},
        color=RED,
        fontsize=11,
    )
    ax[1].set_title("Curvas del KS")
    ax[1].set_xlabel("% de clientes evaluados (del más riesgoso al más seguro)")
    ax[1].set_ylabel("% acumulado")
    ax[1].legend(loc="lower right")

    for a in ax:
        a.xaxis.set_major_formatter(PercentFormatter(1.0))
        a.yaxis.set_major_formatter(PercentFormatter(1.0))
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out



def plot_decision(r: dict, out: Path) -> Path:
    cal, pol = r["calibration"], r["policies"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    top = float(cal.to_numpy().max()) * 1.05
    ax[0].plot([0, top], [0, top], color=GRAY, ls="--", label="Calibración perfecta")
    ax[0].plot(cal["pd_sin_recalibrar_%"], cal["npl_real_%"], marker="o", color=RED, lw=2, label="Sin recalibrar")
    ax[0].plot(cal["pd_recalibrada_%"], cal["npl_real_%"], marker="o", color=BLUE, lw=2, label="Recalibrado")
    ax[0].set_title("Calibración por decil (período de prueba)")
    ax[0].set_xlabel("PD predicha promedio (%)")
    ax[0].set_ylabel("Mora real (%)")
    ax[0].legend(loc="upper left")

    ax[1].plot(r["share"] * 100, r["cum"] / 1000, color=BLUE, lw=2.5)
    ax[1].axhline(0, color=GRAY, lw=1)
    colors = [GRAY, RED, BLUE, "#1a7f3c"]
    for (_, row), c in zip(pol.iterrows(), colors, strict=True):
        ax[1].scatter(row["aprobacion_%"], row["ganancia_total"] / 1000, s=90, color=c, zorder=3, label=row["politica"])
    ax[1].set_title("Ganancia según a cuántos clientes aprobás")
    ax[1].set_xlabel("% de solicitudes aprobadas (de la más segura a la más riesgosa)")
    ax[1].set_ylabel("Ganancia total (miles de USD)")
    ax[1].legend(loc="upper left", fontsize=9)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out



def plot_importance(imp, out: Path) -> Path:
    imp = imp.sort_values("caida_auc")
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.barh(imp["variable"], imp["caida_auc"], xerr=imp["desvio"], color=BLUE)
    ax.set_title("Importancia por permutación")
    ax.set_xlabel("Caída del AUC al desordenar la variable")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out