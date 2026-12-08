"""First look at the portfolio: what the data says before any model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from . import config as C  # noqa: E402


def _rate_table(df: pd.DataFrame, by, label: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[C.TARGET].agg(loans="size", npl_rate="mean")
    g["npl_rate"] = (g["npl_rate"] * 100).round(2)
    g.index.name = label
    return g


def summarize(loans: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Numbers used by the printed report (and by the tests)."""
    out = {
        "n": len(loans),
        "npl_rate": float(loans[C.TARGET].mean()),
        "n_npl": int(loans[C.TARGET].sum()),
        "oracle_auc": float(roc_auc_score(loans[C.TARGET], truth["true_pd"])),
        "missing_pct": (loans.isna().mean() * 100).round(2).loc[lambda s: s > 0].to_dict(),
    }
    out["npl_when_history_missing"] = float(loans.loc[loans["credit_history_months"].isna(), C.TARGET].mean())
    out["npl_when_history_present"] = float(loans.loc[loans["credit_history_months"].notna(), C.TARGET].mean())
    return out


def report(loans: pd.DataFrame, truth: pd.DataFrame) -> str:
    s = summarize(loans, truth)
    df = loans.copy()
    df["quarter"] = pd.PeriodIndex(df["origination_month"], freq="M").asfreq("Q").astype(str)
    df["dti_band"] = pd.qcut(df["dti"], 5, duplicates="drop")
    df["utilization_band"] = pd.qcut(df["utilization"], 5, duplicates="drop")
    parts = [
        "=" * 64,
        "1) TAMAÑO Y TASA DE NPL",
        f"   préstamos: {s['n']:,}   |   NPL (90+ días de atraso en 12 meses): {s['n_npl']:,} = {s['npl_rate']:.2%}",
        "",
        "2) NPL POR TRIMESTRE DE ORIGINACIÓN",
        _rate_table(df, "quarter", "trimestre").to_string(),
        "",
        "3) NPL POR CANAL",
        _rate_table(df, "channel", "canal").to_string(),
        "",
        "4) NPL POR QUINTIL DE DTI (deuda / ingreso)",
        _rate_table(df, "dti_band", "dti").to_string(),
        "",
        "5) NPL POR QUINTIL DE UTILIZACIÓN",
        _rate_table(df, "utilization_band", "utilización").to_string(),
        "",
        "6) VALORES FALTANTES (% de filas)",
        "   " + ", ".join(f"{k}: {v}%" for k, v in s["missing_pct"].items()),
        f"   NPL si falta historial crediticio: {s['npl_when_history_missing']:.2%}"
        f"   vs. si lo tiene: {s['npl_when_history_present']:.2%}",
        "",
        "7) TECHO TEÓRICO DEL MODELO",
        f"   AUC usando la probabilidad verdadera: {s['oracle_auc']:.3f}",
        "   (ningún modelo con estas variables debería superarlo de forma sostenida)",
        "=" * 64,
    ]
    return "\n".join(parts)


def plot(loans: pd.DataFrame, out: Path) -> Path:
    df = loans.copy()
    df["dti_band"] = pd.qcut(df["dti"], 10, duplicates="drop")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    monthly = df.groupby("origination_month")[C.TARGET].mean() * 100
    ax[0].plot(range(len(monthly)), monthly.values, marker="o", color="#257de0")
    ax[0].set_xticks(range(0, len(monthly), 3), monthly.index[::3], rotation=45)
    ax[0].set_title("NPL por mes de originación (%)")
    dti = df.groupby("dti_band", observed=True)[C.TARGET].mean() * 100
    ax[1].bar(range(len(dti)), dti.values, color="#257de0")
    ax[1].set_title("NPL por decil de DTI (%)")
    ax[1].set_xlabel("decil de DTI (1 = menor deuda)")
    ax[1].set_xticks(range(len(dti)), range(1, len(dti) + 1))
    ch = df.groupby("channel")[C.TARGET].mean() * 100
    ax[2].bar(ch.index, ch.values, color="#8a8a8a")
    ax[2].set_title("NPL por canal (%)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
