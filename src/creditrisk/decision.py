"""Step 4: recalibrate probabilities with recent data and choose the approval cutoff by profit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import baseline, calibration, economics, metrics
from . import config as C

TRAIN_END = "2025-07"  # model trained on loans originated before this month
CALIB_END = "2025-10"  # recalibrated on Jul-Sep 2025, tested on Oct-Dec 2025


def split_three(loans: pd.DataFrame):
    month = pd.PeriodIndex(loans["origination_month"], freq="M")
    train = loans[month < pd.Period(TRAIN_END)]
    calib = loans[(month >= pd.Period(TRAIN_END)) & (month < pd.Period(CALIB_END))]
    test = loans[month >= pd.Period(CALIB_END)]
    return train, calib, test


def run(loans: pd.DataFrame, build=baseline.build_pipeline) -> dict:
    num, cat = baseline.feature_columns(loans)
    cols = num + cat
    train, calib, test = split_three(loans)

    pipe = build(num, cat).fit(train[cols], train[C.TARGET])
    s_cal = pipe.predict_proba(calib[cols])[:, 1]
    s_te = pipe.predict_proba(test[cols])[:, 1]
    recal = calibration.Recalibrator().fit(s_cal, calib[C.TARGET])
    p_te = recal.predict(s_te)
    y = test[C.TARGET].to_numpy()

    cut = economics.breakeven_pd()
    share, cum = economics.profit_curve(y, p_te)
    best_cut = float(np.sort(p_te)[int(np.argmax(cum))])
    policies = pd.DataFrame(
        [
            economics.policy_row("aprobar a todos", y, np.ones(len(y), dtype=bool)),
            economics.policy_row(f"corte {cut:.1%} sin recalibrar", y, s_te < cut),
            economics.policy_row(f"corte {cut:.1%} recalibrado", y, p_te < cut),
            economics.policy_row("mejor corte posible (mira el test)", y, p_te <= best_cut),
        ]
    )
    before, after = calibration.calibration_table(y, s_te), calibration.calibration_table(y, p_te)
    a, b = recal.intercept_slope
    return {
        "n_train": len(train),
        "n_calib": len(calib),
        "n_test": len(test),
        "npl_real": float(y.mean()) * 100,
        "mean_before": float(s_te.mean()) * 100,
        "mean_after": float(p_te.mean()) * 100,
        "brier_before": calibration.brier(y, s_te),
        "brier_after": calibration.brier(y, p_te),
        "auc_before": metrics.auc(y, s_te),
        "auc_after": metrics.auc(y, p_te),
        "intercept": a,
        "slope": b,
        "calibration": pd.DataFrame(
            {
                "pd_sin_recalibrar_%": before["pd_predicha"],
                "pd_recalibrada_%": after["pd_predicha"],
                "npl_real_%": before["npl_real"],
            }
        ),
        "policies": policies,
        "share": share,
        "cum": cum,
                "ks": metrics.ks(y, p_te),
        "pipeline": pipe,
        "recalibrator": recal,
        "cols": cols,
        "y_test": y,
        "p_test": p_te,
    }


def report(r: dict) -> str:
    g, loss = C.PROFIT_GOOD, C.LOSS_DEFAULT
    lines = [
        "=" * 76,
        f"DATOS: entrenamiento {r['n_train']:,} (hasta jun-2025) | recalibración {r['n_calib']:,} (jul-sep 2025)"
        f" | prueba {r['n_test']:,} (oct-dic 2025)",
        "",
        "1) CALIBRACIÓN EN PRUEBA",
        f"   mora real: {r['npl_real']:.2f}%",
        f"   PD media predicha   sin recalibrar: {r['mean_before']:.2f}%   recalibrada: {r['mean_after']:.2f}%",
        f"   Brier (menor es mejor)   sin recalibrar: {r['brier_before']:.4f}   recalibrada: {r['brier_after']:.4f}",
        f"   AUC   sin recalibrar: {r['auc_before']:.3f}   recalibrada: {r['auc_after']:.3f}"
        "   (recalibrar no cambia el orden)",
        f"   Ajuste: logit(p_nueva) = {r['intercept']:.2f} + {r['slope']:.2f} * logit(p_vieja)",
        "",
        "   Por decil de riesgo (1 = más seguros):",
        r["calibration"].to_string(),
        "",
        "2) PUNTO DE EQUILIBRIO",
        f"   ganancia por préstamo bueno: USD {g:.0f} | pérdida por préstamo en NPL: USD {loss:.0f}",
        f"   conviene aprobar si PD < {g:.0f} / ({g:.0f} + {loss:.0f}) = {economics_cut():.2%}",
        "",
        "3) POLÍTICAS (ganancia realizada en el período de prueba)",
        r["policies"].to_string(index=False),
        "=" * 76,
    ]
    return "\n".join(lines)


def economics_cut() -> float:
    return economics.breakeven_pd()

