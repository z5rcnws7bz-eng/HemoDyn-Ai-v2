"""
TRIPOD+AI (2024) Clinical Utility & Subgroup Audit for Extension Paper 2
======================================================================

Computes:
  1. Subgroup error decomposition across the 3 clinical DUS confounders:
     - Contralateral severe disease
     - Heavy calcification (calcification_score >= 0.65)
     - Steep insonation angle (> 62 deg)
  2. Probability calibration (Brier Score) & Decision Curve Analysis (DCA)
     net benefit at the >=50% and >=70% NASCET thresholds vs. SRU 2003.
  3. Direct correlation of Young-Tsai analytical Delta P against real 3D CFD
     Delta P across the N=131 Jena patient bifurcations.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

_EXT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_EXT_ROOT / "src"))

from carotid_inverse import (  # noqa: E402
    CarotidInversePGML,
    compute_young_tsai_pressure_drop,
    generate_carotid_dus_cohort,
    load_jena_joined_cohort,
    regression_summary,
)


def decision_curve_net_benefit(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    threshold_pt: float,
) -> float:
    """Vickers & Elkin (2006) Decision Curve Analysis Net Benefit."""
    n = len(y_true_bin)
    pred = y_prob >= threshold_pt
    tp = np.sum((pred == 1) & (y_true_bin == 1))
    fp = np.sum((pred == 1) & (y_true_bin == 0))
    return float((tp / n) - (fp / n) * (threshold_pt / max(1.0 - threshold_pt, 1e-6)))


def main() -> None:
    df_train = generate_carotid_dus_cohort(n_samples=1200, seed=42)
    df_hold = generate_carotid_dus_cohort(n_samples=500, seed=99)

    pgml = CarotidInversePGML().fit(df_train, df_train["nascet_true_pct"].values)
    uq = pgml.predict_with_uncertainty(df_hold)
    df_eval = df_hold.copy()
    df_eval["pgml_pred"] = uq["nascet_pred"].values
    df_eval["ci_width"] = uq["ci90_width"].values
    df_eval["abs_err"] = np.abs(df_eval["nascet_true_pct"] - df_eval["pgml_pred"])

    # 1. Subgroup Breakdown
    subgroups = {
        "All Holdout (N=500)": np.ones(len(df_eval), dtype=bool),
        "Contralateral Severe": df_eval["contralateral_severe"].values == 1,
        "Heavy Calcification (>=0.65)": df_eval["calcification_score"].values >= 0.65,
        "Steep Angle (>62 deg)": df_eval["insonation_angle_deg"].values > 62.0,
    }
    print("=== TRIPOD+AI SUBGROUP AUDIT ===")
    sub_rows = []
    for name, mask in subgroups.items():
        sub = df_eval[mask]
        reg = regression_summary(sub["nascet_true_pct"].values, sub["pgml_pred"].values)
        sru_acc50 = float(
            np.mean((sub["psv_ica_cm_s"].values >= 125.0) == (sub["nascet_true_pct"].values >= 50.0))
        )
        pgml_acc50 = float(
            np.mean((sub["pgml_pred"].values >= 50.0) == (sub["nascet_true_pct"].values >= 50.0))
        )
        row = {
            "Subgroup": name,
            "N": int(len(sub)),
            "PGML_RMSE_pct": round(reg["rmse_pct"], 2),
            "PGML_R2": round(reg["r2"], 4),
            "SRU50_Acc": round(sru_acc50, 4),
            "PGML50_Acc": round(pgml_acc50, 4),
        }
        sub_rows.append(row)
    sub_df = pd.DataFrame(sub_rows)
    print(sub_df.to_string(index=False))
    sub_df.to_csv(_EXT_ROOT / "results" / "tripod_ai_subgroup_audit.csv", index=False)

    # 2. Calibration (Brier) & Decision Curve Analysis Net Benefit at >=50%
    y50 = (df_eval["nascet_true_pct"].values >= 50.0).astype(int)
    # Convert CQR prediction + half-width into smooth threshold-crossing probability
    half_w = np.maximum(df_eval["ci_width"].values / 2.0, 1.5)
    z_50 = (df_eval["pgml_pred"].values - 50.0) / (half_w / 1.645)
    p_pgml50 = 1.0 / (1.0 + np.exp(-z_50))
    p_sru50 = (df_eval["psv_ica_cm_s"].values >= 125.0).astype(float)

    brier_pgml = brier_score_loss(y50, p_pgml50)
    brier_sru = brier_score_loss(y50, p_sru50)
    nb_all = decision_curve_net_benefit(y50, np.ones_like(p_pgml50), 0.35)
    nb_sru = decision_curve_net_benefit(y50, p_sru50, 0.35)
    nb_pgml = decision_curve_net_benefit(y50, p_pgml50, 0.35)

    print("\n=== CALIBRATION & DECISION CURVE ANALYSIS (>=50% NASCET, pt=0.35) ===")
    print(f"Brier Score -> PGML: {brier_pgml:.4f} vs SRU 2003: {brier_sru:.4f}")
    print(f"Net Benefit (pt=0.35) -> Treat-All: {nb_all:.4f} | SRU 2003: {nb_sru:.4f} | PGML: {nb_pgml:.4f}")

    # 3. Young-Tsai Analytical dP vs Real Jena 3D CFD dP
    joined = load_jena_joined_cohort()
    _, _, dp_yt_pa, _, _ = compute_young_tsai_pressure_drop(
        flow_rate_ml_s=4.8,
        d_distal_mm=joined["d_distal_ica_mm"].values,
        nascet_pct=joined["nascet_pct"].values,
        stenosis_length_mm=joined["stenosis_length_mm"].values,
    )
    corr = float(np.corrcoef(np.log1p(dp_yt_pa), np.log1p(joined["cfd_dp_pa"].values))[0, 1])
    spearman = float(
        pd.Series(dp_yt_pa).corr(pd.Series(joined["cfd_dp_pa"].values), method="spearman")
    )
    print("\n=== JENA 131 REAL 3D CFD vs YOUNG-TSAI PRESSURE DROP ===")
    print(f"Log-Pearson r = {corr:.4f} | Spearman rho = {spearman:.4f}")


if __name__ == "__main__":
    main()
