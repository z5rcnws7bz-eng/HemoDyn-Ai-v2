"""
Full Extension Paper 2 Benchmark & Publication Figure Generator
=============================================================

Runs:
  1. Synthetic Clinical Discordance Benchmark (N=1200 train / N=500 holdout)
  2. External Zero-Shot Validation on Jena CTA+CFD Cohort (N=131 real + 80 morphed severe = 211)
  3. Saves summary CSV metrics and 4 high-resolution (300 DPI) manuscript figures.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_EXT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_EXT_ROOT / "src"))

from bmode_lumen_extractor import BModeLumenSegmenter, compute_plaque_gsm  # noqa: E402
from carotid_inverse import (  # noqa: E402
    CarotidInversePGML,
    VelocityOnlyCarotidML,
    build_jena_validation_cohort,
    compute_throat_wss,
    compute_unsteady_inertial_dp_mmhg,
    compute_young_tsai_pressure_drop,
    evaluate_clinical_thresholds,
    generate_carotid_dus_cohort,
    load_jena_joined_cohort,
    regression_summary,
    synthesize_doppler_waveform,
)

FIG_DIR = _EXT_ROOT / "figures"
RES_DIR = _EXT_ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Train PGML & Velocity-Only ML on synthetic discordance cohort
    # ------------------------------------------------------------------
    df_train = generate_carotid_dus_cohort(n_samples=1200, seed=42)
    df_hold = generate_carotid_dus_cohort(n_samples=500, seed=99)

    pgml = CarotidInversePGML().fit(df_train, df_train["nascet_true_pct"].values)
    vel_ml = VelocityOnlyCarotidML().fit(df_train, df_train["nascet_true_pct"].values)

    uq_hold = pgml.predict_with_uncertainty(df_hold)
    vel_hold = vel_ml.predict(df_hold)

    reg_hold_pgml = regression_summary(df_hold["nascet_true_pct"].values, uq_hold["nascet_pred"].values)
    reg_hold_vel = regression_summary(df_hold["nascet_true_pct"].values, vel_hold)
    cov_hold = float(
        (
            (df_hold["nascet_true_pct"].values >= uq_hold["ci90_low"].values)
            & (df_hold["nascet_true_pct"].values <= uq_hold["ci90_high"].values)
        ).mean()
    )
    bench_hold = evaluate_clinical_thresholds(
        df_hold, pgml_preds=uq_hold["nascet_pred"].values, vel_ml_preds=vel_hold
    )
    bench_hold.to_csv(RES_DIR / "synthetic_holdout_thresholds.csv", index=False)

    # ------------------------------------------------------------------
    # 2. External validation on Jena CTA+CFD cohort (131 real + 80 morphed)
    # ------------------------------------------------------------------
    jena_real_only = build_jena_validation_cohort(include_morphed_severe=False, seed=42)
    uq_jena_real = pgml.predict_with_uncertainty(jena_real_only)
    reg_jena_real = regression_summary(
        jena_real_only["nascet_true_pct"].values, uq_jena_real["nascet_pred"].values
    )
    cov_jena_real = float(
        (
            (jena_real_only["nascet_true_pct"].values >= uq_jena_real["ci90_low"].values)
            & (jena_real_only["nascet_true_pct"].values <= uq_jena_real["ci90_high"].values)
        ).mean()
    )

    jena_aug = build_jena_validation_cohort(include_morphed_severe=True, n_morphed_severe=80, seed=42)
    uq_jena_aug = pgml.predict_with_uncertainty(jena_aug)
    vel_jena_aug = vel_ml.predict(jena_aug)
    reg_jena_aug_pgml = regression_summary(jena_aug["nascet_true_pct"].values, uq_jena_aug["nascet_pred"].values)
    reg_jena_aug_vel = regression_summary(jena_aug["nascet_true_pct"].values, vel_jena_aug)
    cov_jena_aug = float(
        (
            (jena_aug["nascet_true_pct"].values >= uq_jena_aug["ci90_low"].values)
            & (jena_aug["nascet_true_pct"].values <= uq_jena_aug["ci90_high"].values)
        ).mean()
    )
    bench_jena_aug = evaluate_clinical_thresholds(
        jena_aug, pgml_preds=uq_jena_aug["nascet_pred"].values, vel_ml_preds=vel_jena_aug
    )
    bench_jena_aug.to_csv(RES_DIR / "jena_augmented_thresholds.csv", index=False)

    joined = load_jena_joined_cohort()

    print("=== HOLDOUT BENCHMARK (N=500) ===")
    print("PGML:", reg_hold_pgml, "CQR_cov:", round(cov_hold, 4), "Mean_CI_width:", round(float(uq_hold["ci90_width"].mean()), 2))
    print("VelOnly:", reg_hold_vel)
    print(bench_hold.to_string(index=False))
    print("\n=== JENA REAL ONLY (N=131) ===")
    print("PGML:", reg_jena_real, "CQR_cov:", round(cov_jena_real, 4), "Flagged:", int(uq_jena_real["straddles_50_or_70"].sum()))
    print("\n=== JENA AUGMENTED (N=211: 131 real + 80 morphed severe) ===")
    print("PGML:", reg_jena_aug_pgml, "CQR_cov:", round(cov_jena_aug, 4), "Flagged:", int(uq_jena_aug["straddles_50_or_70"].sum()))
    print("VelOnly:", reg_jena_aug_vel)
    print(bench_jena_aug.to_string(index=False))

    # ------------------------------------------------------------------
    # Figure 1: Young-Tsai Steady + Unsteady Inertial dP & Doppler Waveforms
    # ------------------------------------------------------------------
    nascet = np.linspace(0, 88, 177)
    dp_v, dp_t, _, dp_mmhg, cffr = compute_young_tsai_pressure_drop(4.8, 5.0, nascet)
    dp_in = compute_unsteady_inertial_dp_mmhg(
        68.0 / np.maximum((1.0 - nascet / 100.0) ** 1.56, 0.03),
        20.0 / np.maximum((1.0 - nascet / 100.0) ** 1.56, 0.03),
        5.0,
        nascet,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(nascet, dp_v / 133.322, "--", label="Viscous (Poiseuille)")
    axes[0].plot(nascet, dp_t / 133.322, "-.", label="Turbulent / Bernoulli")
    axes[0].plot(nascet, dp_in, ":", lw=1.8, label="Unsteady Inertial (dQ/dt)")
    axes[0].plot(nascet, dp_mmhg + dp_in, lw=2.2, color="#111111", label="Total Young-Tsai ΔP")
    axes[0].axvline(50, color="#d97706", ls="--", alpha=0.8, label="50% / 70% NASCET")
    axes[0].axvline(70, color="#dc2626", ls="--", alpha=0.8)
    axes[0].set_ylim(0, 65)
    axes[0].set_xlabel("NASCET Stenosis (%)")
    axes[0].set_ylabel("Transstenotic Pressure Drop ΔP (mmHg)")
    axes[0].set_title("A. Young-Tsai Pressure Drop Decomposition")
    axes[0].legend(fontsize=8)

    t_s, v_mild, _, _, _ = synthesize_doppler_waveform(110.0, 32.0, 25.0)
    _, v_mod, _, _, _ = synthesize_doppler_waveform(185.0, 58.0, 58.0)
    _, v_sev, _, _, _ = synthesize_doppler_waveform(340.0, 125.0, 82.0)
    axes[1].plot(t_s, v_mild, lw=2.0, label="25% Mild (PSV 110 cm/s)")
    axes[1].plot(t_s, v_mod, lw=2.0, label="58% Moderate (PSV 185 cm/s)")
    axes[1].plot(t_s, v_sev, lw=2.0, label="82% Severe + Tardus-Parvus")
    axes[1].set_xlabel("Cardiac Cycle Time (s)")
    axes[1].set_ylabel("ICA Doppler Envelope v(t) (cm/s)")
    axes[1].set_title("B. Pulsatile Waveform & Tardus-Parvus Damping")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_young_tsai_and_waveform_physics.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 2: Real Jena 131-Bifurcation 3D CFD Progression
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].scatter(joined["nascet_pct"], joined["cfd_vel_max_m_s"], alpha=0.75, s=28, color="#2563eb")
    axes[0].axvline(50, color="#d97706", ls="--", label="50% NASCET")
    axes[0].axvline(70, color="#dc2626", ls="--", label="70% NASCET")
    axes[0].set_xlabel("CTA NASCET Stenosis (%)")
    axes[0].set_ylabel("3D CFD Peak Velocity (m/s)")
    axes[0].set_title(f"A. Jena 3D CFD Peak Velocity (N={len(joined)})")
    axes[0].legend(fontsize=8)

    valid_wss = joined.dropna(subset=["cfd_wss_max_pa"])
    axes[1].scatter(valid_wss["nascet_pct"], valid_wss["cfd_dp_pa"] / 133.322, alpha=0.75, s=28, color="#0f766e")
    axes[1].axvline(50, color="#d97706", ls="--")
    axes[1].axvline(70, color="#dc2626", ls="--")
    axes[1].set_xlabel("CTA NASCET Stenosis (%)")
    axes[1].set_ylabel("3D CFD ΔP (mmHg)")
    axes[1].set_title("B. Jena 3D CFD Translesional Pressure Drop")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_jena_real_cfd_progression.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 3: SRU 2003 vs IAC 2021 vs PGML on Jena Augmented Cohort
    # ------------------------------------------------------------------
    sub50 = bench_jena_aug[bench_jena_aug["Threshold"] == ">=50%"]
    methods = sub50["Method"].tolist()
    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(x - w, sub50["Accuracy"], w, label="Accuracy", color="#2563eb")
    ax.bar(x, sub50["Specificity"], w, label="Specificity", color="#059669")
    ax.bar(x + w, sub50["Kappa"], w, label="Cohen's κ", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Diagnostic Performance at >=50% NASCET Threshold (Jena Augmented Cohort, N=211)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_sru_iac_pgml_threshold_comparison.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 4: CQR 90% Uncertainty Intervals & B-Mode Lumen/GSM Demo
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    y_t = jena_aug["nascet_true_pct"].values
    y_p = uq_jena_aug["nascet_pred"].values
    err_lo = y_p - uq_jena_aug["ci90_low"].values
    err_hi = uq_jena_aug["ci90_high"].values - y_p
    flagged = uq_jena_aug["straddles_50_or_70"].values

    axes[0].errorbar(y_t[~flagged], y_p[~flagged], yerr=[err_lo[~flagged], err_hi[~flagged]],
                     fmt="o", ms=3.5, alpha=0.55, elinewidth=0.9, color="#2563eb", label="Clear of Boundary")
    axes[0].errorbar(y_t[flagged], y_p[flagged], yerr=[err_lo[flagged], err_hi[flagged]],
                     fmt="s", ms=4.5, alpha=0.9, elinewidth=1.3, color="#dc2626", label="Borderline Flagged (CTA/MRA)")
    axes[0].plot([0, 95], [0, 95], "k--", lw=1.2)
    axes[0].axhline(50, color="#d97706", ls=":", lw=1.0)
    axes[0].axhline(70, color="#dc2626", ls=":", lw=1.0)
    axes[0].set_xlabel("Ground-Truth CTA NASCET (%)")
    axes[0].set_ylabel("PGML Predicted NASCET (%) ± 90% CQR CI")
    axes[0].set_title(f"A. Jena External Validation (R²={reg_jena_aug_pgml['r2']:.3f}, Cov={cov_jena_aug:.1%})")
    axes[0].legend(fontsize=8)

    rng = np.random.default_rng(13)
    img = rng.normal(0.70, 0.05, (96, 96))
    gt_mask = np.zeros((96, 96), dtype=np.uint8)
    gt_mask[25:70, 8:88] = 1
    img[gt_mask == 1] = rng.normal(0.12, 0.04, np.sum(gt_mask == 1))
    seg = BModeLumenSegmenter().fit([img], [gt_mask])
    pred_mask, meas = seg.measure_lumen(img, pixel_spacing_mm=0.08)
    gsm = compute_plaque_gsm(img, pred_mask)
    axes[1].imshow(img, cmap="gray")
    axes[1].contour(pred_mask, levels=[0.5], colors="#22c55e", linewidths=1.8)
    axes[1].set_title(f"B. B-Mode Lumen & GSM (D={meas.mean_diameter_mm:.2f} mm, GSM={gsm:.1f})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_cqr_uncertainty_and_bmode_gsm.png", dpi=300)
    plt.close()
    print(f"Saved 4 publication figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
