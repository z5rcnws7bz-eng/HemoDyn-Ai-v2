"""
Automated verification tests for Extension Paper 2:
Carotid Ultrasound Inverse Hemodynamics & PGML Surrogate.
"""

from pathlib import Path
import sys

import numpy as np

_EXT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_EXT_SRC) not in sys.path:
    sys.path.insert(0, str(_EXT_SRC))

from carotid_inverse import (  # noqa: E402
    CarotidInversePGML,
    VelocityOnlyCarotidML,
    compute_recirculation_regime_index,
    compute_resistive_index,
    compute_throat_wss,
    compute_young_tsai_pressure_drop,
    estimate_nascet_physics_prior,
    evaluate_clinical_thresholds,
    generate_carotid_dus_cohort,
    regression_summary,
)


def test_young_tsai_monotonicity_and_cffr_bounds():
    """Pressure drop must increase monotonically with NASCET % and cFFR remain in [0, 1]."""
    nascet_grid = np.array([0.0, 30.0, 50.0, 70.0, 85.0])
    dp_v, dp_t, dp_tot, dp_mmhg, cffr = compute_young_tsai_pressure_drop(
        flow_rate_ml_s=4.8,
        d_distal_mm=5.0,
        nascet_pct=nascet_grid,
    )
    assert np.all(np.diff(dp_tot) > 0), "Total pressure drop must strictly increase with stenosis"
    assert np.all(dp_t >= 0) and np.all(dp_v > 0)
    # At 70%+, turbulent/Bernoulli losses dominate viscous losses
    assert dp_t[-1] > dp_v[-1]
    assert np.all((cffr >= 0.0) & (cffr <= 1.0))
    assert np.all(np.diff(cffr) <= 0), "Virtual cFFR must decrease as stenosis worsens"


def test_throat_wss_scales_inversely_with_diameter_cubed():
    """Peak WSS at 70% stenosis must exceed healthy baseline and cross 2.25 Pa VFI benchmark."""
    wss_healthy = float(compute_throat_wss(4.8, 5.0))
    wss_70 = float(compute_throat_wss(4.8, 5.0 * 0.30))
    assert wss_70 > wss_healthy
    assert wss_70 > 2.25


def test_physics_prior_bounds():
    """Analytical continuity prior must be bounded in [0, 95]% and monotonic in ratio."""
    priors = estimate_nascet_physics_prior(
        psv_ica_cm_s=np.array([70.0, 150.0, 260.0, 450.0]),
        psv_cca_cm_s=np.array([80.0, 80.0, 80.0, 80.0]),
    )
    assert np.all((priors >= 0.0) & (priors <= 95.0))
    assert np.all(np.diff(priors) >= 0)


def test_pgml_outperforms_sru_at_50pct_threshold():
    """
    On an out-of-sample cohort with realistic DUS confounders (contralateral
    compensation, angle error, calcification), CarotidInversePGML must achieve
    higher >=50% NASCET accuracy and Kappa than SRU 2003 (PSV>=125).
    """
    df_train = generate_carotid_dus_cohort(n_samples=900, seed=101)
    df_test = generate_carotid_dus_cohort(n_samples=400, seed=202)

    pgml = CarotidInversePGML().fit(df_train, df_train["nascet_true_pct"].values)
    vel_ml = VelocityOnlyCarotidML().fit(df_train, df_train["nascet_true_pct"].values)

    pgml_preds = pgml.predict(df_test)
    vel_preds = vel_ml.predict(df_test)

    reg = regression_summary(df_test["nascet_true_pct"].values, pgml_preds)
    assert reg["r2"] > 0.85, f"Expected strong R^2 on holdout, got {reg['r2']:.3f}"
    assert reg["rmse_pct"] < 8.0, f"Expected RMSE < 8%, got {reg['rmse_pct']:.3f}%"

    bench = evaluate_clinical_thresholds(df_test, pgml_preds=pgml_preds, vel_ml_preds=vel_preds)
    sru50 = bench[(bench["Method"] == "SRU 2003 (PSV>=125)") & (bench["Threshold"] == ">=50%")].iloc[0]
    pgml50 = bench[(bench["Method"] == "HemoDyn-AI Carotid PGML") & (bench["Threshold"] == ">=50%")].iloc[0]

    assert pgml50["Accuracy"] > sru50["Accuracy"]
    assert pgml50["Kappa"] > sru50["Kappa"]
    assert pgml50["Specificity"] > sru50["Specificity"]


def test_pulsatile_ri_recirculation_and_quantile_uq():
    """Verify pulsatile RI, recirculation regime index, and 90% UQ interval ordering."""
    ri = compute_resistive_index(np.array([120.0, 300.0]), np.array([30.0, 120.0]))
    assert np.all((ri >= 0.0) & (ri <= 1.0))

    rec = compute_recirculation_regime_index(np.array([200.0, 900.0]), np.array([20.0, 75.0]))
    assert rec[1] > rec[0]

    df_train = generate_carotid_dus_cohort(n_samples=600, seed=11)
    df_test = generate_carotid_dus_cohort(n_samples=200, seed=22)
    pgml = CarotidInversePGML().fit(df_train, df_train["nascet_true_pct"].values)
    uq = pgml.predict_with_uncertainty(df_test)

    assert np.all(uq["ci90_low"] <= uq["nascet_pred"])
    assert np.all(uq["nascet_pred"] <= uq["ci90_high"])
    assert np.mean(uq["ci90_width"]) > 0.0
    # Empirical coverage of CQR 90% PI should be >= 85% on synthetic holdout
    y_true = df_test["nascet_true_pct"].values
    coverage = np.mean((y_true >= uq["ci90_low"].values) & (y_true <= uq["ci90_high"].values))
    assert coverage >= 0.85, f"Expected >=85% CQR PI coverage, got {coverage:.2f}"


def test_bmode_lumen_extractor_and_cds_prototype():
    """Verify B-mode lumen diameter extraction and SaMD CDS prototype output."""
    from bmode_lumen_extractor import BModeLumenSegmenter, extract_lumen_diameter_from_mask

    # Synthetic 128x128 B-mode frame with a 60px-tall dark lumen (= 4.8 mm at 0.08 mm/px)
    rng = np.random.default_rng(7)
    img = rng.normal(0.75, 0.06, (128, 128))
    true_mask = np.zeros((128, 128), dtype=np.uint8)
    true_mask[34:94, 10:118] = 1
    img[true_mask == 1] = rng.normal(0.15, 0.05, np.sum(true_mask == 1))

    meas_gt = extract_lumen_diameter_from_mask(true_mask, pixel_spacing_mm=0.08)
    assert abs(meas_gt.mean_diameter_mm - 4.80) < 0.05

    seg = BModeLumenSegmenter().fit([img], [true_mask])
    _, meas_pred = seg.measure_lumen(img, pixel_spacing_mm=0.08)
    assert abs(meas_pred.mean_diameter_mm - 4.80) < 0.35

    app_dir = Path(__file__).resolve().parents[1] / "app"
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from cds_prototype import evaluate_patient

    out = evaluate_patient(
        {
            "psv_ica_cm_s": 195.0,
            "edv_ica_cm_s": 65.0,
            "psv_cca_cm_s": 80.0,
            "d_distal_mm": meas_pred.mean_diameter_mm,
        }
    )
    assert 0.0 <= out["nascet_pred_pct"] <= 99.0
    assert out["ci90_low_pct"] <= out["nascet_pred_pct"] <= out["ci90_high_pct"]
    assert 0.0 <= out["virtual_cffr"] <= 1.0
    assert out["throat_wss_pa"] > 0.0
    assert 0.0 <= out["composite_vulnerability_score"] <= 100.0


def test_improvements_1_to_4_end_to_end():
    """Verify waveform harmonics, inertial dP, GSM, morphed Jena cohort, and base64 B-mode CDS."""
    import base64
    import io
    from matplotlib import image as mpimg
    from bmode_lumen_extractor import compute_plaque_gsm
    from carotid_inverse import (
        build_jena_validation_cohort,
        compute_composite_stroke_risk,
        compute_unsteady_inertial_dp_mmhg,
        load_jena_joined_cohort,
        synthesize_doppler_waveform,
    )

    # 1. Waveform + tardus-parvus + inertial dP
    t_s, v_t, pi, h1, h2 = synthesize_doppler_waveform(
        np.array([110.0, 320.0]), np.array([30.0, 110.0]), np.array([25.0, 80.0])
    )
    assert len(t_s) == 64 and v_t.shape == (2, 64)
    assert np.all(pi > 0) and np.all(h1 > 0)
    dp_in = compute_unsteady_inertial_dp_mmhg(320.0, 110.0, 4.8, 80.0)
    assert float(dp_in) > 0.0

    # 2. Plaque GSM + composite stroke risk
    rng = np.random.default_rng(13)
    img = rng.normal(0.70, 0.05, (96, 96))
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[25:70, 8:88] = 1
    img[mask == 1] = rng.normal(0.12, 0.04, np.sum(mask == 1))
    gsm = compute_plaque_gsm(img, mask)
    assert 0.0 <= gsm <= 100.0
    score_hi, tier_hi = compute_composite_stroke_risk(75.0, 0.72, 9.0, plaque_gsm=18.0)
    score_lo, tier_lo = compute_composite_stroke_risk(25.0, 0.98, 1.1, plaque_gsm=70.0)
    assert score_hi > score_lo and tier_hi == "High-Risk Vulnerable" and tier_lo == "Low Risk"

    # 3. Joined Jena CFD cohort + morphed severe augmentation
    joined = load_jena_joined_cohort()
    assert len(joined) >= 130
    aug = build_jena_validation_cohort(include_morphed_severe=True, n_morphed_severe=60, seed=42)
    assert np.sum(aug["nascet_true_pct"] >= 70.0) >= 40

    # 4. Base64 B-mode PNG round-trip into CDS prototype
    buf = io.BytesIO()
    mpimg.imsave(buf, np.clip(img, 0.0, 1.0), cmap="gray", format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    app_dir = Path(__file__).resolve().parents[1] / "app"
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from cds_prototype import evaluate_patient

    res = evaluate_patient({"psv_ica_cm_s": 210.0, "edv_ica_cm_s": 70.0, "bmode_image_base64": b64})
    assert res["bmode_auto_extracted"] is True
    assert res["d_distal_used_mm"] > 1.0
