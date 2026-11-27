"""
Carotid Ultrasound-to-NASCET Inverse Hemodynamics & PGML Surrogate
==================================================================

Extends HemoDyn-AI v2 (`hemodyn.physics`) with:
  1. Young-Tsai (1973) transstenotic pressure drop (Delta P), virtual Carotid
     Fractional Flow Reserve (cFFR), and throat Wall Shear Stress (WSS).
  2. Continuity-based analytical NASCET physics prior from Duplex Ultrasound
     velocities (PSV_ICA, PSV_CCA, ICA/CCA ratio).
  3. CarotidInversePGML: Physics-Guided Residual Machine Learning surrogate
     learning Delta_s = s_NASCET - s_physics to correct DUS-CTA discordance
     (contralateral compensation, Doppler angle error, calcification noise).
  4. Benchmark comparing SRU (2003), IAC (2021), Velocity-Only ML, and PGML
     at the 50% and 70% NASCET clinical thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

# Allow importing core `hemodyn` package from repo root
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from hemodyn.physics import (  # noqa: E402
    DEFAULT_BLOOD_DENSITY,
    DEFAULT_DYNAMIC_VISCOSITY,
    compute_reynolds_number,
    compute_womersley_number,
)

# Physical constants in SI for Young-Tsai & WSS calculations
RHO_SI = DEFAULT_BLOOD_DENSITY * 1e6  # 1.06e-3 g/mm^3 -> 1060.0 kg/m^3
MU_SI = DEFAULT_DYNAMIC_VISCOSITY     # 0.004 Pa*s
PA_PER_MMHG = 133.322387415           # Conversion factor: 1 mmHg = 133.322 Pa


@dataclass(frozen=True)
class CarotidHemodynamicResult:
    """Container for functional hemodynamic outputs across a carotid stenosis."""

    nascet_pct: float
    delta_p_viscous_pa: float
    delta_p_turbulent_pa: float
    delta_p_total_pa: float
    delta_p_mmhg: float
    virtual_cffr: float
    throat_wss_pa: float
    throat_reynolds: float


def compute_throat_wss(
    flow_rate_ml_s: np.ndarray | float,
    throat_diameter_mm: np.ndarray | float,
    mu_pa_s: float = MU_SI,
) -> np.ndarray:
    """
    Computes Poiseuille-based peak Wall Shear Stress (Pa) at the stenosis throat:

        tau_w = (32 * mu * Q) / (pi * D_s^3)

    Parameters
    ----------
    flow_rate_ml_s : float or np.ndarray
        Volumetric blood flow rate in mL/s.
    throat_diameter_mm : float or np.ndarray
        Minimum residual lumen diameter in mm.
    mu_pa_s : float
        Dynamic viscosity in Pa*s (default 0.004 Pa*s).

    Returns
    -------
    np.ndarray
        Wall shear stress in Pascals (Pa).
    """
    q_m3_s = np.asarray(flow_rate_ml_s, dtype=np.float64) * 1e-6
    d_m = np.maximum(np.asarray(throat_diameter_mm, dtype=np.float64) * 1e-3, 1e-5)
    return (32.0 * mu_pa_s * q_m3_s) / (np.pi * (d_m ** 3))


def compute_young_tsai_pressure_drop(
    flow_rate_ml_s: np.ndarray | float,
    d_distal_mm: np.ndarray | float,
    nascet_pct: np.ndarray | float,
    stenosis_length_mm: np.ndarray | float = 10.0,
    proximal_map_mmhg: float = 90.0,
    k_v: float = 8.0 * np.pi,
    k_t: float = 1.52,
    rho_kg_m3: float = RHO_SI,
    mu_pa_s: float = MU_SI,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes steady/peak-systolic Young-Tsai (1973) transstenotic pressure drop:

        Delta P = K_v * mu * (L_s / A_s^2) * Q
                + K_t * (rho / 2) * (1/A_s - 1/A_0)^2 * |Q| * Q

    Returns
    -------
    dp_viscous_pa, dp_turbulent_pa, dp_total_pa, dp_mmhg, virtual_cffr
    """
    q_m3_s = np.asarray(flow_rate_ml_s, dtype=np.float64) * 1e-6
    d0_m = np.maximum(np.asarray(d_distal_mm, dtype=np.float64) * 1e-3, 1e-4)
    s_frac = np.clip(np.asarray(nascet_pct, dtype=np.float64) / 100.0, 0.0, 0.98)
    ds_m = np.maximum(d0_m * (1.0 - s_frac), 1e-5)
    ls_m = np.asarray(stenosis_length_mm, dtype=np.float64) * 1e-3

    a0 = np.pi * ((d0_m / 2.0) ** 2)
    a_s = np.pi * ((ds_m / 2.0) ** 2)

    dp_visc = k_v * mu_pa_s * (ls_m / (a_s ** 2)) * q_m3_s
    dp_turb = k_t * 0.5 * rho_kg_m3 * ((1.0 / a_s - 1.0 / a0) ** 2) * np.abs(q_m3_s) * q_m3_s
    dp_total = dp_visc + dp_turb
    dp_mmhg = dp_total / PA_PER_MMHG
    virtual_cffr = np.clip(1.0 - (dp_mmhg / proximal_map_mmhg), 0.0, 1.0)

    return dp_visc, dp_turb, dp_total, dp_mmhg, virtual_cffr


def estimate_nascet_physics_prior(
    psv_ica_cm_s: np.ndarray | float,
    psv_cca_cm_s: np.ndarray | float,
    flow_split_ica_cca: float = 0.72,
) -> np.ndarray:
    """
    Analytical mass-continuity NASCET prior from Duplex Ultrasound velocities.

    Under steady continuity Q_ICA = k_split * Q_CCA = v_throat * A_throat:
        A_s / A_0 ≈ 1 / max(1.0, (PSV_ICA / PSV_CCA) / k_split_eff)
        NASCET_% = 100 * (1 - sqrt(A_s / A_0))

    This prior is monotonically bounded in [0, 95]% and provides a physically
    consistent anchor even before ML residual correction.
    """
    v_ica = np.maximum(np.asarray(psv_ica_cm_s, dtype=np.float64), 1.0)
    v_cca = np.maximum(np.asarray(psv_cca_cm_s, dtype=np.float64), 1.0)
    ratio = v_ica / v_cca

    # Effective velocity ratio relative to healthy baseline (~1.05 in distal ICA vs CCA)
    area_ratio = np.clip(flow_split_ica_cca / np.maximum(ratio, flow_split_ica_cca), 0.0025, 1.0)
    nascet_prior = 100.0 * (1.0 - np.sqrt(area_ratio))
    return np.clip(nascet_prior, 0.0, 95.0)


FEATURE_COLUMNS = [
    "psv_ica_cm_s",
    "edv_ica_cm_s",
    "psv_cca_cm_s",
    "ica_cca_ratio",
    "resistive_index",
    "pulsatility_index",
    "waveform_h1_ratio",
    "waveform_h2_ratio",
    "dp_inertial_mmhg",
    "d_distal_mm",
    "contralateral_severe",
    "calcification_score",
    "insonation_angle_deg",
    "nascet_phys_prior",
    "reynolds_proxy",
    "recirculation_index",
    "womersley_alpha",
]


def synthesize_doppler_waveform(
    psv_cm_s: np.ndarray | float,
    edv_cm_s: np.ndarray | float,
    nascet_hint_pct: np.ndarray | float = 40.0,
    n_steps: int = 64,
    period_s: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesizes a physiological carotid Doppler velocity envelope v(t) over one
    cardiac cycle (T = 0.8 s, 75 bpm) incorporating systolic upstroke, dicrotic
    notch, diastolic runoff, and tardus-parvus systolic blunting at high grades.

    Returns
    -------
    t_s : (n_steps,) time grid in seconds
    v_t : (..., n_steps) velocity envelope in cm/s
    pulsatility_index : Gosling PI = (PSV - EDV) / V_mean
    h1_ratio : fundamental Fourier harmonic magnitude / DC mean
    h2_ratio : second Fourier harmonic magnitude / DC mean
    """
    psv = np.maximum(np.asarray(psv_cm_s, dtype=np.float64), 1.0)
    edv = np.maximum(np.asarray(edv_cm_s, dtype=np.float64), 0.5)
    sten = np.clip(np.asarray(nascet_hint_pct, dtype=np.float64) / 100.0, 0.0, 0.95)

    t_norm = np.linspace(0.0, 1.0, n_steps, endpoint=False)
    t_s = t_norm * period_s

    # Tardus-parvus systolic peak delay & broadening for severe lesions (>65%)
    t_peak = 0.16 + 0.09 * np.maximum(0.0, (sten - 0.55) / 0.40)
    width_sys = 0.075 + 0.045 * np.maximum(0.0, (sten - 0.55) / 0.40)

    t_b = t_norm[None, :] if psv.ndim > 0 else t_norm
    tp = t_peak[..., None] if psv.ndim > 0 else t_peak
    ws = width_sys[..., None] if psv.ndim > 0 else width_sys

    systolic_pulse = np.exp(-0.5 * ((t_b - tp) / ws) ** 2)
    dicrotic_wave = 0.28 * np.exp(-0.5 * ((t_b - (tp + 0.19)) / 0.07) ** 2)
    diastolic_decay = np.exp(-2.2 * np.maximum(0.0, t_b - tp))

    shape = np.clip(0.82 * systolic_pulse + dicrotic_wave + 0.22 * diastolic_decay, 0.0, 1.0)
    # Normalize shape so peak = 1 and end-diastole = 0
    s_min = shape.min(axis=-1, keepdims=True)
    s_max = np.maximum(shape.max(axis=-1, keepdims=True) - s_min, 1e-6)
    shape_norm = (shape - s_min) / s_max

    amp = (psv - edv)[..., None] if psv.ndim > 0 else (psv - edv)
    ed = edv[..., None] if psv.ndim > 0 else edv
    v_t = ed + amp * shape_norm

    v_mean = np.maximum(np.mean(v_t, axis=-1), 1.0)
    pi = (psv - edv) / v_mean

    fft_vals = np.abs(np.fft.rfft(v_t, axis=-1)) / n_steps
    dc = np.maximum(fft_vals[..., 0], 1e-6)
    h1_ratio = fft_vals[..., 1] / dc
    h2_ratio = fft_vals[..., 2] / dc

    return t_s, v_t, pi, h1_ratio, h2_ratio


def compute_unsteady_inertial_dp_mmhg(
    psv_ica_cm_s: np.ndarray | float,
    edv_ica_cm_s: np.ndarray | float,
    d_distal_mm: np.ndarray | float,
    nascet_pct: np.ndarray | float,
    stenosis_length_mm: np.ndarray | float = 10.0,
    k_u: float = 1.0,
    rho_kg_m3: float = RHO_SI,
) -> np.ndarray:
    """
    Computes the Young-Tsai (1973) unsteady inertial pressure drop term:
        Delta P_inertial = K_u * rho * (L_s / A_s) * (dQ / dt)_max
    where Q_s = v_throat * A_s simplifies (L_s / A_s) * dQ_s/dt = L_s * dv/dt.
    """
    t_s, v_t, _, _, _ = synthesize_doppler_waveform(psv_ica_cm_s, edv_ica_cm_s, nascet_pct)
    dt = float(t_s[1] - t_s[0])
    dv_dt_cm_s2 = np.max(np.gradient(v_t, dt, axis=-1), axis=-1)
    dv_dt_m_s2 = dv_dt_cm_s2 * 1e-2
    ls_m = np.asarray(stenosis_length_mm, dtype=np.float64) * 1e-3
    # Local inertial acceleration term scaled by constriction area ratio
    s_frac = np.clip(np.asarray(nascet_pct, dtype=np.float64) / 100.0, 0.0, 0.95)
    area_amp = 1.0 / np.maximum(1.0 - s_frac, 0.1)
    dp_inertial_pa = k_u * rho_kg_m3 * ls_m * dv_dt_m_s2 * area_amp
    return dp_inertial_pa / PA_PER_MMHG


def compute_composite_stroke_risk(
    nascet_pct: float,
    virtual_cffr: float,
    throat_wss_pa: float,
    plaque_gsm: float = 40.0,
) -> Tuple[float, str]:
    """
    Combines anatomical severity (NASCET %), functional perfusion (virtual cFFR),
    endothelial shear stress (WSS vs. 2.25 Pa threshold), and B-mode plaque
    echolucency (GSM < 25 vulnerable lipid-rich) into a 0-100 risk index.
    """
    anat_score = np.clip((nascet_pct - 20.0) / 65.0, 0.0, 1.0) * 35.0
    cffr_score = np.clip((0.95 - virtual_cffr) / 0.35, 0.0, 1.0) * 25.0
    wss_score = np.clip(throat_wss_pa / 10.0, 0.0, 1.0) * 20.0
    gsm_score = np.clip((55.0 - plaque_gsm) / 40.0, 0.0, 1.0) * 20.0
    total = round(float(anat_score + cffr_score + wss_score + gsm_score), 1)
    tier = "High-Risk Vulnerable" if total >= 60.0 else ("Moderate Risk" if total >= 35.0 else "Low Risk")
    return total, tier


def compute_resistive_index(
    psv_cm_s: np.ndarray | float,
    edv_cm_s: np.ndarray | float,
) -> np.ndarray:
    """Pourcelot Resistive Index: RI = (PSV - EDV) / PSV, bounded in [0, 1]."""
    psv = np.maximum(np.asarray(psv_cm_s, dtype=np.float64), 1.0)
    edv = np.asarray(edv_cm_s, dtype=np.float64)
    return np.clip((psv - edv) / psv, 0.0, 1.0)


def compute_recirculation_regime_index(
    reynolds_throat: np.ndarray | float,
    nascet_pct: np.ndarray | float,
) -> np.ndarray:
    """
    Dimensionless post-stenotic flow separation / recirculation regime index.
    Combines throat Reynolds number with area-expansion ratio (A_0/A_s - 1)^2
    from Young-Tsai convective separation theory to flag wake reversal regimes
    where strictly non-negative Poiseuille priors underestimate wake error.
    """
    re = np.maximum(np.asarray(reynolds_throat, dtype=np.float64), 0.0)
    s_frac = np.clip(np.asarray(nascet_pct, dtype=np.float64) / 100.0, 0.0, 0.95)
    expansion = ((1.0 / np.maximum((1.0 - s_frac) ** 2, 0.02)) - 1.0)
    return np.log1p((re / 250.0) * expansion)


def _build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extracts standardized physics + pulsatile DUS + waveform harmonic feature matrix."""
    work = df.copy()
    if "resistive_index" not in work.columns:
        work["resistive_index"] = compute_resistive_index(
            work["psv_ica_cm_s"].values,
            work["edv_ica_cm_s"].values,
        )
    if "nascet_phys_prior" not in work.columns:
        work["nascet_phys_prior"] = estimate_nascet_physics_prior(
            work["psv_ica_cm_s"].values,
            work["psv_cca_cm_s"].values,
        )
    if (
        "pulsatility_index" not in work.columns
        or "waveform_h1_ratio" not in work.columns
        or "waveform_h2_ratio" not in work.columns
    ):
        _, _, pi, h1, h2 = synthesize_doppler_waveform(
            work["psv_ica_cm_s"].values,
            work["edv_ica_cm_s"].values,
            work["nascet_phys_prior"].values,
        )
        work["pulsatility_index"] = pi
        work["waveform_h1_ratio"] = h1
        work["waveform_h2_ratio"] = h2
    if "dp_inertial_mmhg" not in work.columns:
        work["dp_inertial_mmhg"] = compute_unsteady_inertial_dp_mmhg(
            work["psv_ica_cm_s"].values,
            work["edv_ica_cm_s"].values,
            work["d_distal_mm"].values,
            work["nascet_phys_prior"].values,
        )
    if "reynolds_proxy" not in work.columns:
        d_throat_est = work["d_distal_mm"].values * (1.0 - work["nascet_phys_prior"].values / 100.0)
        v_mm_s = work["psv_ica_cm_s"].values * 10.0
        work["reynolds_proxy"] = compute_reynolds_number(v_mm_s, np.maximum(d_throat_est, 0.3))
    if "recirculation_index" not in work.columns:
        work["recirculation_index"] = compute_recirculation_regime_index(
            work["reynolds_proxy"].values,
            work["nascet_phys_prior"].values,
        )
    if "womersley_alpha" not in work.columns:
        work["womersley_alpha"] = [
            compute_womersley_number(radius=float(d) / 2.0) for d in work["d_distal_mm"].values
        ]
    return work[FEATURE_COLUMNS].to_numpy(dtype=np.float64)


class CarotidInversePGML:
    """
    Physics-Guided Residual Surrogate for Carotid Ultrasound -> NASCET %
    with Quantile Residual Uncertainty Quantification (90% Prediction Interval).

    Mirrors `hemodyn.surrogate.PhysicsGuidedSurrogate`:
        Delta_s = s_CTA_NASCET - s_physics_prior
        s_pred  = clip(s_physics_prior + Delta_s_pred, 0, 99)
    """

    def __init__(
        self,
        max_iter: int = 200,
        learning_rate: float = 0.06,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ):
        self.estimator = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.q_low_estimator = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.05,
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.q_high_estimator = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.95,
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.conformal_margin_ = 0.0
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame, y_nascet: np.ndarray) -> "CarotidInversePGML":
        X = _build_feature_matrix(df)
        s_prior = estimate_nascet_physics_prior(df["psv_ica_cm_s"].values, df["psv_cca_cm_s"].values)
        residual = np.asarray(y_nascet, dtype=np.float64) - s_prior

        # Fit point estimator on full data; calibrate CQR 90% interval on a 20% split
        self.estimator.fit(X, residual)

        n = len(X)
        rng = np.random.default_rng(42)
        perm = rng.permutation(n)
        n_cal = max(int(0.2 * n), 30)
        cal_idx, tr_idx = perm[:n_cal], perm[n_cal:]

        self.q_low_estimator.fit(X[tr_idx], residual[tr_idx])
        self.q_high_estimator.fit(X[tr_idx], residual[tr_idx])

        cal_low = self.q_low_estimator.predict(X[cal_idx])
        cal_high = self.q_high_estimator.predict(X[cal_idx])
        scores = np.maximum(cal_low - residual[cal_idx], residual[cal_idx] - cal_high)
        q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / n_cal)
        self.conformal_margin_ = float(np.quantile(scores, q_level))

        self.is_fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before calling predict().")
        X = _build_feature_matrix(df)
        s_prior = estimate_nascet_physics_prior(df["psv_ica_cm_s"].values, df["psv_cca_cm_s"].values)
        pred = s_prior + self.estimator.predict(X)
        return np.clip(pred, 0.0, 99.0)

    def predict_with_uncertainty(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns point prediction, Split-Conformalized Quantile Regression (CQR)
        90% prediction interval [ci90_low, ci90_high], and a clinical ambiguity
        flag when the 90% CI straddles 50% or 70% NASCET.
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before calling predict_with_uncertainty().")
        X = _build_feature_matrix(df)
        s_prior = estimate_nascet_physics_prior(df["psv_ica_cm_s"].values, df["psv_cca_cm_s"].values)
        point = np.clip(s_prior + self.estimator.predict(X), 0.0, 99.0)
        low = np.clip(s_prior + self.q_low_estimator.predict(X) - self.conformal_margin_, 0.0, 99.0)
        high = np.clip(s_prior + self.q_high_estimator.predict(X) + self.conformal_margin_, 0.0, 99.0)
        low = np.minimum(low, point)
        high = np.maximum(high, point)

        straddles_50 = (low < 50.0) & (high >= 50.0)
        straddles_70 = (low < 70.0) & (high >= 70.0)
        return pd.DataFrame(
            {
                "nascet_pred": point,
                "ci90_low": low,
                "ci90_high": high,
                "ci90_width": high - low,
                "straddles_50_or_70": straddles_50 | straddles_70,
            }
        )


class VelocityOnlyCarotidML:
    """Black-box baseline regressing NASCET % directly without physics residual."""

    def __init__(
        self,
        max_iter: int = 200,
        learning_rate: float = 0.06,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ):
        self.estimator = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame, y_nascet: np.ndarray) -> "VelocityOnlyCarotidML":
        cols = [
            "psv_ica_cm_s",
            "edv_ica_cm_s",
            "psv_cca_cm_s",
            "ica_cca_ratio",
            "d_distal_mm",
            "contralateral_severe",
            "calcification_score",
            "insonation_angle_deg",
        ]
        self.estimator.fit(df[cols].to_numpy(dtype=np.float64), y_nascet)
        self.is_fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before calling predict().")
        cols = [
            "psv_ica_cm_s",
            "edv_ica_cm_s",
            "psv_cca_cm_s",
            "ica_cca_ratio",
            "d_distal_mm",
            "contralateral_severe",
            "calcification_score",
            "insonation_angle_deg",
        ]
        return np.clip(self.estimator.predict(df[cols].to_numpy(dtype=np.float64)), 0.0, 99.0)


def generate_carotid_dus_cohort(
    n_samples: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates an in-silico carotid cohort pairing ground-truth CTA NASCET %
    and Young-Tsai hemodynamics with realistic Duplex Ultrasound (DUS)
    measurements subject to documented clinical discordance mechanisms:
      1. Contralateral severe stenosis/occlusion (+18% to +35% compensatory flow)
      2. Doppler beam-to-vessel angle-of-insonation error (cos(theta) bias)
      3. Calcification-induced acoustic shadowing noise
      4. Inter-patient distal ICA diameter & cardiac output variability
    """
    rng = np.random.default_rng(seed)

    # Enrich borderline 35-85% region where clinical decisions are hardest
    nascet_true = np.clip(
        np.concatenate([
            rng.uniform(10.0, 45.0, int(n_samples * 0.25)),
            rng.uniform(45.0, 75.0, int(n_samples * 0.50)),
            rng.uniform(75.0, 93.0, n_samples - int(n_samples * 0.25) - int(n_samples * 0.50)),
        ]),
        5.0,
        95.0,
    )
    rng.shuffle(nascet_true)

    d_distal_mm = rng.normal(4.9, 0.45, n_samples).clip(3.8, 6.2)
    stenosis_length_mm = rng.uniform(6.0, 18.0, n_samples)

    # Clinical confounders
    contralateral_severe = rng.binomial(1, 0.18, n_samples)
    calcification_score = rng.uniform(0.0, 1.0, n_samples)
    true_angle_deg = rng.uniform(48.0, 60.0, n_samples)
    angle_error_deg = rng.normal(0.0, 4.5, n_samples) + calcification_score * rng.normal(1.5, 2.0, n_samples)
    measured_angle_deg = np.clip(true_angle_deg + angle_error_deg, 35.0, 72.0)

    # Baseline resting CCA PSV (~70-95 cm/s) & ICA baseline flow (~4.8 mL/s)
    psv_cca_true = rng.normal(82.0, 10.0, n_samples).clip(55.0, 120.0)
    flow_base_ml_s = rng.normal(4.8, 0.6, n_samples).clip(3.2, 6.8)

    # Contralateral compensation increases ipsilateral flow by 18-35%
    comp_factor = np.where(
        contralateral_severe == 1,
        rng.uniform(1.18, 1.35, n_samples),
        1.0,
    )
    # High-grade stenosis (>80%) begins to dampen total flow slightly due to cerebral resistance
    high_grade_damping = 1.0 - 0.18 * np.maximum(0.0, (nascet_true - 78.0) / 17.0)
    flow_actual_ml_s = flow_base_ml_s * comp_factor * high_grade_damping

    # Continuity jet velocity scaling: v_throat ~ v_0 / (1 - s)^2, modulated by flow
    area_ratio = np.maximum((1.0 - nascet_true / 100.0) ** 2, 0.015)
    v_ica_base = 68.0 * comp_factor * high_grade_damping
    psv_ica_true = v_ica_base / (area_ratio ** 0.78)  # Empirical viscous/jet blunting exponent
    edv_ica_true = 0.28 * psv_ica_true * (1.0 + 0.65 * (nascet_true / 100.0) ** 2)

    # Apply Doppler angle cosine error: v_meas = v_true * (cos(true) / cos(meas))
    cos_bias = np.cos(np.deg2rad(true_angle_deg)) / np.cos(np.deg2rad(measured_angle_deg))
    noise_scale = 1.0 + 0.05 * calcification_score
    psv_ica_meas = np.clip(psv_ica_true * cos_bias * rng.normal(1.0, 0.05 * noise_scale), 35.0, 650.0)
    edv_ica_meas = np.clip(edv_ica_true * cos_bias * rng.normal(1.0, 0.07 * noise_scale), 10.0, 260.0)
    psv_cca_meas = np.clip(psv_cca_true * (1.0 + 0.08 * contralateral_severe) * rng.normal(1.0, 0.04), 45.0, 145.0)

    # Ground-truth Young-Tsai hemodynamics
    _, _, dp_total_pa, dp_mmhg, virtual_cffr = compute_young_tsai_pressure_drop(
        flow_rate_ml_s=flow_actual_ml_s,
        d_distal_mm=d_distal_mm,
        nascet_pct=nascet_true,
        stenosis_length_mm=stenosis_length_mm,
    )
    d_throat_true = d_distal_mm * (1.0 - nascet_true / 100.0)
    wss_pa = compute_throat_wss(flow_actual_ml_s, d_throat_true)

    return pd.DataFrame(
        {
            "nascet_true_pct": nascet_true,
            "psv_ica_cm_s": psv_ica_meas,
            "edv_ica_cm_s": edv_ica_meas,
            "psv_cca_cm_s": psv_cca_meas,
            "ica_cca_ratio": psv_ica_meas / psv_cca_meas,
            "d_distal_mm": d_distal_mm + rng.normal(0.0, 0.15 + 0.15 * calcification_score),
            "contralateral_severe": contralateral_severe,
            "calcification_score": calcification_score,
            "insonation_angle_deg": measured_angle_deg,
            "dp_total_pa": dp_total_pa,
            "dp_mmhg": dp_mmhg,
            "virtual_cffr": virtual_cffr,
            "throat_wss_pa": wss_pa,
        }
    )


def evaluate_clinical_thresholds(
    df_test: pd.DataFrame,
    pgml_preds: Optional[np.ndarray] = None,
    vel_ml_preds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compares SRU (2003), IAC (2021), Velocity-Only ML, and HemoDyn-AI PGML
    on >=50% and >=70% NASCET classification accuracy, sensitivity, specificity,
    and Cohen's kappa.
    """
    y_true = df_test["nascet_true_pct"].values
    y50 = (y_true >= 50.0).astype(int)
    y70 = (y_true >= 70.0).astype(int)

    psv = df_test["psv_ica_cm_s"].values
    ratio = df_test["ica_cca_ratio"].values

    rows = []

    def _binary_stats(name: str, threshold: str, y_bin: np.ndarray, pred_bin: np.ndarray, score: np.ndarray):
        tp = int(np.sum((y_bin == 1) & (pred_bin == 1)))
        tn = int(np.sum((y_bin == 0) & (pred_bin == 0)))
        fp = int(np.sum((y_bin == 0) & (pred_bin == 1)))
        fn = int(np.sum((y_bin == 1) & (pred_bin == 0)))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        acc = accuracy_score(y_bin, pred_bin)
        kappa = cohen_kappa_score(y_bin, pred_bin)
        auc = roc_auc_score(y_bin, score)
        rows.append(
            {
                "Method": name,
                "Threshold": threshold,
                "Accuracy": round(float(acc), 4),
                "Sensitivity": round(float(sens), 4),
                "Specificity": round(float(spec), 4),
                "Kappa": round(float(kappa), 4),
                "ROC_AUC": round(float(auc), 4),
            }
        )

    # 1. SRU 2003 Criteria
    _binary_stats("SRU 2003 (PSV>=125)", ">=50%", y50, (psv >= 125.0).astype(int), psv)
    _binary_stats("SRU 2003 (PSV>230)", ">=70%", y70, (psv > 230.0).astype(int), psv)

    # 2. IAC 2021 Criteria
    _binary_stats("IAC 2021 (PSV>=180)", ">=50%", y50, (psv >= 180.0).astype(int), psv)
    _binary_stats(
        "IAC 2021 (PSV>=125 & Ratio>=2)",
        ">=50%",
        y50,
        ((psv >= 125.0) & (ratio >= 2.0)).astype(int),
        psv,
    )

    if vel_ml_preds is not None:
        _binary_stats("Velocity-Only ML", ">=50%", y50, (vel_ml_preds >= 50.0).astype(int), vel_ml_preds)
        _binary_stats("Velocity-Only ML", ">=70%", y70, (vel_ml_preds >= 70.0).astype(int), vel_ml_preds)

    if pgml_preds is not None:
        _binary_stats("HemoDyn-AI Carotid PGML", ">=50%", y50, (pgml_preds >= 50.0).astype(int), pgml_preds)
        _binary_stats("HemoDyn-AI Carotid PGML", ">=70%", y70, (pgml_preds >= 70.0).astype(int), pgml_preds)

    return pd.DataFrame(rows)


def regression_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Returns RMSE, MAE, and R^2 for continuous NASCET % prediction."""
    return {
        "rmse_pct": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae_pct": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def load_jena_joined_cohort(
    morphometry_csv: Optional[Path] = None,
    flow_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Joins real patient-specific CTA morphometry (`jena_morphometry.csv`) with
    true 3D CFD systolic/diastolic ground truth (`jena_flow_ground_truth.csv`)
    across all matched carotid bifurcations (N = 131).
    """
    data_dir = Path(__file__).resolve().parents[1] / "data"
    if morphometry_csv is None:
        morphometry_csv = data_dir / "jena_morphometry.csv"
    if flow_csv is None:
        flow_csv = data_dir / "jena_flow_ground_truth.csv"

    m = pd.read_csv(morphometry_csv).copy()
    m["key"] = m["case_id"] + "_" + m["side"]

    if not Path(flow_csv).exists():
        return m

    f = pd.read_csv(flow_csv)
    fluid = f[f["filename"].str.endswith("_fluid.vtu")].copy()
    fluid["key"] = fluid["filename"].str.replace("_fluid.vtu", "", regex=False)
    wss = f[f["filename"].str.endswith("_wss.vtu")].copy()
    wss["key"] = wss["filename"].str.replace("_wss.vtu", "", regex=False)

    joined = m.merge(
        fluid[["key", "n_points", "vel_max", "dp_pa"]].rename(
            columns={"vel_max": "cfd_vel_max_m_s", "dp_pa": "cfd_dp_pa", "n_points": "cfd_n_points"}
        ),
        on="key",
        how="inner",
    ).merge(
        wss[["key", "wss_max"]].rename(columns={"wss_max": "cfd_wss_max_pa"}),
        on="key",
        how="left",
    )
    return joined


def generate_morphed_severe_jena_cohort(
    base_df: pd.DataFrame,
    n_morphed: int = 80,
    seed: int = 77,
) -> pd.DataFrame:
    """
    Closes the >=70% severe stenosis sample-size bottleneck in the Jena cohort
    by parametrically constricting `d_throat_mm` of real patient bifurcations
    into 65-92% NASCET while preserving true patient `d_cca_mm` & `d_distal_ica_mm`.
    """
    rng = np.random.default_rng(seed)
    sampled = base_df.sample(n=n_morphed, replace=True, random_state=seed).reset_index(drop=True)
    target_nascet = rng.uniform(65.0, 92.0, n_morphed)
    sampled["nascet_pct"] = np.round(target_nascet, 2)
    sampled["d_throat_mm"] = np.round(sampled["d_distal_ica_mm"] * (1.0 - target_nascet / 100.0), 4)
    sampled["stenosis_length_mm"] = np.round(rng.uniform(8.0, 18.0, n_morphed), 2)
    sampled["is_morphed_severe"] = 1
    # Clear original mild CFD fields so analytical/calibrated physics governs morphed geometries
    for col in ("cfd_vel_max_m_s", "cfd_dp_pa", "cfd_wss_max_pa"):
        if col in sampled.columns:
            sampled[col] = np.nan
    return sampled


def build_jena_validation_cohort(
    morphometry_csv: Optional[Path] = None,
    flow_csv: Optional[Path] = None,
    include_morphed_severe: bool = False,
    n_morphed_severe: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Loads real patient-specific CTA morphometry + 3D CFD ground truth from Jena
    (131 matched bifurcations; optionally augmented with parametrically morphed
    severe 65-92% bifurcations) and pairs each anatomy with realistic DUS +
    waveform readings for external zero-shot validation of CarotidInversePGML.
    """
    jena = load_jena_joined_cohort(morphometry_csv=morphometry_csv, flow_csv=flow_csv)
    jena["is_morphed_severe"] = 0
    if include_morphed_severe:
        morphed = generate_morphed_severe_jena_cohort(jena, n_morphed=n_morphed_severe, seed=seed + 100)
        jena = pd.concat([jena, morphed], ignore_index=True)

    n = len(jena)
    rng = np.random.default_rng(seed)

    nascet_true = jena["nascet_pct"].to_numpy(dtype=np.float64)
    d_distal = jena["d_distal_ica_mm"].to_numpy(dtype=np.float64)
    d_throat = jena["d_throat_mm"].to_numpy(dtype=np.float64)
    l_s = jena["stenosis_length_mm"].to_numpy(dtype=np.float64)

    contralateral_severe = rng.binomial(1, 0.15, n)
    calcification_score = np.clip((nascet_true / 90.0) * 0.6 + rng.uniform(0.0, 0.4, n), 0.0, 1.0)
    true_angle = rng.uniform(50.0, 60.0, n)
    meas_angle = np.clip(true_angle + rng.normal(0.0, 4.0, n), 38.0, 70.0)

    psv_cca_true = rng.normal(82.0, 9.0, n).clip(55.0, 115.0)
    flow_base = rng.normal(4.8, 0.5, n).clip(3.4, 6.4)
    comp = np.where(contralateral_severe == 1, rng.uniform(1.18, 1.32, n), 1.0)
    flow_actual = flow_base * comp * (1.0 - 0.15 * np.maximum(0.0, (nascet_true - 75.0) / 20.0))

    area_ratio = np.maximum((d_throat / np.maximum(d_distal, 1e-4)) ** 2, 0.015)
    psv_ica_true = (68.0 * comp) / (area_ratio ** 0.78)
    edv_ica_true = 0.28 * psv_ica_true * (1.0 + 0.65 * (nascet_true / 100.0) ** 2)

    cos_bias = np.cos(np.deg2rad(true_angle)) / np.cos(np.deg2rad(meas_angle))
    psv_ica_meas = np.clip(psv_ica_true * cos_bias * rng.normal(1.0, 0.05, n), 35.0, 650.0)
    edv_ica_meas = np.clip(edv_ica_true * cos_bias * rng.normal(1.0, 0.06, n), 10.0, 260.0)
    psv_cca_meas = np.clip(psv_cca_true * (1.0 + 0.07 * contralateral_severe) * rng.normal(1.0, 0.04, n), 45.0, 140.0)

    _, _, dp_total_pa, dp_mmhg, virtual_cffr = compute_young_tsai_pressure_drop(
        flow_rate_ml_s=flow_actual,
        d_distal_mm=d_distal,
        nascet_pct=nascet_true,
        stenosis_length_mm=l_s,
    )
    wss_pa = compute_throat_wss(flow_actual, d_throat)

    # Prefer real 3D CFD ground truth when available
    if "cfd_dp_pa" in jena.columns:
        has_cfd = jena["cfd_dp_pa"].notna().to_numpy()
        dp_total_pa = np.where(has_cfd, jena["cfd_dp_pa"].to_numpy(dtype=np.float64), dp_total_pa)
        dp_mmhg = dp_total_pa / PA_PER_MMHG
        virtual_cffr = np.clip(1.0 - (dp_mmhg / 90.0), 0.0, 1.0)
    if "cfd_wss_max_pa" in jena.columns:
        has_wss = jena["cfd_wss_max_pa"].notna().to_numpy()
        wss_pa = np.where(has_wss, jena["cfd_wss_max_pa"].to_numpy(dtype=np.float64), wss_pa)

    return pd.DataFrame(
        {
            "case_id": jena["case_id"],
            "side": jena["side"],
            "is_morphed_severe": jena["is_morphed_severe"],
            "nascet_true_pct": nascet_true,
            "psv_ica_cm_s": psv_ica_meas,
            "edv_ica_cm_s": edv_ica_meas,
            "psv_cca_cm_s": psv_cca_meas,
            "ica_cca_ratio": psv_ica_meas / psv_cca_meas,
            "d_distal_mm": d_distal + rng.normal(0.0, 0.15, n),
            "contralateral_severe": contralateral_severe,
            "calcification_score": calcification_score,
            "insonation_angle_deg": meas_angle,
            "dp_total_pa": dp_total_pa,
            "dp_mmhg": dp_mmhg,
            "virtual_cffr": virtual_cffr,
            "throat_wss_pa": wss_pa,
        }
    )
