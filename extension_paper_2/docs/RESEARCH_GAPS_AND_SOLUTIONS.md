# Scientific Gap Analysis & Remediation Plan (`HemoDyn-AI v2` → Extension Paper 2)

An audit of [`manuscript/main.tex`](../../manuscript/main.tex) and [`src/hemodyn/`](../../src/hemodyn/) identified **5 concrete scientific, mathematical, and clinical gaps** that must be addressed for HemoDyn-AI to advance into clinical carotid ultrasound applications.

---

## Summary of Identified Gaps & Concrete Fixes

| # | Gap Identified in `HemoDyn-AI v2` | Source in Repo | How Extension Paper 2 Fills It |
| :-: | :--- | :--- | :--- |
| **1** | **Idealized Straight Tubes vs. Real Asymmetric Bifurcations** (only 4 canonical axisymmetric geometries: 0/30/50/70%) | `manuscript/main.tex` (Lines 66, 218) | Download & parse **Jena Carotid Bifurcation Database** (Zenodo `10695923`: **152 real CTA-segmented lumen + plaque meshes & centerline trees**) to extract real patient-specific `D_distal`, `D_throat`, `NASCET %`, and `L_s`. |
| **2** | **Steady Inflow vs. Pulsatile Womersley & Systolic/Diastolic Hemodynamics** (`Q = 1.244 mL/s` steady only) | `manuscript/main.tex` (Lines 76, 218) | Add **Resistive Index ($RI = (PSV - EDV)/PSV$)**, **Womersley number ($\alpha$)** coupling, and systolic/diastolic pulsatile scaling. |
| **3** | **Strictly Non-Negative Prior vs. Post-Stenotic Flow Reversal** (`37.54 mm/s` wake RMSE; $u_{\text{physics}} \ge 0$ cannot represent $u_z < 0$) | `manuscript/main.tex` (Line 218), `src/hemodyn/physics.py` | Add a **Recirculation & Flow Separation Index** driven by Young–Tsai adverse pressure gradient ($\Delta P_{\text{turb}} / \Delta P_{\text{visc}}$) and local throat Reynolds number ($\text{Re}_s$). |
| **4** | **No Uncertainty Quantification (UQ) at Clinical Decision Thresholds** (point estimates without confidence bounds near 50% / 70% NASCET) | `src/hemodyn/surrogate.py` | Add **Quantile Residual Uncertainty Intervals** (`90% PI: [q05, q95]`) to `CarotidInversePGML` so clinicians see when a prediction is **borderline/ambiguous** near 50% or 70% and warrants CTA/MRA corroboration. |
| **5** | **Forward-Only CFD vs. Clinical Inverse Problem** (assumes known 3D mesh; clinicians have noisy 2D/POCUS velocities) | `manuscript/main.tex` (Lines 87–103) | Formulate the **Inverse Physics-Guided Residual** ($\Delta s = s_{\text{CTA-NASCET}} - s_{\text{continuity}}$) that recovers NASCET % + $\Delta P$ + virtual cFFR + WSS from routine DUS inputs. |
