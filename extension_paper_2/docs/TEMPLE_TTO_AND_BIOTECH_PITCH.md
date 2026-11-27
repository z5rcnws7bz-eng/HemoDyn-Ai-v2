# Temple University TTO Invention Disclosure & Biotech Pitch Brief
**Project:** HemoDyn-AI Carotid — Physics-Guided Inverse Ultrasound & Conformal Triage SaMD  
**Inventor / Lead:** Jace E. Roman (Temple University College of Public Health)  
**Clinical/Biotech Collaborator:** Christopher Baldasano, M.S. (Redox Education / Temple Biotech Group)  
**Date:** November 27, 2026

---

## 1. Executive Pitch (The "Hair-on-Fire" Clinical Problem)
Carotid duplex ultrasound (DUS) is the universal first-line test for stroke prevention, yet standard 2003 SRU velocity cutoffs (`PSV ≥ 125 cm/s` for `≥50%` stenosis) suffer from **64.2% specificity** in multicenter audits. Contralateral disease, Doppler angle errors (`cos θ`), and calcified plaque shadowing push borderline patients across the **50% and 70% NASCET** surgical thresholds, triggering costly confirmatory **CTA/MRA scans**, radiation/contrast exposure, and radiology bottlenecks.

## 2. Core Technical Innovation (Patentable SaMD Architecture)
Unlike black-box ultrasound AI, **HemoDyn-AI Carotid** embeds deterministic cardiovascular physics inside a calibrated residual ML triage engine:
1. **Analytical Continuity + Young–Tsai Physics Prior:** Maps routine DUS velocities (`PSV_ICA`, `EDV_ICA`, `PSV_CCA`), cardiac-cycle Fourier harmonics, unsteady inertial $\Delta P$ (`dQ/dt`), and Womersley scaling to a physically bounded NASCET % anchor.
2. **Split-Conformalized Quantile Regression (CQR):** Generates distribution-free **90% prediction intervals** (`[ci90_low, ci90_high]`) and **automatically flags** patients straddling `50%` or `70%` NASCET for CTA/MRA corroboration per ESVS 2023 guidelines.
3. **Functional Hemodynamics + Plaque Vulnerability:** Outputs transstenotic $\Delta P$, **virtual Carotid Fractional Flow Reserve (cFFR)**, throat **Wall Shear Stress (WSS)**, and B-mode **Grey-Scale Median (GSM)** inside a zero-hardware web/DICOM clinical decision support (CDS) adjunct.

## 3. Verified Pre-Clinical Evidence (Zero-IRB Phase 1 Complete)
- **External Zero-Shot Validation on Real Patient Anatomies:** Evaluated on **$N = 131$ real CTA-segmented carotid bifurcations + 3D CFD** (Zenodo Jena cohort, augmented with `80` severe `65–92%` morphed bifurcations; **$N = 211$**):
  - **$R^2 = 0.9831$**, **RMSE = `4.40%`** (**`34.1%` lower error** than velocity-only ML `6.68%`).
  - **`99.53%` accuracy / `100.00%` specificity ($\kappa = 0.9905$)** at `≥50%` NASCET (vs. `87.39%` specificity for SRU 2003).
- **TRIPOD+AI Confounder & Clinical Utility Audit ($N = 500$):**
  - **Contralateral Severe Disease:** `95.24%` accuracy (vs. `75.00%` SRU 2003).
  - **Steep Doppler Angle (`>62°`):** `98.36%` accuracy (vs. `73.77%` SRU 2003).
  - **Calibration Brier Score:** `0.0243` (vs. `0.1920` SRU 2003, **87.3% error reduction**).
  - **Decision Curve Net Benefit ($p_t = 0.35$):** `0.6660` (vs. `0.5786` SRU 2003).

## 4. IP Guardrail, Regulatory & Funding Roadmap
- **IP Protection (Immediate Action):** Keep Paper #1 (`HemoDyn-Ai-v2`) open-source MIT; keep `extension_paper_2/` **private** until an **Invention Disclosure & Provisional Patent Application (PPA)** is filed via Temple's Office of Technology Commercialization.
- **Reimbursement Precedent:** Follows **HeartFlow FFR-CT** (FDA De Novo `DEN130045`; AMA Category I CPT code effective Jan 2026) and leverages the FDA's finalized **Predetermined Change Control Plan (PCCP)** framework (FD&C Act §515C) for multi-vendor ultrasound updates.
- **Funding Ladder:** (1) Temple Biotech Group + PPA → (2) **NSF I-Corps** (`$50k` customer discovery) → (3) **NIH NIBIB/NHLBI STTR Phase I (`~$300k`)** with Temple Health Vascular Surgery co-PI (`N=200` retrospective paired DUS+CTA/MRA IRB trial).
