# State of the Art: ML, Hemodynamic Physics & Carotid Duplex Ultrasound

This document synthesizes peer-reviewed vascular surgery guidelines, foundational hemodynamics textbooks, recent randomized clinical trials (through 2026), and state-of-the-art physics-informed machine learning (PGML/PINN/GNN) literature to ground **HemoDyn-AI Extension Paper 2**.

---

## 1. Foundational Medical Textbooks & Hemodynamic Physics

1. **Nichols WW, O'Rourke MF, Vlachopoulos C. *McDonald's Blood Flow in Arteries: Theoretical, Experimental and Clinical Principles*.**
   - Establishes pulsatile Navier–Stokes arterial mechanics, **Womersley number ($\alpha = R\sqrt{\omega \rho / \mu}$)** governing pulsatile boundary-layer lag, wave reflections, and why **low/oscillatory Wall Shear Stress (WSS)** at the outer wall of the carotid sinus drives atherosclerotic plaque localization.
2. **Zierler RE, Dawson DL (eds.). *Strandness's Duplex Scanning in Vascular Disorders*.**
   - Defines clinical carotid duplex ultrasonography: B-mode plaque morphology + pulsed-wave Doppler spectral analysis. Explains **stenotic jet acceleration**, **post-stenotic spectral broadening** (turbulent vortex shedding), and **angle-of-insonation cosine error** ($\text{velocity} \propto 1/\cos\theta$, where errors grow rapidly above $\theta = 60^\circ$).
3. **Sidawy AN, Perler BA (eds.). *Rutherford's Vascular Surgery and Endovascular Therapy*.**
   - Defines clinical revascularization thresholds, **cerebral hyperperfusion syndrome** post-CEA, and collateral compensation via the Circle of Willis.
4. **Young DF, Tsai FY. "Flow characteristics in models of arterial stenoses. I. Steady flow" (*J Biomech* 1973;6(4):395–410, PMID: 4732939) & "II. Unsteady flow" (*J Biomech* 1973;6(5):547–559, PMID: 4748502).**
   - Foundational reduced-order lumped-parameter equation for **transstenotic pressure drop ($\Delta P$)** across an arterial constriction:
     $$\Delta P(t) = \underbrace{K_v \mu \frac{L_s}{A_s^2} Q(t)}_{\text{Viscous (Poiseuille)}} + \underbrace{K_t \frac{\rho}{2} \left(\frac{1}{A_s} - \frac{1}{A_0}\right)^2 |Q(t)|Q(t)}_{\text{Turbulent / Bernoulli Expansion Loss}} + \underbrace{K_u \rho \left(\int_0^{L_s} \frac{dx}{A(x)}\right)\frac{dQ(t)}{dt}}_{\text{Unsteady Inertial}}$$
   - **Key Insight:** Mild stenoses (`<50%`) are dominated by linear viscous losses; severe stenoses (`≥70%`) are dominated by **quadratic convective/turbulent losses**, explaining why small changes in lumen area or cardiac output trigger massive perfusion drops.

---

## 2. Clinical Guidelines, NASCET Standard & Duplex Discordance

### 2.1 The NASCET Anatomic Reference Standard
- **NASCET Collaborators (*N Engl J Med* 1991;325:445–453, PMID: 1852179, DOI: `10.1056/NEJM199108153250701`):**
  $$\text{NASCET \% Stenosis} = \left(1 - \frac{D_{\text{stenosis}}}{D_{\text{distal normal ICA}}}\right) \times 100$$
  - **Symptomatic `70–99%`:** 17% absolute risk reduction in 2-year ipsilateral stroke with CEA vs. medical therapy alone.
  - **Symptomatic `50–69%`:** Smaller but statistically significant benefit.
  - **`<50%`:** No benefit from CEA.

### 2.2 Contemporary Clinical Practice Guidelines
- **SVS 2022 Guidelines (AbuRahma AF et al., *J Vasc Surg* 2022;75(1S):S4–S25, PMID: 34153348, DOI: `10.1016/j.jvs.2021.04.073`):**
  - Recommends **Duplex Ultrasound (DUS)** in an accredited vascular lab as first-line imaging (Grade 1B).
  - Asymptomatic `≥70%` low-risk patients: CEA + Best Medical Therapy (BMT) if life expectancy `≥3–5 years` and perioperative stroke/death `<3%`.
- **ESVS 2023 Guidelines (Naylor R et al., *Eur J Vasc Endovasc Surg* 2023;65(1):7–111, PMID: 35598721, DOI: `10.1016/j.ejvs.2022.04.011`):**
  - Requires **corroboration of DUS** with **CTA, MRA, or a second-operator DUS** before CEA (Class I, B), and **mandatory CTA/MRA** before carotid artery stenting (CAS).
  - Symptomatic patients should undergo expedited revascularization ideally **within 14 days** of the index TIA/minor stroke.
- **JoMI Cadaveric & Clinical Review (Robinson M, Boitano L, Schwartz S, *J Med Insight* 2024;2024(260.1), DOI: `10.24296/jomi/260.1`):**
  - Summarizes surgical anatomy (conventional patched CEA vs. eversion CEA), stump pressure (`31 mmHg` threshold for shunting), and notes that **advanced imaging and big data** to identify patients at greatest stroke risk is a primary frontier.

### 2.3 The Duplex Ultrasound Accuracy Gap (Why Extension Paper 2 Matters)
- **SRU 2003 Consensus Criteria (Grant EG et al., *Radiology* 2003;229(2):340–346, PMID: 14563947, DOI: `10.1148/radiol.2292030516`):**
  - `<50%`: ICA PSV `<125 cm/s`, ICA/CCA `<2.0`, EDV `<40 cm/s`
  - `50–69%`: ICA PSV `125–230 cm/s`, ICA/CCA `2.0–4.0`, EDV `40–100 cm/s`
  - `≥70%`: ICA PSV `>230 cm/s`, ICA/CCA `>4.0`, EDV `>100 cm/s`
- **IAC 2021 Multicenter Audit (*Vasc Med* 2021, PMID: 34011579, DOI: `10.1177/1358863X211008674`):**
  - Proved that SRU `PSV ≥ 125 cm/s` alone for `≥50%` stenosis yields **97.8% sensitivity** but only **64.2% specificity** and **74.5% accuracy** (massive false-positive over-referral).
  - Raising to `PSV ≥ 180 cm/s` improves specificity to **81.6%** (accuracy **85.2%**); requiring `PSV ≥ 125 cm/s` **plus** `ICA/CCA ≥ 2.0` yields **84.3% specificity** (accuracy **87.4%**).
- **Four Primary Causes of DUS–CTA Discordance:**
  1. **Contralateral ICA occlusion/severe stenosis:** Compensatory collateral flow spikes ipsilateral PSV, falsely pushing `50–69%` lesions above `230 cm/s`.
  2. **Acoustic shadowing from calcified plaque:** Obscures B-mode/color lumen boundaries.
  3. **Doppler beam-to-vessel angle error:** Deviation from `≤60°` introduces nonlinear `1/cos(θ)` velocity error.
  4. **Anatomic vs. Hemodynamic mismatch:** Distal ICA hypoplasia or post-stenotic dilation alters the NASCET denominator independently of local velocity.

### 2.4 The 2025–2026 Clinical Trial Landscape (CREST-2 & ECST-2)
- **CREST-2 (*N Engl J Med*):** In asymptomatic `≥70%` stenosis on modern Intensive Medical Management (IMM):
  - **CAS + IMM vs. IMM alone:** 4-year stroke/death `2.8% vs. 6.0%` ($P = 0.02$).
  - **CEA + IMM vs. IMM alone:** `3.7% vs. 5.3%` (**did not reach statistical significance**, $P = 0.24$).
  - **Cognitive sub-study (*JAMA* 2026):** Revascularization did not reverse chronic cognitive decline over 2.2 years.
- **ECST-2 (*Lancet Neurol*, May 2025):** Reinforced that modern IMM dramatically lowers baseline stroke risk in low/intermediate-risk patients.
- **Implication:** Simply grading `%` stenosis is no longer sufficient—clinicians urgently need **functional hemodynamic biomarkers** ($\Delta P$, cFFR, WSS) to identify the subset of patients who truly benefit from intervention.

---

## 3. State of the Art in ML + Flow Modeling for Carotid Ultrasound

| Methodological Pillar | Representative Recent Literature | Key Capability & Metrics | Gap / Opportunity for HemoDyn-AI |
| :--- | :--- | :--- | :--- |
| **Physics-Informed GNNs** | Suk J, Wolterink JM et al., *Med Image Anal* 2026 (PMID: `41687411`, DOI: `10.1016/j.media.2026.103974`) | Equivariant PointNet++ with Navier–Stokes priors trained on in-vivo carotid flow fields | Needs 3D geometry; not yet coupled to routine 2D/POCUS Doppler inputs |
| **Physics-Consistent GANs (PCS-GAN)** | *AIP / Physics of Fluids* (2025) | Embeds Navier–Stokes consistency score into discriminator/generator to predict spatiotemporal WSS | Computationally heavy; primarily in-silico / MRI-driven |
| **Ultrafast Vector Flow Imaging (VFI)** | Clinical VFI validation studies (2024–2026) | Angle-independent 2D velocity vectors; peak-segment $\text{WSS}_{\text{mean}}$ achieves **AUC 0.96** (cutoff `2.25 Pa`) for `≥70%` stenosis | Requires specialized ultrafast plane-wave ultrasound hardware |
| **DL Segmentation & POCUS Upscaling** | U-Net / Transformer / Hyper-CycleGAN (2023–2025) | B-mode CCA/ICA lumen Dice `0.93–0.95`; pooled ML stenosis **AUC 0.90–0.95**, sens `87–94%`, spec `77–98%` | Purely geometric/black-box; lacks **conservation-law physics** |
| **HemoDyn-AI Carotid (Proposed)** | **Extension of Roman (2026) PGML Residual Framework** | **Physics-Guided Inverse Residual ($\Delta s = s_{\text{NASCET}} - s_{\text{physics}}$)** from standard DUS/POCUS | Works on **standard clinical DUS & POCUS**, enforces mass continuity & Young–Tsai $\Delta P$, outputs both **corrected NASCET %** and **functional $\Delta P$ / cFFR / WSS** |

---

## 4. Open-Access Benchmark Datasets (Zero-IRB Prototyping)

1. **Jena Carotid Bifurcation & Flow Database (Zenodo):**
   - *Title:* "A Dataset of Reconstructed Carotid Bifurcation Lumen and Plaque Models with Centerline Tree and Simulated Hemodynamics"
   - *Contents:* CTA-segmented 3D lumen/plaque meshes, centerlines, and pulsatile CFD velocity, pressure, and WSS fields (`carotid_bifurcation_database.zip`, `carotid_flow_database.zip`).
2. **Common Carotid Artery Ultrasound Dataset (Mendeley Data / GitHub `sn1887/CCA`):**
   - B-mode carotid ultrasound frames with expert-annotated lumen/wall segmentation masks.
3. **Carotid Ultrasound Boundary Study (CUBS, Mendeley Data):**
   - Multi-center carotid ultrasound database for intima-media thickness and lumen boundary segmentation.
4. **COSMOS Challenge Dataset (GitHub):**
   - Multi-center 3D-VISTA MRI carotid vessel wall & plaque composition benchmark.

---

## 5. Regulatory & Clinical Translation Precedent (HeartFlow SaMD Blueprint)

- **Precedent:** **HeartFlow FFR-CT** — FDA De Novo clearance **DEN130045** (21 CFR 870.1415, Product Code `PJA`), followed by 510(k) expansions and prospective trials (*NXT*, *PLATFORM*, *FUSION*).
- **Core Lessons for HemoDyn-AI Extension Paper 2:**
  1. **Hybrid Physics + ML:** FDA scrutinizes pure black-box ML; anchoring predictions in deterministic **Navier–Stokes / Young–Tsai conservation laws** (HemoDyn-AI's core strength!) provides explainability and V&V traceability.
  2. **Intended Use:** Frame as **prescription Clinical Decision Support (CDS)** / quantitative visualization adjunct for vascular surgeons and neurologists—not autonomous diagnosis.
  3. **Gold-Standard Validation:** Validate against **NASCET CTA/MRA** (anatomic) and **stroke/TIA outcomes** (clinical).
