# Research Implications & Execution Plan — Extension Paper 2

## 1. What Christopher Baldasano's Proposal Means for Jace Roman

### 1.1 Separating Paper #1 from Extension Paper #2
- **Paper #1 (`HemoDyn-Ai-v2` core):** Remains 100% focused on your 3D SimVascular CFD benchmark (132,740 fluid nodes, 0/30/50/70% stenosis) and the 71.4% throat error reduction via physics-guided residual ML. **Do not dilute or delay Paper #1.**
- **Extension Paper #2 (`HemoDyn-AI Carotid`):** Takes the exact same **Physics-Guided Residual ML** philosophy—learning $\Delta y = y_{\text{true}} - y_{\text{physics}}$ instead of black-box regression—and applies it to the **inverse clinical problem**: estimating true NASCET stenosis and functional hemodynamics ($\Delta P$, cFFR, WSS) from noisy, operator-dependent **Duplex / Point-of-Care Ultrasound (DUS/POCUS)**.

### 1.2 Why This Research Direction Can Advance Into Real Clinical Applications
1. **Solves an Immediate Hospital Workflow Bottleneck:**
   - Every vascular lab in the US uses SRU 2003 velocity cutoffs (`125` and `230 cm/s`) that misclassify ~15–25% of borderline patients (especially at the 50% threshold where specificity is only 64.2%).
   - Adding a software layer that takes routine DUS measurements (`PSV`, `EDV`, `ICA/CCA ratio`, `D_distal`, contralateral status) and outputs **physics-corrected NASCET % + $\Delta P$ + cFFR** requires **zero new ultrasound hardware**.
2. **Aligned with Temple Health & Biotech Translation:**
   - If validated first on public CTA+CFD data (Jena Zenodo) and then on a **retrospective Temple Health paired DUS + CTA/MRA cohort**, this becomes a direct candidate for an **NSF I-Corps / Temple biotech prototype**, an **NIH R21/STTR**, or an **FDA SaMD Pre-Submission**.

### 1.3 Realistic Assessment of Collaborator Role & Data Access
- **Christopher Baldasano, M.S.** (Founder/CEO of Redox Education; Temple teaching/biotech group affiliation; medical student/educator) brings **clinical framing, medical education/literature synthesis, and Temple biotech networking**.
- **Critical Gap to Solve Together:** Chris does not independently control a hospital PACS/IRB vascular dataset. To reach Phase 2 (human patient validation), you and Chris will need to recruit a **Temple Health Vascular Surgery / Neurology faculty co-PI** and file a **retrospective chart-review IRB**.
- **Solution:** Start **Phase 1 immediately** using open-source datasets (Jena Carotid CFD + Mendeley Ultrasound) + our synthetic DUS-discordance simulator so you have **working code and preliminary AUC/RMSE results** *before* asking a Temple surgeon for IRB access.

---

## 2. Four-Phase Execution Plan

### Phase 0: Protect Paper #1 & Prepare for Dec 1–4 Meeting (Nov 27 – Dec 4, 2026)
- [x] Scrub medical, guideline, and ML/CFD literature (`STATE_OF_THE_ART_LITERATURE.md`).
- [x] Build initial `carotid_inverse.py` prototype & benchmark notebook in `extension_paper_2/`.
- [ ] Prepare 1-page HemoDyn-AI I/O spec (without giving away uncredited raw Paper #1 code).
- [ ] Meet with Chris Baldasano (Dec 1–4) to align on authorship, Paper #2 scope, and Temple clinical co-PI identification.

### Phase 1: In-Silico & Public Benchmark Validation (Dec 2026 – Jan 2027)
- **Data:** Download **Jena Carotid Bifurcation & Flow Database** (Zenodo) + **Common Carotid Artery Ultrasound Dataset** (Mendeley).
- **Experiments:**
  1. Extract 3D ground-truth NASCET %, transstenotic $\Delta P$, and peak WSS from Jena CFD meshes.
  2. Generate synthetic DUS observations with realistic clinical perturbations:
     - Doppler angle-of-insonation error ($\pm 5^\circ$ to $\pm 12^\circ$).
     - Contralateral ICA compensation ($+15\%$ to $+35\%$ flow elevation).
     - Calcification-induced diameter uncertainty ($\pm 0.3\text{ mm}$).
  3. Benchmark **SRU 2003** vs. **IAC 2021** vs. **HemoDyn-AI Carotid PGML** on classification at `≥50%` and `≥70%` NASCET and continuous NASCET % RMSE.

### Phase 2: Retrospective Clinical Validation at Temple Health (Spring 2027)
- **Cohort:** Retrospective de-identified patients ($N \approx 100\text{--}200$ arteries) who received **both DUS and CTA/MRA within 30 days**, enriched for **40–80% NASCET**.
- **Statistical Endpoints:**
  - Primary: Agreement with CTA NASCET (`<50%`, `50–69%`, `≥70%`) via **Cohen's $\kappa$**, **ROC-AUC**, **sensitivity**, and **specificity**.
  - Secondary: Subgroup error reduction in **contralateral occlusion** and **heavily calcified plaque** cases.

### Phase 3: POCUS & Functional Biomarker SaMD Prototype (Summer–Fall 2027)
- Integrate **B-mode/POCUS lumen segmentation** (U-Net) with `CarotidInversePGML`.
- Output real-time **virtual cFFR** and **peak WSS** alongside NASCET %, packaged as a lightweight clinical decision support (CDS) web/edge prototype for Temple's biotech track.

---

## 3. Dec 1–4 Meeting Playbook (Questions to Ask Chris)

1. **Clinical Co-PI & IRB:** *"Who in Temple Health Vascular Surgery or Stroke Neurology could serve as clinical co-PI for a retrospective de-identified DUS + CTA/MRA IRB?"*
2. **Biotech Track Scope:** *"Is the Temple biotech group looking for a software-only SaMD clinical decision support prototype, or integration with a specific handheld POCUS device?"*
3. **Publication & IP Boundaries:** *"I want to finish Paper #1 (`HemoDyn-AI v2`) as first author on its current CFD benchmark, and launch this carotid ultrasound project as Extension Paper #2. Does that timeline and structure work for you?"*
