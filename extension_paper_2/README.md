# HemoDyn-AI — Extension Paper 2: Carotid Ultrasound & Clinical Translation

> **Status:** Research & Prototyping Phase (Extension of `HemoDyn-AI v2` — **does not replace or alter Paper #1**)  
> **Lead Author:** Jace E. Roman (Temple University)  
> **Clinical/Biotech Collaborator:** Christopher Baldasano, M.S. (Redox Education / Temple Biotechnology Group)

---

## Executive Summary

Following outreach from **Christopher Baldasano, M.S.** (Nov 2026) and review of the surgical case literature (*Robinson, Boitano, & Schwartz, JoMI 2024*), **Extension Paper 2** adapts the **HemoDyn-AI v2** physics-guided machine learning (PGML) framework from canonical 3D arterial stenosis CFD to a **high-impact clinical bottleneck**:

> **Core Clinical Question:** Can pairing **point-of-care / duplex ultrasound (DUS)** with a **physics-guided hemodynamic inverse model** (mass continuity + Young–Tsai transstenotic pressure drop + residual ML) resolve **DUS–CTA/MRA discordance** near the **50% and 70% NASCET thresholds** and output **functional hemodynamic risk biomarkers** (transstenotic $\Delta P$, virtual Carotid Fractional Flow Reserve $\text{cFFR}$, and peak Wall Shear Stress $\tau_w$) to guide Carotid Endarterectomy (CEA) and stenting decisions?

### Why This Extension Is Potentially Transformative
1. **Fixes a Documented Clinical Failure Mode:** Standard 2003 SRU duplex criteria (`PSV ≥ 125 cm/s` for `≥50%` stenosis) suffer from **64.2% specificity** and **74.5% accuracy** (*IAC Carotid Diagnostic Criteria Committee, Vasc Med 2021, PMID: 34011579*), frequently misclassifying borderline patients due to **contralateral carotid compensation**, **Doppler angle errors (`cos θ`)**, **calcified plaque acoustic shadowing**, and **distal ICA remodeling**.
2. **Urgency in the Post-CREST-2 / ECST-2 Era (2025–2026):** Landmark trials (**CREST-2**, *NEJM*; **ECST-2**, *Lancet Neurol* 2025) demonstrated that modern Intensive Medical Management (IMM) has lowered baseline stroke risk in asymptomatic stenosis, making **precision hemodynamic patient selection** critical before recommending CEA or CAS/TCAR.
3. **Follows the Proven FDA SaMD Blueprint:** Mirrors **HeartFlow FFR-CT** (FDA De Novo `DEN130045`, 21 CFR 870.1415) by anchoring ML predictions in deterministic **Navier–Stokes / Young–Tsai conservation laws** rather than black-box regression.

---

## Directory Structure

```text
extension_paper_2/
├── README.md                                       # This overview & quickstart
├── docs/
│   ├── STATE_OF_THE_ART_LITERATURE.md              # Scrubbed medical textbooks, guidelines, trials & ML/CFD SOTA
│   └── RESEARCH_IMPLICATIONS_AND_PLAN.md           # Strategic implications, 4-phase plan & Dec 1–4 meeting playbook
├── src/
│   ├── __init__.py
│   └── carotid_inverse.py                          # Young-Tsai physics solver + CarotidInversePGML + SRU/IAC benchmark
├── notebooks/
│   └── 01_carotid_sota_and_inverse_benchmark.ipynb # Interactive physics curves, discordance sim & PGML benchmark
└── tests/
    └── test_carotid_inverse.py                     # Automated pytest verification suite
```

---

## Quickstart (Verification)

Run the Extension Paper 2 test suite using the `hemodyn-ai` conda environment:

```bash
/Users/romano/miniforge3/envs/hemodyn-ai/bin/python -m pytest extension_paper_2/tests/ -v
```
