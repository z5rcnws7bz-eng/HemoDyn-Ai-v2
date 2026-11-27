# HemoDyn-AI Publication Figures (TUScholarShare & Journal Compliance)

Code-generated, reproducible replacements for Symposium Poster **Figures 1 and 4** built exclusively from open-source Python scientific libraries (`Matplotlib`, `PyVista`/`VTK`) and the original SimVascular/`svMultiPhysics` CFD outputs—with **zero** BioRender assets, watermarks, or generative image processing.

## Directory Layout

```text
publication_figures/
├── scripts/
│   ├── figure_01_workflow.py   # Pure Matplotlib vector diagram (Figure 1)
│   └── figure_04_wss.py        # PyVista/VTK 3D CFD WSS 2x2 panel (Figure 4)
├── exports/
│   ├── figure_01.svg           # Editable vector graphic
│   ├── figure_01.pdf           # Vector PDF
│   ├── figure_01.png           # 600 DPI raster
│   ├── figure_01.tiff          # 600 DPI LZW TIFF
│   ├── figure_04.png           # 2800x1450 PyVista render (600 DPI metadata)
│   └── figure_04.tiff          # LZW archival TIFF (600 DPI metadata)
├── FIGURE_PROVENANCE.md        # Complete data origin & processing audit trail
├── requirements.txt            # Pinned Python visualization environment
└── README.md
```

## Reproduction Commands

Run using the `hemodyn-ai` conda environment:

```bash
/Users/romano/miniforge3/envs/hemodyn-ai/bin/python publication_figures/scripts/figure_01_workflow.py
/Users/romano/miniforge3/envs/hemodyn-ai/bin/python publication_figures/scripts/figure_04_wss.py
```

## Recommended Poster Acknowledgments Update

> Computational simulations were performed using SimVascular/svMultiPhysics. Data processing and machine-learning analyses were conducted using Python, NumPy, and scikit-learn. Scientific figures were produced using Matplotlib and PyVista/VTK from the author's original research methodology, computational simulation outputs, and model evaluation results. Figure-generation scripts and provenance documentation are available in the associated research repository (`publication_figures/`).
