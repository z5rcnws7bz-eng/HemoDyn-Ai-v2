"""Export poster-ready research plots from recorded summary data.

Run in the VS Code terminal from the folder containing your downloaded PNGs:
    python export_poster_figures.py

The original CFD pixels are preserved; higher-resolution CFD rendering
requires your original simulation field data/plotting scripts.
"""
from pathlib import Path
from shutil import copy2
import math
import numpy as np
import matplotlib.pyplot as plt

BASE = Path.cwd()
OUT = BASE / "poster_figures"
VEC = OUT / "vector_svg"
PRINT = OUT / "print_png_600dpi"
ORIG = OUT / "original_png"
for folder in (VEC, PRINT, ORIG):
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15,
    "axes.titlesize": 19, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "svg.fonttype": "none", # vector-friendly live text
})

def save(fig, name):
    fig.savefig(VEC / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(PRINT / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Created vector SVG + 600-DPI PNG:", name)

# Preserve all seven original research figures without downsampling.
patterns = [
    "01_arterial_diameter_profiles*.png",
    "02_velocity_slices_absolute*.png",
    "03_velocity_slices_normalized*.png",
    "04_four_case_wss_3d_shared_scale*.png",
    "05_ml_50pct_regional_rmse*.png",
    "06_ml_reverse_flow_diagnostic*.png",
    "07_hemodyn_ml_poster_panel*.png",
]
for pattern in patterns:
    matches = [p for p in BASE.rglob(pattern)
               if not any(part in {"poster_figures", ".venv", "node_modules"}
                          for part in p.relative_to(BASE).parts)]
    if matches:
        src = sorted(matches, key=lambda p: len(p.parts))[0]
        copy2(src, ORIG / src.name)
        print("Preserved:", src.name)
    else:
        print("Not found locally (download if needed):", pattern)

# 01: REBUILD the geometry curve from the exact stated generating equation.
z = np.linspace(0.0, 120.0, 1201)
fig, ax = plt.subplots(figsize=(11, 6.2))
for fraction, color in [(0.00, "#2563A6"), (0.30, "#149E78"),
                        (0.50, "#E39A13"), (0.70, "#D74748")]:
    diameter_mm = 4.0 * (1.0 - fraction * np.exp(-0.5 * ((z - 60.0) / 5.0)**2))
    ax.plot(z, diameter_mm, lw=3, color=color,
            label=f"{int(100*fraction)}% diameter stenosis")
ax.axvline(60, color="gray", lw=1.2, linestyle="--")
ax.set(xlim=(0, 120), ylim=(1.0, 4.25), xlabel="Axial position z (mm)",
       ylabel="Local lumen diameter (mm)", title="Idealized arterial diameter profiles")
ax.grid(alpha=0.2)
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
save(fig, "01_arterial_diameter_profiles")

# 05: REBUILD regional prediction-error graph using recorded manuscript metrics.
regions = ["Upstream", "Approach", "Throat", "Post-stenotic", "Distal"]
physics = [2.365, 29.724, 47.478, 49.838, 5.097]
geometry_ml = [0.881, 14.256, 131.545, 37.888, 3.857]
guided_ml = [0.740, 13.017, 38.009, 37.500, 3.846]
x = np.arange(len(regions)); width = 0.26
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.bar(x-width, physics, width, label="Physics baseline", color="#3977AC")
ax.bar(x, geometry_ml, width, label="Geometry-only ML", color="#E07E2B")
ax.bar(x+width, guided_ml, width, label="Physics-guided ML", color="#29924B")
ax.set_xticks(x, labels=regions)
ax.set(ylabel="Axial velocity RMSE (mm/s)",
       title="Regional prediction error: held-out 50% stenosis")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(frameon=False)
fig.tight_layout()
save(fig, "05_ml_50pct_regional_rmse")

# 06: VECTOR SUMMARY ONLY. The original reverse-flow scatter plot remains PNG.
# Manuscript-recorded errors at the 218 CFD reverse-flow nodes.
models = ["Physics baseline", "Geometry-only ML", "Physics-guided ML"]
reverse_rmse = [59.745, 47.684, 47.901]
fig, ax = plt.subplots(figsize=(9, 5.4))
bars = ax.barh(models, reverse_rmse, color=["#3977AC", "#E07E2B", "#29924B"])
ax.invert_yaxis()
ax.set(xlabel="RMSE at CFD reverse-flow nodes (mm/s)", xlim=(0, 72),
       title="Reverse-flow limitation: 0 of 218 detected by guided ML")
for bar, value in zip(bars, reverse_rmse):
    ax.text(bar.get_width()+0.8, bar.get_y()+bar.get_height()/2,
            f"{value:.2f}", va="center", fontsize=13)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "06_reverse_flow_error_summary")

# 07: VECTOR SUMMARY ONLY. Recreates the aggregate RMSE chart; not the CFD/ML maps.
rmse = [23.296, 29.205, 17.307]
fig, ax = plt.subplots(figsize=(9.5, 5.5))
bars = ax.barh(models, rmse, color=["#94A3B8", "#B5BEC9", "#157D72"])
ax.invert_yaxis()
ax.set(xlabel="Axial velocity RMSE (mm/s)", xlim=(0, 36),
       title="Leave-one-geometry-out prediction: 50% stenosis")
for bar, value in zip(bars, rmse):
    ax.text(bar.get_width()+0.4, bar.get_y()+bar.get_height()/2,
            f"{value:.2f}", va="center", fontsize=13)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "07_ml_holdout_rmse_summary")

print("\nDONE:", OUT)
print("SVG graphs: vector_svg/ | High-res re-plots: print_png_600dpi/")
print("Original images preserved: original_png/")
print("NOTE: CFD fields (images 02-04) and spatial ML maps (06-07) cannot be")
print("made genuinely sharper without re-rendering their original datasets.")
