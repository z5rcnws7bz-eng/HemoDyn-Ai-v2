"""
Publication Figure 1: Medical Textbook / Journal-Style Residual ML Schematic
==========================================================================

Designed in the house style of biomedical/vascular journals (Elsevier,
Annals of Biomedical Engineering, JVS):
  - Clean A/B/C/D panel callouts (caption-ready, no PowerPoint slide banner)
  - Muted clinical navy (#1b365d) & slate typography with STIX serif math
  - Embedded analytical Poiseuille parabolic velocity profile u_P(r) in Panel B
  - Booktabs-style horizontal-rule validation table in Panel D

Exports:
  - publication_figures/exports/figure_01.svg
  - publication_figures/exports/figure_01.pdf
  - publication_figures/exports/figure_01.png  (600 DPI)
  - publication_figures/exports/figure_01.tiff (600 DPI, LZW)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image


HERE = Path(__file__).resolve().parent
EXPORTS = HERE.parent / "exports"
EXPORTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

INK = "#111827"
NAVY = "#1b365d"
CRIMSON = "#8b1e3f"
MUTED = "#4b5563"
BORDER = "#94a3b8"
RULE = "#cbd5e1"
TINT = "#f4f6f9"


def panel_frame(ax, x: float, y: float, w: float, h: float, label: str, title: str) -> None:
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor="white", edgecolor=BORDER, linewidth=0.9)
    )
    # Subtle header band
    ax.add_patch(
        Rectangle((x, y + h - 0.44), w, 0.44, facecolor=TINT, edgecolor="none")
    )
    ax.plot([x, x + w], [y + h - 0.44, y + h - 0.44], color=BORDER, lw=0.75)
    ax.text(
        x + 0.14, y + h - 0.22, label,
        fontsize=11.5, fontweight="bold", color=NAVY, ha="left", va="center",
    )
    ax.text(
        x + 0.40, y + h - 0.22, title,
        fontsize=10.8, fontweight="bold", color=INK, ha="left", va="center",
    )


def flow_arrow(ax, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=13,
            linewidth=1.35, color=NAVY, shrinkA=0, shrinkB=0,
        )
    )


def draw_tree_diagram(ax, cx: float, top_y: float) -> None:
    pts = [
        (cx, top_y),
        (cx - 0.27, top_y - 0.30),
        (cx + 0.27, top_y - 0.30),
        (cx - 0.40, top_y - 0.60),
        (cx - 0.14, top_y - 0.60),
        (cx + 0.14, top_y - 0.60),
        (cx + 0.40, top_y - 0.60),
    ]
    for i, j in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        ax.add_line(Line2D([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], lw=0.95, color=MUTED))
    for idx, (px, py) in enumerate(pts):
        ax.add_patch(
            Circle(
                (px, py),
                radius=0.058 if idx < 3 else 0.048,
                facecolor=NAVY if idx < 3 else "#e2e8f0",
                edgecolor=NAVY,
                linewidth=0.6,
                zorder=4,
            )
        )


def draw_parabolic_inset(fig, bbox) -> None:
    """Embeds a clean textbook cross-sectional parabolic profile u_P(r)."""
    sub = fig.add_axes(bbox)
    r_norm = np.linspace(-1.0, 1.0, 200)
    u_norm = 1.0 - r_norm ** 2
    sub.plot(u_norm, r_norm, color=NAVY, lw=1.6)
    sub.fill_betweenx(r_norm, 0.0, u_norm, color=NAVY, alpha=0.10)
    # Velocity vectors inside lumen
    for r_vec in (-0.65, -0.35, 0.0, 0.35, 0.65):
        u_vec = 1.0 - r_vec ** 2
        sub.annotate(
            "", xy=(u_vec, r_vec), xytext=(0.0, r_vec),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.85, mutation_scale=8),
        )
    sub.axhline(1.0, color=CRIMSON, lw=1.4)
    sub.axhline(-1.0, color=CRIMSON, lw=1.4)
    sub.axvline(0.0, color=BORDER, lw=0.7, ls="--")
    sub.set_xlim(-0.05, 1.15)
    sub.set_ylim(-1.25, 1.25)
    sub.set_xticks([])
    sub.set_yticks([-1.0, 0.0, 1.0])
    sub.set_yticklabels([r"$-R$", r"$0$", r"$+R$"], fontsize=7.5, color=MUTED)
    sub.set_xlabel(r"$u_P(r,z)$", fontsize=8.0, color=INK, labelpad=1.5)
    sub.text(0.58, 1.07, "Arterial wall", fontsize=7.0, color=CRIMSON, ha="center", va="bottom")
    for spine in ("top", "right", "bottom"):
        sub.spines[spine].set_visible(False)
    sub.spines["left"].set_color(BORDER)
    sub.tick_params(axis="y", length=2, pad=2)


def build_figure() -> Path:
    fig, ax = plt.subplots(figsize=(13.2, 6.2), facecolor="white")
    ax.set_xlim(0.0, 13.2)
    ax.set_ylim(0.0, 6.2)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Panel A: CFD training data
    # ------------------------------------------------------------------
    panel_frame(ax, 0.25, 2.05, 3.75, 3.85, "A", "CFD training data")
    ax.text(0.45, 5.14, "Reference geometries (SimVascular / svMultiPhysics)", fontsize=8.8, fontweight="bold", color=MUTED, va="center")
    ax.text(0.45, 4.86, "Healthy (0%) & 30% stenosis (NS 500; n = 88,936)", fontsize=9.4, color=INK, va="center")
    ax.plot([0.45, 3.80], [4.62, 4.62], color=RULE, lw=0.75)

    ax.text(0.45, 4.38, "Pointwise nodal feature vector x", fontsize=8.8, fontweight="bold", color=MUTED, va="center")
    for idx, line in enumerate([
        r"Spatial coordinates: $x, y, z\;\mathrm{(mm)}$",
        r"Stenosis severity $s$, local radius $R(z)$",
        r"Normalized radial coordinate: $r / R(z)$",
        r"Analytical velocity estimate: $u_P(r, z)$",
    ]):
        ax.text(0.45, 4.06 - idx * 0.30, line, fontsize=9.4, color=INK, va="center")

    ax.add_patch(Rectangle((0.45, 2.24), 3.35, 0.44, facecolor=TINT, edgecolor=NAVY, lw=0.85))
    ax.text(
        2.125, 2.46,
        r"Training target:  $\Delta u = u_{\mathrm{CFD}} - u_P$",
        fontsize=10.2, fontweight="bold", color=NAVY, ha="center", va="center",
    )

    # ------------------------------------------------------------------
    # Panel B: Analytical prior (with textbook parabolic inset)
    # ------------------------------------------------------------------
    panel_frame(ax, 4.55, 2.05, 4.10, 3.85, "B", "Analytical velocity prior")
    ax.text(
        4.75, 5.08,
        "Laminar parabolic profile enforcing mass continuity",
        fontsize=9.3, color=MUTED, va="center",
    )
    ax.text(
        6.60, 4.62,
        r"$u_P(r, z) = \frac{2Q}{\pi R(z)^2}\max\!\left(1 - \frac{r^2}{R(z)^2},\; 0\right)$",
        fontsize=11.8, color=INK, ha="center", va="center",
    )
    ax.text(
        6.60, 2.60,
        r"$Q = \int_A u_P\,\mathrm{d}A = 1{,}244\;\mathrm{mm}^3/\mathrm{s}$",
        fontsize=9.2, color=INK, ha="center", va="center",
    )
    ax.text(
        6.60, 2.28,
        r"Non-negative prior ($u_P \geq 0$); wake separation unmodeled",
        fontsize=8.6, color=CRIMSON, ha="center", va="center",
    )

    # ------------------------------------------------------------------
    # Panel C: Residual regressor
    # ------------------------------------------------------------------
    panel_frame(ax, 9.20, 2.05, 3.75, 3.85, "C", "Residual ML regressor")
    ax.text(
        9.40, 5.08,
        "HistGradientBoostingRegressor (160 trees, lr = 0.07)",
        fontsize=9.1, color=MUTED, va="center",
    )
    ax.text(
        9.40, 4.78,
        r"Learns discrepancy residual $\Delta u = u_{\mathrm{CFD}} - u_P$",
        fontsize=9.3, color=INK, va="center",
    )

    draw_tree_diagram(ax, 9.95, 4.28)
    draw_tree_diagram(ax, 11.05, 4.28)
    ax.text(11.62, 3.98, "...", fontsize=13, color=MUTED, ha="center", va="center")
    draw_tree_diagram(ax, 12.20, 4.28)
    ax.text(9.95, 3.44, "Tree 1", fontsize=8.3, color=MUTED, ha="center")
    ax.text(11.05, 3.44, "Tree 2", fontsize=8.3, color=MUTED, ha="center")
    ax.text(12.20, 3.44, "Tree 160", fontsize=8.3, color=MUTED, ha="center")

    ax.add_patch(Rectangle((9.40, 2.24), 3.35, 0.56, facecolor=TINT, edgecolor=NAVY, lw=0.95))
    ax.text(
        11.075, 2.52,
        r"Prediction:  $\hat{u}_z = u_P + f_\theta(\mathbf{x}, u_P)$",
        fontsize=10.8, fontweight="bold", color=NAVY, ha="center", va="center",
    )

    # Connecting arrows
    flow_arrow(ax, 4.02, 3.95, 4.53, 3.95)
    flow_arrow(ax, 8.67, 3.95, 9.18, 3.95)
    flow_arrow(ax, 11.075, 2.03, 11.075, 1.67)

    # ------------------------------------------------------------------
    # Panel D: Held-out evaluation (with booktabs validation table)
    # ------------------------------------------------------------------
    panel_frame(ax, 0.25, 0.22, 12.70, 1.43, "D", "Held-out geometry evaluation (unseen 50% stenosis; n = 43,804 fluid nodes)")
    ax.text(
        0.45, 0.88,
        "Leave-one-geometry-out test: 50% stenosis excluded entirely from training.",
        fontsize=9.6, color=INK, va="center",
    )
    ax.text(
        0.45, 0.50,
        "Limitation: 0 / 218 CFD reverse-flow nodes captured because analytical prior is strictly non-negative.",
        fontsize=9.0, color=CRIMSON, va="center",
    )

    # Booktabs-style inline table on right side of Panel D
    tx_l, tx_r1, tx_r2 = 8.15, 11.15, 12.65
    ax.plot([tx_l, tx_r2], [1.14, 1.14], color=INK, lw=1.0)
    ax.text(tx_l, 1.01, "Model", fontsize=8.6, fontweight="bold", color=INK, va="center")
    ax.text(tx_r1, 1.01, "RMSE (mm/s)", fontsize=8.6, fontweight="bold", color=INK, ha="right", va="center")
    ax.text(tx_r2, 1.01, "vs. Prior", fontsize=8.6, fontweight="bold", color=INK, ha="right", va="center")
    ax.plot([tx_l, tx_r2], [0.90, 0.90], color=BORDER, lw=0.6)

    rows = [
        ("Analytical physics baseline", "23.30", "—", False),
        ("Geometry-only ML", "29.21", "+25.4%", False),
        ("Physics-guided residual ML", "17.31", "-25.7%", True),
    ]
    for i, (mname, rmse_s, delta_s, bold) in enumerate(rows):
        yy = 0.75 - i * 0.20
        fw = "bold" if bold else "normal"
        col = NAVY if bold else INK
        ax.text(tx_l, yy, mname, fontsize=8.8, fontweight=fw, color=col, va="center")
        ax.text(tx_r1, yy, rmse_s, fontsize=8.8, fontweight=fw, color=col, ha="right", va="center")
        ax.text(tx_r2, yy, delta_s, fontsize=8.8, fontweight=fw, color=col, ha="right", va="center")
    ax.plot([tx_l, tx_r2], [0.27, 0.27], color=INK, lw=1.0)

    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)

    # Add textbook parabolic inset inside Panel B
    draw_parabolic_inset(fig, [0.43, 0.46, 0.16, 0.21])

    for ext in ("svg", "pdf"):
        fig.savefig(EXPORTS / f"figure_01.{ext}", bbox_inches="tight", pad_inches=0.08, facecolor="white")

    png_path = EXPORTS / "figure_01.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

    tiff_path = EXPORTS / "figure_01.tiff"
    with Image.open(png_path) as im:
        im.save(tiff_path, compression="tiff_lzw", dpi=(600, 600))

    return png_path


if __name__ == "__main__":
    out = build_figure()
    print("Exported medical-journal-grade Figure 1 to:", out.parent)
