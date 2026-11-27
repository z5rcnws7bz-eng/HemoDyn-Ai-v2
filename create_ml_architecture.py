from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D

OUT = Path("poster_figures/ml_architecture")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(15, 7.6), facecolor="white")
ax.set_xlim(0, 16)
ax.set_ylim(0, 8.8)
ax.axis("off")

NAVY = "#18222e"
MUTED = "#516171"
LINE = "#c7d0d8"
TEAL = "#14786e"

def box(x, y, w, h):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        edgecolor=LINE,
        linewidth=1.2,
        facecolor="white"
    ))

def txt(x, y, s, size=11, color=NAVY, weight="normal", ha="left"):
    ax.text(x, y, s, fontsize=size, color=color,
            weight=weight, ha=ha, va="center")

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=14,
        linewidth=1.5, color=TEAL
    ))

def section(x, y, number, title):
    txt(x, y, number, 9, TEAL, "bold")
    txt(x + 0.38, y, title, 13, NAVY, "bold")

def decision_tree(cx):
    nodes = [
        (cx, 2.78),
        (cx-.29, 2.41), (cx+.29, 2.41),
        (cx-.41, 2.05), (cx-.17, 2.05),
        (cx+.17, 2.05), (cx+.41, 2.05)
    ]

    edges = [(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)]

    for i, j in edges:
        ax.add_line(Line2D(
            [nodes[i][0], nodes[j][0]],
            [nodes[i][1], nodes[j][1]],
            lw=1.2, color=MUTED
        ))

    for i, (x, y) in enumerate(nodes):
        ax.add_patch(Circle(
            (x, y),
            radius=.073 if i < 3 else .06,
            facecolor=TEAL if i < 3 else "#8ab8af",
            edgecolor="white",
            linewidth=.4
        ))

txt(.6, 8.35,
    "Physics-guided gradient boosting for axial-velocity prediction",
    20, NAVY, "bold")
txt(.6, 7.91,
    "Implemented surrogate architecture | Whole-geometry holdout evaluation",
    11, MUTED)

# CFD data and input features
box(.6, 1.2, 3.5, 6.15)
section(.84, 6.96, "01", "CFD-derived inputs")
ax.plot([.84, 3.83], [6.62, 6.62], color=LINE)

txt(.84, 6.25, "Training geometries", 10, MUTED, "bold")
txt(.84, 5.90, "Healthy (0%) + 30% stenosis")
txt(.84, 5.48, "Evaluation: held-out 50%", 11, TEAL, "bold")

ax.plot([.84, 3.83], [5.12, 5.12], color=LINE)
txt(.84, 4.74, "Pointwise features", 10, MUTED, "bold")

features = [
    "Coordinates: x, y, z",
    "Stenosis severity: s",
    "Local radius: R(z)",
    "Normalized radius: r/R(z)",
    "Analytical estimate: u_P"
]
for i, feature in enumerate(features):
    txt(.84, 4.31 - i*.44, feature, 10.6)

txt(.84, 1.65, "Target: signed CFD axial velocity", 10, MUTED)

# Analytical physics prior
box(4.65, 4.78, 4.48, 2.57)
section(4.89, 6.97, "02A", "Analytical velocity prior")
txt(4.89, 6.42, "Local parabolic-flow approximation", 11, MUTED)

ax.text(6.87, 5.75,
        r"$u_P(z,r)=\frac{2Q}{\pi R(z)^2}"
        r"\max\!\left(1-\frac{r^2}{R(z)^2},0\right)$",
        fontsize=14, ha="center", va="center", color=NAVY)

txt(4.89, 5.16,
    "Physics baseline; not a full stenotic CFD solution",
    9, MUTED)

# Histogram gradient-boosted residual learner
box(4.65, 1.2, 4.48, 3.16)
section(4.89, 4.00, "02B", "Boosted-tree residual learner")

txt(4.89, 3.63,
    "HistGradientBoostingRegressor | 160 iterations",
    9.8, MUTED)
txt(4.89, 3.27,
    "Learns residual: CFD velocity - analytical prior",
    9.5, MUTED)

for cx, label in [
    (5.48, "Tree 1"),
    (6.86, "Tree 2"),
    (8.18, "Tree 160")
]:
    decision_tree(cx)
    txt(cx, 1.63, label, 9.3, NAVY, ha="center")

txt(7.55, 2.6, "...", 14, MUTED, ha="center")

# Combined final velocity prediction
box(9.8, 4.78, 5.57, 2.57)
section(10.04, 6.97, "03", "Physics + learned correction")

txt(10.04, 6.36, "Final axial-velocity prediction", 11, MUTED)

ax.text(12.55, 5.75,
        r"$\hat{u}_z=u_P+f_\theta(\mathbf{x},u_P)$",
        fontsize=19, color=TEAL,
        ha="center", va="center")

txt(10.04, 5.16,
    "Prediction is axial velocity, not pressure or WSS",
    9.7, MUTED)

# Validation against withheld CFD geometry
box(9.8, 1.2, 5.57, 3.16)
section(10.04, 4.00, "04", "Held-out geometry validation")

txt(10.04, 3.54,
    "50% stenosis excluded entirely from training", 10.8)

txt(10.04, 3.04, "Physics baseline RMSE", 10.8, MUTED)
txt(15.03, 3.04, "23.30 mm/s", 11, NAVY, "bold", "right")

txt(10.04, 2.58, "Physics-guided RMSE", 10.8, MUTED)
txt(15.03, 2.58, "17.31 mm/s", 11, TEAL, "bold", "right")

ax.plot([10.04,15.10], [2.23,2.23], color=LINE)

txt(10.04, 1.82,
    "25.7% lower RMSE; reverse flow missed (0/218)",
    10, NAVY)

# Pipeline connections
arrow(4.13, 6.00, 4.63, 6.00)
arrow(4.13, 2.80, 4.63, 2.80)
arrow(9.15, 6.03, 9.78, 6.03)
arrow(9.15, 3.08, 9.79, 5.12)
arrow(12.6, 4.76, 12.6, 4.39)

fig.subplots_adjust(0, 0, 1, 1)

for extension in ["svg", "pdf"]:
    fig.savefig(
        OUT / f"physics_guided_boosted_trees.{extension}",
        bbox_inches="tight",
        pad_inches=.12,
        facecolor="white"
    )

fig.savefig(
    OUT / "physics_guided_boosted_trees.png",
    dpi=350,
    bbox_inches="tight",
    pad_inches=.12,
    facecolor="white"
)

plt.close(fig)
print("Figure created in:", OUT.resolve())
