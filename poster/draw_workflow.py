"""Draw the residual-learning workflow for the symposium poster (Figure 1)."""

from pathlib import Path

import matplotlib.pyplot as plt

INK = "#202020"
MUTED = "#474747"
ACCENT = "#245767"
RULE = "#a2a2a2"


def draw_workflow(output):
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }):
        fig = plt.figure(figsize=(9.2, 5.11), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

        def label(x, y, text, size=12, color=INK, weight="normal"):
            ax.text(x, y, text, fontsize=size, color=color, weight=weight, va="top")

        def rule(x0, x1, y, color=RULE, width=0.7):
            ax.plot((x0, x1), (y, y), color=color, lw=width)

        def arrow(x0, x1, y):
            ax.annotate("", (x1, y), (x0, y),
                        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": ACCENT})

        label(.035, .957, "Physics-guided residual learning", 19, INK, "bold")
        rule(.035, .965, .885, ACCENT, 1.05)

        columns = (
            (.035, "CFD training data", (
                "Healthy and 30% stenosis",
                "Pointwise velocity, position",
                "and local geometry",
            )),
            (.361, "Analytical prior", (
                "Local parabolic velocity",
                "profile at the prescribed",
                "volumetric flow rate",
            )),
            (.687, "Residual regressor", (
                "Histogram gradient boosting",
                "fit to the difference between",
                "CFD and the analytical prior",
            )),
        )
        for x, heading, lines in columns:
            label(x, .796, heading, 13.7, INK, "bold")
            for i, line in enumerate(lines):
                label(x, .693 - i * .061, line, 11.1, MUTED)
        arrow(.304, .341, .775)
        arrow(.631, .668, .775)

        label(.035, .461, r"Training target:  $u_{\mathrm{CFD}} - u_P$", 13.0, ACCENT)
        label(.535, .461, r"Prediction:  $u_P + \widehat{\Delta u}$", 13.0, ACCENT)

        rule(.035, .965, .335)
        label(.035, .264, "Held-out test", 13.7, INK, "bold")
        label(.035, .174, "Compare predicted axial velocity with CFD on the 50% stenosis geometry.", 12.0)
        label(.035, .095, "The 50% geometry was excluded from training.", 10.8, MUTED)

        fig.savefig(output)
        plt.close(fig)


if __name__ == "__main__":
    draw_workflow(Path(__file__).with_name("workflow.pdf"))
