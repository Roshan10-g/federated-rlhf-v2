"""The two report charts. Each function saves a PNG and returns the figure."""
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1d1d1b", "#8a8780", "#e6e3dc"
COLOURS = {"centralized": "#1d1d1b", "federated": "#2f5d8a", "dp": "#b5542c"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False}


def training_curves(curves, path):
    """Validation accuracy after each epoch (centralized) or round (federated)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        steps = 1
        for name in ["centralized", "federated"]:
            pts = curves[name]
            steps = max(steps, len(pts))
            ax.plot([p["step"] for p in pts], [p["val_accuracy"] * 100 for p in pts],
                    marker="o", lw=2, color=COLOURS[name], label=name)
        for i, (sigma, pts) in enumerate(curves["dp"].items()):
            ax.plot([p["step"] for p in pts], [p["val_accuracy"] * 100 for p in pts], marker="o", lw=1.5, ls="--",
                    color=COLOURS["dp"], alpha=max(0.3, 1.0 - 0.25 * i), label=f"federated + DP (sigma {sigma})")
        ax.axhline(50, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("pass over the training data (epoch / round)")
        ax.set_ylabel("validation accuracy (%)")
        ax.set_xticks(range(1, steps + 1))
        ax.grid(axis="y", color=GRID)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    return fig


def privacy_vs_accuracy(dp_sweep, test_results, path):
    """Measured test accuracy at each noise level, against the non-private references."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        sweep = sorted(dp_sweep, key=lambda d: d["epsilon"])
        ax.plot([d["epsilon"] for d in sweep], [d["test_accuracy"] * 100 for d in sweep],
                marker="o", lw=2, color=COLOURS["dp"], label="federated + DP")
        for d in sweep:
            ax.annotate(f"sigma {d['noise_multiplier']}", (d["epsilon"], d["test_accuracy"] * 100),
                        textcoords="offset points", xytext=(6, -12), fontsize=8, color=MUTED)
        for name, ls in [("centralized", "-"), ("federated", "--"), ("longer_answer", ":"), ("untrained", ":")]:
            y = test_results[name]["accuracy"] * 100
            ax.axhline(y, color=COLOURS.get(name, MUTED), lw=1, ls=ls)
            ax.text(ax.get_xlim()[1], y, f" {name}", va="center", fontsize=8, color=COLOURS.get(name, MUTED))
        ax.set_xlabel("privacy budget epsilon (lower = more private)")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(axis="y", color=GRID)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    return fig
