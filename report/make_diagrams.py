"""Draws the two report diagrams: system architecture and one federated round (sequence)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
INK, BLUE, GREEN, ORANGE, GREY = "#1f2937", "#dbeafe", "#dcfce7", "#ffedd5", "#f3f4f6"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, label="", dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.3, color=INK, ls="--" if dashed else "-"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=8, color=INK)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
    box(ax, 3.4, 5.3, 3.2, 0.7, "UltraFeedback (Hugging Face)\n(prompt, chosen, rejected)", GREY, 9, True)
    box(ax, 3.4, 4.2, 3.2, 0.7, "data.py: clean, dedupe, split\n5000 train / 500 val / 1000 test", BLUE)
    arrow(ax, 5, 5.3, 5, 4.9)
    # three training paths
    box(ax, 0.2, 2.5, 2.8, 1.1, "Centralized\nall 5000 pairs on one server\n3 epochs (baseline)", ORANGE, 9, True)
    box(ax, 3.6, 2.5, 2.8, 1.1, "Federated (FedAvg)\n5 clients x 1000 pairs\n3 rounds", GREEN, 9, True)
    box(ax, 7.0, 2.5, 2.8, 1.1, "Federated + DP-SGD\nclip 1.0 + Gaussian noise\nsigma in {0.6, 1.0, 1.5}", GREEN, 9, True)
    for x in (1.6, 5.0, 8.4):
        arrow(ax, 5, 4.2, x, 3.6)
    box(ax, 1.2, 1.2, 7.6, 0.7, "model.py: DistilBERT reward model (last 2 blocks + head trained)  |  Bradley-Terry loss", BLUE)
    for x in (1.6, 5.0, 8.4):
        arrow(ax, x, 2.5, x, 1.9)
    box(ax, 0.2, 0.1, 3.0, 0.7, "evaluation.py\ntest accuracy +/- 95% CI", GREY)
    box(ax, 3.5, 0.1, 3.0, 0.7, "artifacts/\n.pt weights, results.json, plots", GREY)
    box(ax, 6.8, 0.1, 3.0, 0.7, "app/app.py (Gradio)\nQwen2.5-0.5B writes 4 answers", GREY)
    arrow(ax, 3.2, 0.45, 3.5, 0.45); arrow(ax, 6.5, 0.45, 6.8, 0.45)
    arrow(ax, 5, 1.2, 5, 0.8)
    fig.savefig(os.path.join(OUT, "architecture.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def sequence():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
    actors = {"Server": 1.5, "Client i (private data)": 5.0, "DP-SGD + accountant": 8.5}
    for name, x in actors.items():
        box(ax, x - 1.2, 5.0, 2.4, 0.5, name, BLUE, 9, True)
        ax.plot([x, x], [0.2, 5.0], color=INK, lw=0.8, ls=":")
    steps = [
        (1.5, 5.0, 4.5, "1. send global trainable weights (14.8M params)"),
        (5.0, 5.0, 3.9, "2. local training on own pairs (never uploaded)"),
        (5.0, 8.5, 3.3, "3. clip each pair to norm 1.0, add Gaussian noise"),
        (8.5, 5.0, 2.7, "4. noised update; epsilon from RDP accountant"),
        (5.0, 1.5, 2.1, "5. send clipped+noised trainable weights only"),
        (1.5, 1.5, 1.5, "6. FedAvg weighted by n_pairs, evaluate on validation"),
    ]
    for x1, x2, y, label in steps:
        if x1 == x2:
            ax.text(x1 + 0.15, y, label, fontsize=8.5, color=INK, va="center", bbox=dict(fc="white", ec="none", pad=1.5))
            ax.plot([x1], [y], "o", color=INK, ms=4)
        else:
            arrow(ax, x1, y, x2, y)
            ax.text((x1 + x2) / 2, y + 0.12, label, ha="center", fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(5, 0.05, "Repeat for 3 rounds; all 5 clients take part in every round", ha="center", fontsize=9, style="italic")
    fig.savefig(os.path.join(OUT, "sequence.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture(); sequence(); print("ok")
