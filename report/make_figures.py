import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def box(ax, x, y, w, h, text, fc="#eaf1fb", ec="#2b5797", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs)

def arrow(ax, a, b, text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.2, color="#333"))
    if text:
        ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + 0.12, text, ha="center", fontsize=7.5)

# Fig 5.1: federated architecture
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.set_xlim(0, 10); ax.set_ylim(-0.8, 5.5); ax.axis("off")
for i in range(5):
    y = 4.5 - i*1.0
    box(ax, 0.2, y-0.35, 2.6, 0.7, f"Client {i+1}\n1,000 private pairs", fc="#fff4e0", ec="#c77c00", fs=8)
    box(ax, 3.3, y-0.35, 1.9, 0.7, "Local training\n(plain or DP-SGD)", fs=8)
    arrow(ax, (2.8, y), (3.3, y)); arrow(ax, (5.2, y), (6.5, 2.5 + (y-2.5)*0.3))
box(ax, 6.5, 2.0, 1.7, 1.0, "Server\nFedAvg\n(weighted mean)", fc="#e6f4ea", ec="#2e7d32")
box(ax, 8.5, 2.0, 1.4, 1.0, "Global\nreward model", fc="#e6f4ea", ec="#2e7d32")
arrow(ax, (8.2, 2.5), (8.5, 2.5))
ax.text(5.0, -0.5, "Only trainable weights travel. Raw preference pairs never leave a client.\nNew global weights are sent back each round.", fontsize=8, ha="center", style="italic")
plt.savefig("figures/fig_architecture.png", dpi=200, bbox_inches="tight"); plt.close()

# Fig 5.2: DP-SGD step
fig, ax = plt.subplots(figsize=(8, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
steps = ["1. Poisson-sample\na batch of pairs", "2. Gradient of each\npair separately", "3. Clip each to\nL2 norm 1.0", "4. Sum, add Gaussian\nnoise (sigma x 1.0)", "5. Divide by batch\nsize, update"]
for i, t in enumerate(steps):
    box(ax, 0.1 + i*2.0, 1.0, 1.7, 1.0, t, fs=8)
    if i < 4: arrow(ax, (1.8 + i*2.0, 1.5), (2.1 + i*2.0, 1.5))
ax.text(5, 0.4, "Repeated inside every client. Opacus RDP accountant converts (sigma, sampling rate, steps) into epsilon.", ha="center", fontsize=8, style="italic")
plt.savefig("figures/fig_dpsgd.png", dpi=200, bbox_inches="tight"); plt.close()
