import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})

UP = "."
OUT = "."

MODELS = [
    ("rola_net", "RoLA-Net (ours)"),
    ("cspmnet",  "CSPMNet"),
    ("mcldnn",   "MCLDNN"),
    ("lwamcnet", "LWAMCNet"),
    ("ulcnn",    "ULCNN"),
    ("scnn",     "SCNN"),
]

def load_cm(name):
    cm = pd.read_csv(f"{UP}/{name}_confusion_matrix.csv", index_col=0)
    labels = cm.columns.tolist()
    mat = cm.values.astype(float)
    mat_norm = mat / mat.sum(axis=1, keepdims=True) * 100.0
    return mat_norm, labels

fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.7), dpi=300)
axes = axes.flatten()

im = None
for ax, (key, title) in zip(axes, MODELS):
    mat_norm, labels = load_cm(key)
    n = len(labels)
    is_ours = key == "rola_net"

    im = ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=100, aspect="equal")

    for i in range(n):
        for j in range(n):
            val = mat_norm[i, j]
            if val < 0.5:
                continue
            color = "white" if val > 55 else "black"
            txt = f"{val:.0f}" if val >= 10 else f"{val:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=3.8, color=color)

    ax.set_title(title, fontsize=7.5, pad=14,
                 fontweight="bold" if is_ours else "normal",
                 color="#d62728" if is_ours else "black")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=5.0)
    ax.set_yticklabels(labels, fontsize=5.0)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=1.5, width=0.4, pad=1.5)

    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

fig.subplots_adjust(left=0.06, right=0.90, top=0.90, bottom=0.08,
                     wspace=0.35, hspace=0.3)

cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cbar.set_label("Row-normalized accuracy (%)", fontsize=7.5, labelpad=3)
cbar.ax.tick_params(labelsize=6.3, length=1.5, width=0.4)

fig.savefig(f"{OUT}/fig_all_models_confusion_matrix.pdf", bbox_inches="tight")
plt.close(fig)
print("Done.")