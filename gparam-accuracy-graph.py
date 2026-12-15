import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# IEEE SINGLE-COLUMN / TWO-COLUMN PAPER FIGURE STYLE
# Width: ~3.45 in (typical IEEE column width)
# Display only — nothing is saved
# ============================================================

# ------------------------------------------------------------
# Font: Times New Roman / Times-like serif
# ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],

    # IEEE-style text sizing
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,

    # Cleaner rendering
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,

    # Tick direction
    "xtick.direction": "in",
    "ytick.direction": "in",

    # PDF-like math font if equations are added later
    "mathtext.fontset": "stix",
})

# ============================================================
# DATA
# Parameters in thousands (K)
# Accuracy in percent
# ============================================================

data = {
    "RoLA-Net (ours)": {"params": 23.97,  "acc": 61.33},
    "MCLDNN":          {"params": 406.40, "acc": 61.27},
    "CSPMNet":         {"params": 240.97, "acc": 62.92},
    "ULCNN":           {"params": 9.29,   "acc": 58.70},
    "LWAMCNet":        {"params": 21.55,  "acc": 59.95},
    "SCNN":            {"params": 104.01, "acc": 55.50},
}

# ============================================================
# MODEL STYLES
# ============================================================

styles = {
    "RoLA-Net (ours)": {"color": "tab:red",    "marker": "o"},
    "MCLDNN":          {"color": "tab:blue",   "marker": "s"},
    "CSPMNet":         {"color": "tab:green",  "marker": "^"},
    "ULCNN":           {"color": "tab:purple", "marker": "D"},
    "LWAMCNet":        {"color": "tab:orange", "marker": "v"},
    "SCNN":            {"color": "tab:gray",   "marker": "x"},
}

# ============================================================
# LABEL POSITIONS
# Tuned for compact IEEE figure
# ============================================================

label_offsets = {
    "RoLA-Net (ours)": (5, 5, "left"),
    "MCLDNN":          (-6, -1, "right"),
    "CSPMNet":         (5, 5, "left"),
    "ULCNN":           (5, -8, "left"),
    "LWAMCNet":        (-6, -9, "right"),
    "SCNN":            (5, 5, "left"),
}

# ============================================================
# FIGURE SIZE
# ============================================================

fig, ax = plt.subplots(
    figsize=(3.45, 2.65),
    dpi=150
)

# ============================================================
# PLOT
# ============================================================

for model_name, d in data.items():

    st = styles[model_name]
    is_ours = model_name == "RoLA-Net (ours)"

    # --------------------------------------------------------
    # Scatter markers
    # --------------------------------------------------------

    if st["marker"] == "x":

        ax.scatter(
            d["params"],
            d["acc"],
            s=48,
            color=st["color"],
            marker=st["marker"],
            linewidth=1.2,
            zorder=4
        )

    else:

        ax.scatter(
            d["params"],
            d["acc"],
            s=65 if is_ours else 48,
            color=st["color"],
            marker=st["marker"],
            edgecolor="black",
            linewidth=0.75,
            zorder=5 if is_ours else 4
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    dx, dy, ha = label_offsets[model_name]

    ax.annotate(
        model_name,
        (d["params"], d["acc"]),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va="center",
        fontsize=7.2,
        fontweight="bold" if is_ours else "normal",
        clip_on=True
    )

# ============================================================
# AXES
# ============================================================

ax.set_xscale("log")

ax.set_xlabel(
    "Trainable Parameters (K)",
    labelpad=2
)

ax.set_ylabel(
    "Average Accuracy (%)",
    labelpad=2
)

# ============================================================
# LIMITS
# ============================================================

ax.set_xlim(6, 600)
ax.set_ylim(53, 66)

# ============================================================
# GRID
# ============================================================

ax.grid(
    True,
    which="major",
    linestyle="--",
    linewidth=0.45,
    color="0.75",
    alpha=0.8,
    zorder=0
)

ax.grid(
    True,
    which="minor",
    linestyle=":",
    linewidth=0.3,
    color="0.85",
    alpha=0.65,
    zorder=0
)

# ============================================================
# TICKS
# ============================================================

ax.tick_params(
    axis="both",
    which="major",
    length=3.0,
    width=0.7,
    pad=2
)

ax.tick_params(
    axis="both",
    which="minor",
    length=1.8,
    width=0.45
)

# ============================================================
# SPINES
# ============================================================

for spine in ax.spines.values():
    spine.set_linewidth(0.8)

# ============================================================
# COMPACT LAYOUT
# ============================================================

plt.tight_layout(pad=0.5)

# ============================================================
# SHOW ONLY
# ============================================================

plt.show()