import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# ============================================================
# IEEE TWO-COLUMN / SINGLE-COLUMN FIGURE STYLE
# Width: ~3.45 in
# Display only — nothing is saved
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],

    # IEEE-style typography
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,

    # Line / axis weights
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,

    # Ticks inside
    "xtick.direction": "in",
    "ytick.direction": "in",

    # Better Times-like math rendering
    "mathtext.fontset": "stix",
})

# ============================================================
# SNR VALUES
# ============================================================

snrs = np.arange(-20, 20, 2)

# ============================================================
# ACCURACY DATA (%)
# ============================================================

data = {
    "RoLA-Net (ours)": [
        10.54, 9.44, 9.86, 11.69, 12.75,
        20.57, 35.82, 54.15, 69.39, 80.90,
        86.54, 90.44, 90.78, 91.59, 90.48,
        92.49, 91.76, 91.24, 92.60, 91.17
    ],

    "MCLDNN": [
        10.18, 9.62, 10.05, 11.10, 14.73,
        26.46, 42.04, 55.91, 66.11, 78.92,
        86.17, 88.89, 89.62, 89.35, 90.39,
        91.04, 91.04, 89.91, 91.27, 90.46
    ],

    "CSPMNet": [
        10.63, 9.58, 9.82, 12.19, 14.31,
        24.96, 39.30, 56.09, 71.63, 81.58,
        89.26, 92.68, 92.68, 92.93, 92.78,
        93.44, 93.55, 92.79, 93.42, 92.49
    ],

    "ULCNN": [
        10.73, 10.57, 11.63, 16.19, 20.89,
        29.78, 35.86, 44.90, 59.52, 72.96,
        81.10, 85.23, 84.66, 86.85, 86.65,
        86.47, 87.46, 86.08, 87.48, 87.39
    ],

    "LWAMCNet": [
        10.68, 10.03, 10.95, 13.01, 14.27,
        23.52, 38.33, 53.42, 66.38, 75.53,
        83.91, 87.24, 87.10, 87.74, 87.96,
        89.28, 90.10, 88.86, 89.54, 89.14
    ]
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
}

# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(3.45, 2.70),
    dpi=150
)

# ============================================================
# MAIN CURVES
# ============================================================

for model_name, acc in data.items():

    st = styles[model_name]
    is_ours = model_name == "RoLA-Net (ours)"

    ax.plot(
        snrs,
        acc,
        color=st["color"],
        marker=st["marker"],
        linestyle="-",
        linewidth=1.45 if is_ours else 1.05,
        markersize=4.0 if is_ours else 3.2,
        markerfacecolor="white",
        markeredgecolor=st["color"],
        markeredgewidth=0.75,
        label=model_name,
        zorder=4 if is_ours else 3
    )

# ============================================================
# MAIN AXIS LABELS
# ============================================================

ax.set_xlabel(
    "Signal-to-Noise Ratio (dB)",
    labelpad=2
)

ax.set_ylabel(
    "Classification Accuracy (%)",
    labelpad=2
)

# ============================================================
# MAIN AXIS TICKS
# ============================================================

ax.set_xticks(snrs)
ax.set_yticks(np.arange(0, 101, 10))

ax.set_xlim(-20, 18)
ax.set_ylim(0, 100)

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
# MAIN GRID
# ============================================================

ax.grid(
    True,
    which="major",
    linestyle="--",
    linewidth=0.4,
    color="0.78",
    alpha=0.8,
    zorder=0
)

# ============================================================
# LEGEND
# Compact IEEE-style legend
# ============================================================

ax.legend(
    loc="lower right",
    fontsize=6.3,
    frameon=False,
    handlelength=1.8,
    handletextpad=0.4,
    borderaxespad=0.3,
    labelspacing=0.25
)

# ============================================================
# INSET: HIGH-SNR ZOOM
# ============================================================



# ============================================================
# MAIN SPINES
# ============================================================

for spine in ax.spines.values():
    spine.set_linewidth(0.8)

# ============================================================
# COMPACT IEEE LAYOUT
# ============================================================

plt.tight_layout(pad=0.45)

# ============================================================
# DISPLAY ONLY
# No PNG/PDF is saved
# ============================================================

plt.show()















