import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Domain-Shift Degradation Radar Chart
# Data from Table 7
# ============================================================

conditions = [
    "Rician K=10",
    "Rician K=3",
    "Rician K=1",
    "Rayleigh K=0",
    "CFO"
]

# Clean accuracy from Table 7
clean = {
    "CSPMNet": 62.98,
    "ULCNN": 58.70,
    "MCLDNN": 61.27,
    "SCNN": 55.60,
    "LWAMCNet": 59.95,
    "RoLA-Net": 61.33,
}

# Shifted accuracy from Table 7
shifted = {
    "CSPMNet":  [52.32, 44.31, 38.74, 36.46, 50.97],
    "ULCNN":    [49.66, 43.12, 38.56, 36.74, 40.81],
    "MCLDNN":   [53.99, 47.03, 41.81, 39.61, 43.39],
    "SCNN":     [43.43, 36.80, 31.89, 30.35, 49.06],
    "LWAMCNet": [45.33, 37.95, 32.88, 31.56, 49.97],
    "RoLA-Net": [53.13, 45.53, 39.99, 37.67, 50.22],
}

# ============================================================
# Calculate degradation = Clean - shifted accuracy
# ============================================================

degradation = {}

for model in shifted:
    degradation[model] = [
        clean[model] - value
        for value in shifted[model]
    ]

# ============================================================
# Colors
# ============================================================

colors = {
    "CSPMNet":  "#2ca02c",
    "ULCNN":    "#9467bd",
    "MCLDNN":   "#1f77b4",
    "SCNN":     "#7f7f7f",
    "LWAMCNet": "#ff7f0e",
    "RoLA-Net": "#d62728",
}

# ============================================================
# Radar geometry
# ============================================================

N = len(conditions)

angles = np.linspace(
    0,
    2 * np.pi,
    N,
    endpoint=False
).tolist()

# Close the radar polygon
angles += angles[:1]

# ============================================================
# Figure
# ============================================================

fig = plt.figure(figsize=(6.2, 5.2))

ax = plt.subplot(
    111,
    polar=True
)

# Put first condition at the top
ax.set_theta_offset(np.pi / 2)

# Clockwise direction
ax.set_theta_direction(-1)

# ============================================================
# Plot each model
# ============================================================

for model in degradation:

    values = degradation[model]

    values += values[:1]

    ax.plot(
        angles,
        values,
        linewidth=1.8,
        color=colors[model],
        label=model
    )

    ax.fill(
        angles,
        values,
        color=colors[model],
        alpha=0.08
    )

# ============================================================
# Axis labels
# ============================================================

ax.set_xticks(angles[:-1])

ax.set_xticklabels(
    conditions,
    fontsize=9
)

# ============================================================
# Radial scale
# ============================================================

ax.set_ylim(0, 30)

ax.set_yticks([0, 5, 10, 15, 20, 25, 30])

ax.set_yticklabels(
    [
        "0",
        "5",
        "10",
        "15",
        "20",
        "25",
        "30"
    ],
    fontsize=7
)

ax.set_ylabel(
    "Accuracy Degradation (percentage points)",
    labelpad=18,
    fontsize=9
)

# ============================================================
# Grid
# ============================================================

ax.grid(
    linestyle="--",
    linewidth=0.5,
    alpha=0.45
)

# ============================================================
# Legend
# ============================================================

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    frameon=False,
    fontsize=8
)

# ============================================================
# Show only — NO SAVING
# ============================================================

plt.tight_layout()

plt.show()