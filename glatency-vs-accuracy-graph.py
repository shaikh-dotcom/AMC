import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, FuncFormatter


# ============================================================
# IEEE TWO-COLUMN / SINGLE-COLUMN FIGURE
#
# Graph 3: Accuracy vs. Inference Latency
#
# Three panels:
#   (a) B = 1
#   (b) B = 10
#   (c) B = 100
#
# Encoding:
#   MODEL   = marker style
#   CPU     = blue
#   GPU     = red
#   Bubble area = parameter count
#
# Latency is displayed in milliseconds (ms)
# ============================================================


# ============================================================
# IEEE-STYLE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],

    "font.size": 7.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.5,

    "axes.linewidth": 0.75,

    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "mathtext.fontset": "stix",
})


# ============================================================
# DATA
# ============================================================

data = {

    "MCLDNN": {
        "params": 406399,
        "acc": 61.27,
        "cpu": {
            1: 1.2396e-3,
            10: 4.1830e-4,
            100: 3.0070e-4,
        },
        "gpu": {
            1: 9.8270e-4,
            10: 9.9800e-5,
            100: 2.9600e-5,
        },
    },

    "SCNN": {
        "params": 104011,
        "acc": 55.50,
        "cpu": {
            1: 2.6320e-4,
            10: 5.4000e-5,
            100: 2.4100e-5,
        },
        "gpu": {
            1: 3.0150e-4,
            10: 2.9500e-5,
            100: 3.3000e-6,
        },
    },

    "LWAMCNet": {
        "params": 21547,
        "acc": 59.95,
        "cpu": {
            1: 1.6367e-3,
            10: 2.4020e-4,
            100: 4.3600e-5,
        },
        "gpu": {
            1: 1.7754e-3,
            10: 1.8550e-4,
            100: 1.8100e-5,
        },
    },

    "RoLA-Net (ours)": {
        "params": 23971,
        "acc": 61.33,
        "cpu": {
            1: 2.0782e-3,
            10: 3.3830e-4,
            100: 6.0400e-5,
        },
        "gpu": {
            1: 3.2094e-3,
            10: 3.1320e-4,
            100: 3.2100e-5,
        },
    },

    "ULCNN": {
        "params": 9287,
        "acc": 58.70,
        "cpu": {
            1: 1.4506e-3,
            10: 2.4920e-4,
            100: 3.7500e-5,
        },
        "gpu": {
            1: 2.9126e-3,
            10: 3.1830e-4,
            100: 3.3100e-5,
        },
    },

    "CSPMNet": {
        "params": 240972,
        "acc": 62.92,
        "cpu": {
            1: 4.4732e-3,
            10: 8.4760e-4,
            100: 4.1220e-4,
        },
        "gpu": {
            1: 1.6317e-3,
            10: 1.7870e-4,
            100: 2.1800e-5,
        },
    },
}


# ============================================================
# MODEL MARKERS
# ============================================================

markers = {
    "MCLDNN":          "o",   # circle
    "SCNN":            "s",   # square
    "LWAMCNet":        "^",   # triangle
    "RoLA-Net (ours)": "D",   # diamond
    "ULCNN":           "P",   # plus-filled
    "CSPMNet":         "X",   # x-filled
}


# ============================================================
# HARDWARE COLORS
#
# CPU = blue
# GPU = red
# ============================================================

CPU_COLOR = "tab:blue"
GPU_COLOR = "tab:red"


# ============================================================
# BUBBLE SIZE
# ============================================================

all_params = np.array([
    d["params"] for d in data.values()
])

p_min = all_params.min()
p_max = all_params.max()


def bubble_size(params):

    norm = (
        np.sqrt(params) - np.sqrt(p_min)
    ) / (
        np.sqrt(p_max) - np.sqrt(p_min)
    )

    return 28 + 85 * norm


# ============================================================
# LATENCY CONVERSION
#
# Original values are seconds/sample.
# Convert to milliseconds/sample.
# ============================================================

def ms(seconds):
    return seconds * 1000.0


# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(3.45, 2.55),
    dpi=150,
    sharey=True
)


# ============================================================
# PANEL INFORMATION
# ============================================================

batches = [1, 10, 100]

panel_labels = [
    "(a) B=1",
    "(b) B=10",
    "(c) B=100"
]


# ============================================================
# CUSTOM LOG TICK FORMATTER
#
# Keeps x-axis labels compact:
#   0.01
#   0.1
#   1
#   10
# ============================================================

def log_ms_formatter(value, position):

    if value <= 0:
        return ""

    exponent = np.log10(value)

    # Only label exact powers of ten
    if not np.isclose(exponent, round(exponent), atol=1e-8):
        return ""

    if value >= 1:
        return f"{value:g}"

    if value >= 0.01:
        return f"{value:.2g}"

    return f"{value:.1e}"


# ============================================================
# PLOT
# ============================================================

for ax, batch, panel_label in zip(
    axes,
    batches,
    panel_labels
):

    for model_name, d in data.items():

        marker = markers[model_name]
        is_ours = model_name == "RoLA-Net (ours)"

        y = d["acc"]

        cpu_x = ms(d["cpu"][batch])
        gpu_x = ms(d["gpu"][batch])

        size = bubble_size(d["params"])

        # ----------------------------------------------------
        # CPU-GPU connecting line
        # ----------------------------------------------------

        ax.plot(
            [cpu_x, gpu_x],
            [y, y],
            color="0.55",
            linewidth=0.45,
            alpha=0.55,
            zorder=2
        )

        # ----------------------------------------------------
        # WHITE HALO
        # ----------------------------------------------------

        halo_size = size + 15

        ax.scatter(
            cpu_x,
            y,
            s=halo_size,
            marker=marker,
            facecolor="white",
            edgecolor="white",
            linewidth=2.0,
            zorder=3
        )

        ax.scatter(
            gpu_x,
            y,
            s=halo_size,
            marker=marker,
            facecolor="white",
            edgecolor="white",
            linewidth=2.0,
            zorder=3
        )

        # ----------------------------------------------------
        # CPU
        # BLUE = CPU
        # ----------------------------------------------------

        ax.scatter(
            cpu_x,
            y,
            s=size * (1.20 if is_ours else 1.0),
            marker=marker,
            facecolor=CPU_COLOR,
            edgecolor="black",
            linewidth=0.65,
            alpha=0.95,
            zorder=5
        )

        # ----------------------------------------------------
        # GPU
        # RED = GPU
        # ----------------------------------------------------

        ax.scatter(
            gpu_x,
            y,
            s=size * (1.20 if is_ours else 1.0),
            marker=marker,
            facecolor=GPU_COLOR,
            edgecolor="black",
            linewidth=0.65,
            alpha=0.95,
            zorder=5
        )

        # ----------------------------------------------------
        # RoLA-Net HIGHLIGHT
        # ----------------------------------------------------

        if is_ours:

            ax.scatter(
                cpu_x,
                y,
                s=size * 1.85,
                marker=marker,
                facecolor="none",
                edgecolor="black",
                linewidth=1.0,
                zorder=6
            )

            ax.scatter(
                gpu_x,
                y,
                s=size * 1.85,
                marker=marker,
                facecolor="none",
                edgecolor="black",
                linewidth=1.0,
                zorder=6
            )

    # --------------------------------------------------------
    # PANEL LABEL
    # --------------------------------------------------------

    ax.text(
        0.04,
        0.96,
        panel_label,
        transform=ax.transAxes,
        fontsize=7.2,
        fontweight="bold",
        va="top",
        ha="left"
    )

    # --------------------------------------------------------
    # LOG X AXIS
    # --------------------------------------------------------

    ax.set_xscale("log")

    # Major ticks only at powers of 10
    ax.xaxis.set_major_locator(
        LogLocator(
            base=10,
            subs=(1.0,)
        )
    )

    # Minor ticks
    ax.xaxis.set_minor_locator(
        LogLocator(
            base=10,
            subs=np.arange(2, 10) * 0.1
        )
    )

    # Custom compact labels
    ax.xaxis.set_major_formatter(
        FuncFormatter(log_ms_formatter)
    )

    # --------------------------------------------------------
    # GRID
    # --------------------------------------------------------

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.35,
        color="0.80",
        alpha=0.8,
        zorder=0
    )

    ax.grid(
        True,
        which="minor",
        linestyle=":",
        linewidth=0.25,
        color="0.88",
        alpha=0.65,
        zorder=0
    )

    # --------------------------------------------------------
    # TICKS
    # --------------------------------------------------------

    ax.tick_params(
        axis="both",
        which="major",
        length=2.8,
        width=0.6,
        pad=2
    )

    ax.tick_params(
        axis="x",
        which="minor",
        length=1.5,
        width=0.4,
        labelbottom=False
    )

    ax.tick_params(
        axis="y",
        which="minor",
        length=1.5,
        width=0.4
    )

    # --------------------------------------------------------
    # SPINES
    # --------------------------------------------------------

    for spine in ax.spines.values():
        spine.set_linewidth(0.75)


# ============================================================
# PANEL-SPECIFIC X LIMITS
#
# Values are now in milliseconds.
# ============================================================

axes[0].set_xlim(0.15, 5.5)
axes[1].set_xlim(0.02, 1.2)
axes[2].set_xlim(0.002, 0.55)


# ============================================================
# Y AXIS
# ============================================================

axes[0].set_ylabel(
    "Average Accuracy (%)",
    labelpad=2
)

axes[0].set_ylim(53, 65)

axes[0].set_yticks(
    np.arange(54, 65, 2)
)


# ============================================================
# SHARED X LABEL
# ============================================================

fig.text(
    0.50,
    0.015,
    "Inference Latency (ms/sample, log scale)",
    ha="center",
    va="bottom",
    fontsize=8.5
)


# ============================================================
# MODEL LEGEND
#
# MODEL = marker shape
#
# Moved LOWER than before so it is fully visible.
# ============================================================

model_handles = []

for model_name in data.keys():

    is_ours = model_name == "RoLA-Net (ours)"

    handle = Line2D(
        [0],
        [0],
        marker=markers[model_name],
        linestyle="None",
        markersize=5.8 if is_ours else 5.0,
        markerfacecolor="0.55",
        markeredgecolor="black",
        markeredgewidth=0.65,
        label=model_name
    )

    model_handles.append(handle)


fig.legend(
    handles=model_handles,
    loc="upper center",
    bbox_to_anchor=(0.50, 1.005),
    ncol=3,
    fontsize=5.4,
    frameon=False,
    handletextpad=0.30,
    columnspacing=0.75,
    labelspacing=0.15
)


# ============================================================
# HARDWARE LEGEND
#
# CPU = BLUE
# GPU = RED
# ============================================================

cpu_handle = Line2D(
    [0],
    [0],
    marker="o",
    linestyle="None",
    markersize=5.0,
    markerfacecolor=CPU_COLOR,
    markeredgecolor="black",
    markeredgewidth=0.6,
    label="CPU"
)

gpu_handle = Line2D(
    [0],
    [0],
    marker="o",
    linestyle="None",
    markersize=5.0,
    markerfacecolor=GPU_COLOR,
    markeredgecolor="black",
    markeredgewidth=0.6,
    label="GPU"
)


axes[2].legend(
    handles=[cpu_handle, gpu_handle],
    loc="lower right",
    fontsize=5.5,
    frameon=False,
    handletextpad=0.3,
    labelspacing=0.2,
    borderpad=0.1
)


# ============================================================
# FINAL LAYOUT
# ============================================================

plt.tight_layout(
    rect=[0.0, 0.075, 1.0, 0.92],
    w_pad=0.35
)


# ============================================================
# DISPLAY ONLY
# ============================================================

plt.show()