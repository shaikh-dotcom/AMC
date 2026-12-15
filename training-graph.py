import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "legend.fontsize": 6.3,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ============================================================
# Use the folder where this Python file is located
# ============================================================
UP = Path(__file__).resolve().parent

files = {
    "RoLA-Net (ours)": "rola_net_training_history.csv",
    "MCLDNN": "mcldnn_training_history.csv",
    "CSPMNet": "cspmnet_training_history.csv",
    "ULCNN": "ulcnn_training_history.csv",
    "LWAMCNet": "lwamcnet_training_history.csv",
    "SCNN": "scnn_training_history.csv",
}

styles = {
    "RoLA-Net (ours)": dict(color="#d62728", marker="o"),
    "MCLDNN": dict(color="#1f77b4", marker="s"),
    "CSPMNet": dict(color="#2ca02c", marker="^"),
    "ULCNN": dict(color="#9467bd", marker="D"),
    "LWAMCNet": dict(color="#ff7f0e", marker="v"),
    "SCNN": dict(color="#7f7f7f", marker="x"),
}

# ============================================================
# Load training histories
# ============================================================
data = {}

for name, fname in files.items():

    filepath = UP / fname

    if not filepath.exists():
        raise FileNotFoundError(
            f"\nFile not found:\n{filepath}\n\n"
            f"Make sure '{fname}' is in the same folder as this script."
        )

    df = pd.read_csv(filepath)

    best_rows = df.loc[df["is_best"] == 1]

    if best_rows.empty:
        raise ValueError(
            f"No best checkpoint found in {fname}. "
            f"Expected at least one row where is_best == 1."
        )

    best_epoch = int(best_rows["epoch"].max())

    data[name] = (df, best_epoch)

# ============================================================
# Create figure
# ============================================================
fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.16, 2.75),
    dpi=300
)

ax0, ax1 = axes

# ============================================================
# Plot models
# ============================================================
for name, (df, best_epoch) in data.items():

    st = styles[name]
    is_ours = name == "RoLA-Net (ours)"

    lw = 1.3 if is_ours else 0.9
    marker_size = 2.6 if is_ours else 2.0
    zorder = 4 if is_ours else 2
    alpha = 1.0 if is_ours else 0.85

    me = max(1, len(df) // 12)

    best_row = df.loc[df["epoch"] == best_epoch].iloc[0]

    # --------------------------------------------------------
    # Validation loss
    # --------------------------------------------------------
    ax0.plot(
        df["epoch"],
        df["val_loss"],
        color=st["color"],
        lw=lw,
        marker=st["marker"],
        markersize=marker_size,
        markevery=me,
        label=name,
        zorder=zorder,
        alpha=alpha
    )

    ax0.scatter(
        [best_epoch],
        [best_row["val_loss"]],
        color=st["color"],
        edgecolor="black",
        linewidth=0.6,
        marker="*",
        s=60 if is_ours else 40,
        zorder=6
    )

    # --------------------------------------------------------
    # Validation accuracy
    # --------------------------------------------------------
    ax1.plot(
        df["epoch"],
        df["val_acc"],
        color=st["color"],
        lw=lw,
        marker=st["marker"],
        markersize=marker_size,
        markevery=me,
        label=name,
        zorder=zorder,
        alpha=alpha
    )

    ax1.scatter(
        [best_epoch],
        [best_row["val_acc"]],
        color=st["color"],
        edgecolor="black",
        linewidth=0.6,
        marker="*",
        s=60 if is_ours else 40,
        zorder=6
    )

# ============================================================
# Axis formatting
# ============================================================
for ax, ylabel in [
    (ax0, "Validation loss"),
    (ax1, "Validation accuracy (%)")
]:

    ax.set_xlabel("Epoch", labelpad=2)
    ax.set_ylabel(ylabel, labelpad=2)

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.4,
        alpha=0.45
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        direction="in",
        length=2.5,
        width=0.6,
        top=True,
        right=True
    )

    ax.xaxis.set_major_locator(
        mticker.MaxNLocator(
            integer=True,
            nbins=7
        )
    )

# ============================================================
# Shared legend
# ============================================================
handles, labels = ax0.get_legend_handles_labels()

star_handle = plt.Line2D(
    [],
    [],
    color="black",
    marker="*",
    linestyle="None",
    markersize=7,
    markeredgecolor="black",
    label="Checkpoint (best) epoch"
)

handles.append(star_handle)
labels.append("Checkpoint (best) epoch")

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.5, -0.14),
    handlelength=1.6,
    columnspacing=1.0,
    labelspacing=0.3
)

# ============================================================
# Layout
# ============================================================
fig.tight_layout(
    pad=0.4,
    w_pad=1.6
)

# ============================================================
# SHOW ONLY — NOTHING IS SAVED
# ============================================================
plt.show()