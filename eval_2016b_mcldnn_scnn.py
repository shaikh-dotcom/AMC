# eval_2016b_mcldnn_scnn.py
# ------------------------------------------------------------
# Unseen-dataset evaluation on RadioML2016.10b
#
# Models:
#   1. MCLDNN
#   2. SCNN
#
# Both models:
#   - use the exact training architectures provided previously
#   - load checkpoints trained on amc_data_split.pt
#   - are evaluated directly on 2016.10b WITHOUT retraining
#   - use the class mapping from the original training dataset
#
# Outputs:
#   - dropped 2016.10b classes
#   - total evaluation samples
#   - unrestricted accuracy
#   - optional AM-SSB-masked accuracy
#   - accuracy per SNR
#   - CSV containing all results
# ------------------------------------------------------------

import os
import pickle
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIG
# ============================================================

DATA_10B = "RML2016.10b.dat"
TRAIN_SPLIT = "amc_data_split.pt"

MCLDNN_CHECKPOINT = "mcldnn_best.pt"
SCNN_CHECKPOINT = "scnn_best.pt"

BATCH_SIZE = 256

OUTPUT_CSV = "radioML2016_10b_mcldnn_scnn.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}\n")


# ============================================================
# MCLDNN
# EXACT SAME ARCHITECTURE AS TRAINING
# ============================================================

class MCLDNN(nn.Module):

    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()

        self.dropout_p = dropout

        self.conv_iq = nn.Conv2d(
            1, 50,
            kernel_size=(2, 8),
            padding=(0, 4)
        )

        self.conv_i = nn.Conv1d(
            1, 50,
            kernel_size=8,
            padding=7
        )

        self.conv_q = nn.Conv1d(
            1, 50,
            kernel_size=8,
            padding=7
        )

        self.conv_merge = nn.Conv2d(
            50, 50,
            kernel_size=(1, 8),
            padding=(0, 4)
        )

        self.conv_final = nn.Conv2d(
            100, 100,
            kernel_size=(2, 5),
            padding=(0, 0)
        )

        self.pre_lstm_bn = nn.BatchNorm1d(100)

        self.lstm1 = nn.LSTM(
            input_size=100,
            hidden_size=128,
            batch_first=True
        )

        self.lstm2 = nn.LSTM(
            input_size=128,
            hidden_size=128,
            batch_first=True
        )

        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc_out = nn.Linear(128, num_classes)

        self.drop = nn.Dropout(self.dropout_p)

    def forward(self, x):

        # x = (B, 2, 128)

        iq = x.unsqueeze(1)

        i = x[:, 0:1, :]
        q = x[:, 1:2, :]

        x1 = F.relu(self.conv_iq(iq))
        x2 = F.relu(self.conv_i(i))
        x3 = F.relu(self.conv_q(q))

        t_ref = x1.shape[-1]

        x2 = x2[..., :t_ref]
        x3 = x3[..., :t_ref]

        x2r = x2.unsqueeze(2)
        x3r = x3.unsqueeze(2)

        x_cat = torch.cat(
            [x2r, x3r],
            dim=2
        )

        x_cat = F.relu(
            self.conv_merge(x_cat)
        )

        t_common = min(
            x1.shape[-1],
            x_cat.shape[-1]
        )

        x1c = x1[..., :t_common]
        xcatc = x_cat[:, :, :1, :t_common]

        x4 = torch.cat(
            [x1c, xcatc],
            dim=1
        )

        if x4.shape[2] == 1:
            x4 = torch.cat(
                [x4, x4],
                dim=2
            )

        x5 = F.relu(
            self.conv_final(x4)
        )

        x5 = x5.squeeze(2)

        x5 = self.pre_lstm_bn(x5)

        seq = x5.transpose(
            1, 2
        ).contiguous()

        seq, _ = self.lstm1(seq)
        seq, _ = self.lstm2(seq)

        h = seq[:, -1, :]

        h = F.relu(
            self.fc1(h)
        )

        h = self.drop(h)

        h = F.relu(
            self.fc2(h)
        )

        h = self.drop(h)

        logits = self.fc_out(h)

        return logits


# ============================================================
# SCNN
# EXACT SAME ARCHITECTURE AS TRAINING
# ============================================================

class DepthwiseSeparableConv1d(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size
    ):
        super().__init__()

        self.kernel_size = kernel_size

        self.depthwise = nn.Conv1d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            padding=0,
            groups=in_ch,
            bias=False
        )

        self.pointwise = nn.Conv1d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            bias=True
        )

    def forward(self, x):

        total_pad = self.kernel_size - 1

        pad_left = total_pad // 2
        pad_right = total_pad - pad_left

        x = F.pad(
            x,
            (pad_left, pad_right)
        )

        x = self.depthwise(x)
        x = self.pointwise(x)

        return x


class SCNN(nn.Module):

    def __init__(
        self,
        num_classes=11,
        dropout=0.5
    ):
        super().__init__()

        self.k1 = 16

        self.conv1 = nn.Conv1d(
            2,
            128,
            kernel_size=self.k1,
            padding=0
        )

        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout)

        self.sepconv = DepthwiseSeparableConv1d(
            128,
            64,
            kernel_size=8
        )

        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(dropout)

        self.fc = nn.Linear(
            64 * 128,
            num_classes
        )

    def forward(self, x):

        total_pad = self.k1 - 1

        pad_left = total_pad // 2
        pad_right = total_pad - pad_left

        x = F.pad(
            x,
            (pad_left, pad_right)
        )

        x = F.relu(
            self.conv1(x)
        )

        x = self.bn1(x)
        x = self.drop1(x)

        x = F.relu(
            self.sepconv(x)
        )

        x = self.bn2(x)
        x = self.drop2(x)

        x = x.flatten(1)

        logits = self.fc(x)

        return logits


# ============================================================
# LOAD 2016.10b
# ============================================================

if not os.path.isfile(DATA_10B):
    raise FileNotFoundError(
        f"Missing dataset: {DATA_10B}"
    )

if not os.path.isfile(TRAIN_SPLIT):
    raise FileNotFoundError(
        f"Missing training split: {TRAIN_SPLIT}"
    )

print("=" * 72)
print("LOADING RADIO ML 2016.10b")
print("=" * 72)

with open(
    DATA_10B,
    "rb"
) as f:

    data_10b = pickle.load(
        f,
        encoding="latin1"
    )


# ============================================================
# LOAD ORIGINAL TRAINING CLASS MAPPING
# ============================================================

split = torch.load(
    TRAIN_SPLIT,
    weights_only=False
)

mods_train = split["mods"]

mod_to_idx = {
    mod: idx
    for idx, mod in enumerate(mods_train)
}

print(
    "Training classes:"
)
print(
    mods_train
)

print()


# ============================================================
# FIND COMMON CLASSES
# ============================================================

mods_10b = sorted(
    set(
        key[0]
        for key in data_10b.keys()
    )
)

dropped = [
    mod
    for mod in mods_10b
    if mod not in mod_to_idx
]

common_mods = [
    mod
    for mod in mods_10b
    if mod in mod_to_idx
]

print(
    "2016.10b classes:"
)
print(
    mods_10b
)

print()

print(
    "Common classes:"
)
print(
    common_mods
)

print()

print(
    "Dropped (not present in training set):"
)

if dropped:
    print(
        dropped
    )
else:
    print(
        "None"
    )

print()


# ============================================================
# BUILD EVALUATION TENSORS
# ============================================================

X_list = []
y_list = []
snr_list = []

for (mod, snr), signals in data_10b.items():

    # Only classes known by the training dataset
    if mod not in mod_to_idx:
        continue

    label = mod_to_idx[mod]

    for sig in signals:

        sig_arr = np.asarray(
            sig,
            dtype=np.float32
        )

        # Some versions store:
        #   (128, 2)
        #
        # Convert to:
        #   (2, 128)

        if sig_arr.shape == (128, 2):

            sig_arr = sig_arr.T

        # Safety check
        if sig_arr.shape != (2, 128):

            raise ValueError(
                f"Unexpected sample shape "
                f"{sig_arr.shape} for "
                f"{mod}, SNR={snr}"
            )

        X_list.append(sig_arr)
        y_list.append(label)
        snr_list.append(snr)


X_10b = torch.tensor(
    np.asarray(X_list),
    dtype=torch.float32
)

y_10b = torch.tensor(
    y_list,
    dtype=torch.long
)

snr_10b = np.asarray(
    snr_list
)

print(
    f"Total 2016.10b evaluation samples: "
    f"{X_10b.shape[0]:,}"
)

print(
    f"Tensor shape: {tuple(X_10b.shape)}"
)

print()


# ============================================================
# LOAD MODELS
# ============================================================

num_classes = len(mods_train)


if not os.path.isfile(MCLDNN_CHECKPOINT):
    raise FileNotFoundError(
        f"Missing checkpoint: {MCLDNN_CHECKPOINT}"
    )

if not os.path.isfile(SCNN_CHECKPOINT):
    raise FileNotFoundError(
        f"Missing checkpoint: {SCNN_CHECKPOINT}"
    )


mcldnn = MCLDNN(
    num_classes=num_classes,
    dropout=0.5
).to(DEVICE)

scnn = SCNN(
    num_classes=num_classes,
    dropout=0.5
).to(DEVICE)


mcldnn.load_state_dict(
    torch.load(
        MCLDNN_CHECKPOINT,
        weights_only=True,
        map_location=DEVICE
    )
)

scnn.load_state_dict(
    torch.load(
        SCNN_CHECKPOINT,
        weights_only=True,
        map_location=DEVICE
    )
)


mcldnn.eval()
scnn.eval()


# ============================================================
# PARAMETER COUNTS
# ============================================================

mcldnn_params = sum(
    p.numel()
    for p in mcldnn.parameters()
    if p.requires_grad
)

scnn_params = sum(
    p.numel()
    for p in scnn.parameters()
    if p.requires_grad
)


print("=" * 72)
print("MODELS")
print("=" * 72)

print(
    f"MCLDNN parameters: "
    f"{mcldnn_params:,}"
)

print(
    f"SCNN parameters:   "
    f"{scnn_params:,}"
)

print(
    f"MCLDNN checkpoint: "
    f"{MCLDNN_CHECKPOINT}"
)

print(
    f"SCNN checkpoint:   "
    f"{SCNN_CHECKPOINT}"
)

print()


# ============================================================
# DATALOADER
# ============================================================

loader = DataLoader(
    TensorDataset(
        X_10b,
        y_10b
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    use_amssb_mask=False
):

    correct = 0
    total = 0

    snr_correct = {}
    snr_total = {}

    sample_offset = 0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            current_batch_size = y_batch.size(0)

            X_batch = X_batch.to(
                DEVICE,
                non_blocking=True
            )

            y_batch = y_batch.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(X_batch)

            # ------------------------------------------------
            # Optional AM-SSB masking
            # ------------------------------------------------
            if use_amssb_mask:

                if "AM-SSB" not in mod_to_idx:
                    raise RuntimeError(
                        "AM-SSB does not exist in the "
                        "training class mapping."
                    )

                amssb_idx = mod_to_idx["AM-SSB"]

                logits = logits.clone()

                logits[:, amssb_idx] = float(
                    "-inf"
                )

            preds = logits.argmax(
                dim=1
            )

            correct += (
                preds == y_batch
            ).sum().item()

            total += current_batch_size

            # ------------------------------------------------
            # Per-SNR tracking
            # ------------------------------------------------

            batch_snrs = snr_10b[
                sample_offset:
                sample_offset + current_batch_size
            ]

            for j, snr in enumerate(batch_snrs):

                snr = int(snr)

                snr_total[snr] = (
                    snr_total.get(snr, 0) + 1
                )

                if (
                    preds[j].item()
                    ==
                    y_batch[j].item()
                ):

                    snr_correct[snr] = (
                        snr_correct.get(snr, 0)
                        + 1
                    )

            sample_offset += current_batch_size

    accuracy = (
        100.0 * correct / total
    )

    snr_accuracy = {}

    for snr in sorted(snr_total):

        snr_accuracy[snr] = (
            100.0
            * snr_correct.get(snr, 0)
            / snr_total[snr]
        )

    return accuracy, snr_accuracy


# ============================================================
# EVALUATE BOTH MODELS
# ============================================================

print("=" * 72)
print("RADIO ML 2016.10b UNSEEN-DATASET EVALUATION")
print("=" * 72)
print()
print("No retraining or fine-tuning is performed.")
print()


# ------------------------------------------------------------
# MCLDNN
# ------------------------------------------------------------

mcldnn_acc_u, mcldnn_snr_u = evaluate_model(
    mcldnn,
    use_amssb_mask=False
)

mcldnn_acc_r, mcldnn_snr_r = evaluate_model(
    mcldnn,
    use_amssb_mask=True
)


# ------------------------------------------------------------
# SCNN
# ------------------------------------------------------------

scnn_acc_u, scnn_snr_u = evaluate_model(
    scnn,
    use_amssb_mask=False
)

scnn_acc_r, scnn_snr_r = evaluate_model(
    scnn,
    use_amssb_mask=True
)


# ============================================================
# GLOBAL RESULTS
# ============================================================

print(
    "============================================================"
)

print(
    "GLOBAL 2016.10b RESULTS"
)

print(
    "============================================================"
)

print(
    f"MCLDNN unrestricted:               "
    f"{mcldnn_acc_u:.2f}%"
)

print(
    f"MCLDNN AM-SSB masked:              "
    f"{mcldnn_acc_r:.2f}%"
)

print()

print(
    f"SCNN unrestricted:                 "
    f"{scnn_acc_u:.2f}%"
)

print(
    f"SCNN AM-SSB masked:                "
    f"{scnn_acc_r:.2f}%"
)

print()

print(
    "Note: unrestricted accuracy is the "
    "primary cross-dataset result."
)

print(
    "AM-SSB-masked accuracy is included "
    "only for comparison with your existing"
)

print(
    "HybridAMCNet+ComplexBN evaluation."
)


# ============================================================
# PER-SNR RESULTS
# ============================================================

print()
print(
    "=" * 88
)

print(
    "ACCURACY PER SNR"
)

print(
    "=" * 88
)

print(
    f"{'SNR':>6s} | "
    f"{'MCLDNN':>10s} | "
    f"{'MCLDNN-M':>12s} | "
    f"{'SCNN':>10s} | "
    f"{'SCNN-M':>12s}"
)

print(
    "-" * 88
)

all_snrs = sorted(
    set(mcldnn_snr_u.keys())
    |
    set(scnn_snr_u.keys())
)

for snr in all_snrs:

    mcldnn_u = mcldnn_snr_u.get(
        snr,
        float("nan")
    )

    mcldnn_r = mcldnn_snr_r.get(
        snr,
        float("nan")
    )

    scnn_u = scnn_snr_u.get(
        snr,
        float("nan")
    )

    scnn_r = scnn_snr_r.get(
        snr,
        float("nan")
    )

    print(
        f"{snr:6d} | "
        f"{mcldnn_u:9.2f}% | "
        f"{mcldnn_r:11.2f}% | "
        f"{scnn_u:9.2f}% | "
        f"{scnn_r:11.2f}%"
    )


# ============================================================
# SAVE CSV
# ============================================================

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "SNR",
        "MCLDNN_Unrestricted",
        "MCLDNN_AMSSB_Masked",
        "SCNN_Unrestricted",
        "SCNN_AMSSB_Masked"
    ])

    for snr in all_snrs:

        writer.writerow([
            snr,
            f"{mcldnn_snr_u.get(snr, float('nan')):.2f}",
            f"{mcldnn_snr_r.get(snr, float('nan')):.2f}",
            f"{scnn_snr_u.get(snr, float('nan')):.2f}",
            f"{scnn_snr_r.get(snr, float('nan')):.2f}"
        ])


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print(
    "=" * 72
)

print(
    "FINAL SUMMARY"
)

print(
    "=" * 72
)

print(
    f"MCLDNN 2016.10b unrestricted: "
    f"{mcldnn_acc_u:.2f}%"
)

print(
    f"MCLDNN 2016.10b AM-SSB masked: "
    f"{mcldnn_acc_r:.2f}%"
)

print()

print(
    f"SCNN 2016.10b unrestricted:   "
    f"{scnn_acc_u:.2f}%"
)

print(
    f"SCNN 2016.10b AM-SSB masked:  "
    f"{scnn_acc_r:.2f}%"
)

print()

print(
    f"Results saved to: {OUTPUT_CSV}"
)