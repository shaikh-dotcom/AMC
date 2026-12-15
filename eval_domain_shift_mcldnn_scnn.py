# eval_domain_shift_mcldnn_scnn.py
# ------------------------------------------------------------
# Domain-shift evaluation for:
#   1. MCLDNN
#   2. SCNN
#
# Both models:
#   - are loaded from their trained checkpoints
#   - are evaluated on the same shifted_test_sets.pt
#   - use exactly the same architectures as the training scripts
#
# Output:
#   - accuracy for every domain condition
#   - clean accuracy
#   - accuracy drop (percentage points) relative to clean
#   - compact comparison table
#   - CSV file with all results
# ------------------------------------------------------------

import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}\n")

SHIFTED_DATA_FILE = "shifted_test_sets.pt"

MCLDNN_CHECKPOINT = "mcldnn_best.pt"
SCNN_CHECKPOINT = "scnn_best.pt"

BATCH_SIZE = 256

OUTPUT_CSV = "domain_shift_mcldnn_scnn.csv"


# ============================================================
# MCLDNN
# EXACT SAME ARCHITECTURE AS TRAINING SCRIPT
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

        x_cat = torch.cat([x2r, x3r], dim=2)
        x_cat = F.relu(self.conv_merge(x_cat))

        t_common = min(x1.shape[-1], x_cat.shape[-1])

        x1c = x1[..., :t_common]
        xcatc = x_cat[:, :, :1, :t_common]

        x4 = torch.cat([x1c, xcatc], dim=1)

        if x4.shape[2] == 1:
            x4 = torch.cat([x4, x4], dim=2)

        x5 = F.relu(self.conv_final(x4))
        x5 = x5.squeeze(2)

        x5 = self.pre_lstm_bn(x5)

        seq = x5.transpose(1, 2).contiguous()

        seq, _ = self.lstm1(seq)
        seq, _ = self.lstm2(seq)

        h = seq[:, -1, :]

        h = F.relu(self.fc1(h))
        h = self.drop(h)

        h = F.relu(self.fc2(h))
        h = self.drop(h)

        logits = self.fc_out(h)

        return logits


# ============================================================
# SCNN
# EXACT SAME ARCHITECTURE AS TRAINING SCRIPT
# ============================================================

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()

        self.kernel_size = kernel_size

        self.depthwise = nn.Conv1d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            padding=0,
            groups=in_ch,
            bias=False,
        )

        self.pointwise = nn.Conv1d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            bias=True,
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
    def __init__(self, num_classes=11, dropout=0.5):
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
        # x = (B, 2, 128)

        total_pad = self.k1 - 1
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left

        x = F.pad(
            x,
            (pad_left, pad_right)
        )

        x = F.relu(self.conv1(x))
        x = self.bn1(x)
        x = self.drop1(x)

        x = F.relu(self.sepconv(x))
        x = self.bn2(x)
        x = self.drop2(x)

        x = x.flatten(1)

        logits = self.fc(x)

        return logits


# ============================================================
# LOAD DOMAIN-SHIFT DATA
# ============================================================

if not os.path.isfile(SHIFTED_DATA_FILE):
    raise FileNotFoundError(
        f"Missing domain-shift file: {SHIFTED_DATA_FILE}"
    )

data = torch.load(
    SHIFTED_DATA_FILE,
    weights_only=False
)

conditions = data["conditions"]
y_test = data["y_test"]
mods = data["mods"]

print("Available test conditions:")
for name, X in conditions.items():
    print(f"  {name:12s}: {tuple(X.shape)}")

print()


# ============================================================
# CHECK CHECKPOINTS
# ============================================================

if not os.path.isfile(MCLDNN_CHECKPOINT):
    raise FileNotFoundError(
        f"Missing MCLDNN checkpoint: {MCLDNN_CHECKPOINT}"
    )

if not os.path.isfile(SCNN_CHECKPOINT):
    raise FileNotFoundError(
        f"Missing SCNN checkpoint: {SCNN_CHECKPOINT}"
    )


# ============================================================
# BUILD MODELS
# ============================================================

num_classes = len(mods)

mcldnn = MCLDNN(
    num_classes=num_classes,
    dropout=0.5
).to(DEVICE)

scnn = SCNN(
    num_classes=num_classes,
    dropout=0.5
).to(DEVICE)


# ============================================================
# LOAD CHECKPOINTS
# ============================================================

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
print("MODELS LOADED")
print("=" * 72)

print(
    f"MCLDNN parameters : {mcldnn_params:,}"
)
print(
    f"SCNN parameters   : {scnn_params:,}"
)

print(
    f"MCLDNN checkpoint : {MCLDNN_CHECKPOINT}"
)
print(
    f"SCNN checkpoint   : {SCNN_CHECKPOINT}"
)

print()


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X, y):
    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:

            xb = xb.to(
                DEVICE,
                non_blocking=True
            )

            yb = yb.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(xb)
            pred = logits.argmax(dim=1)

            correct += (
                pred == yb
            ).sum().item()

            total += yb.size(0)

    return 100.0 * correct / total


# ============================================================
# RUN DOMAIN-SHIFT EVALUATION
# ============================================================

print("=" * 72)
print("DOMAIN-SHIFT EVALUATION")
print("=" * 72)

results = {}

for condition_name, X in conditions.items():

    mcldnn_acc = evaluate_model(
        mcldnn,
        X,
        y_test
    )

    scnn_acc = evaluate_model(
        scnn,
        X,
        y_test
    )

    results[condition_name] = {
        "MCLDNN": mcldnn_acc,
        "SCNN": scnn_acc,
    }

    print(
        f"{condition_name:15s} | "
        f"MCLDNN: {mcldnn_acc:6.2f}% | "
        f"SCNN: {scnn_acc:6.2f}%"
    )


# ============================================================
# CALCULATE DROPS RELATIVE TO CLEAN
# ============================================================

if "clean" not in results:
    raise RuntimeError(
        "'clean' condition was not found in shifted_test_sets.pt"
    )

mcldnn_clean = results["clean"]["MCLDNN"]
scnn_clean = results["clean"]["SCNN"]


# ============================================================
# SUMMARY TABLE
# ============================================================

print()
print("=" * 90)
print("DOMAIN-SHIFT SUMMARY")
print("=" * 90)

print(
    f"{'Condition':15s} "
    f"{'MCLDNN Acc':>12s} "
    f"{'MCLDNN Drop':>13s} "
    f"{'SCNN Acc':>12s} "
    f"{'SCNN Drop':>13s}"
)

print("-" * 90)

for condition_name, r in results.items():

    mcldnn_acc = r["MCLDNN"]
    scnn_acc = r["SCNN"]

    mcldnn_drop = mcldnn_clean - mcldnn_acc
    scnn_drop = scnn_clean - scnn_acc

    if condition_name == "clean":

        print(
            f"{condition_name:15s} "
            f"{mcldnn_acc:11.2f}% "
            f"{'-':>13s} "
            f"{scnn_acc:11.2f}% "
            f"{'-':>13s}"
        )

    else:

        print(
            f"{condition_name:15s} "
            f"{mcldnn_acc:11.2f}% "
            f"{mcldnn_drop:11.2f} pp "
            f"{scnn_acc:11.2f}% "
            f"{scnn_drop:11.2f} pp"
        )


# ============================================================
# CSV OUTPUT
# ============================================================

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Condition",
        "MCLDNN Accuracy (%)",
        "MCLDNN Drop (pp)",
        "SCNN Accuracy (%)",
        "SCNN Drop (pp)",
    ])

    for condition_name, r in results.items():

        mcldnn_acc = r["MCLDNN"]
        scnn_acc = r["SCNN"]

        if condition_name == "clean":
            mcldnn_drop = 0.0
            scnn_drop = 0.0
        else:
            mcldnn_drop = mcldnn_clean - mcldnn_acc
            scnn_drop = scnn_clean - scnn_acc

        writer.writerow([
            condition_name,
            f"{mcldnn_acc:.2f}",
            f"{mcldnn_drop:.2f}",
            f"{scnn_acc:.2f}",
            f"{scnn_drop:.2f}",
        ])


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print()
print("=" * 72)
print("CLEAN BASELINE")
print("=" * 72)

print(
    f"MCLDNN clean accuracy: {mcldnn_clean:.2f}%"
)

print(
    f"SCNN clean accuracy  : {scnn_clean:.2f}%"
)

print()
print(
    f"Results saved to: {OUTPUT_CSV}"
)