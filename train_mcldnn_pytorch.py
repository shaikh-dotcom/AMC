# train_mcldnn_pytorch.py
# ------------------------------------------------------------
# Modern PyTorch port of the old MCLDNN-style training script
# using your current dataset pipeline: amc_data_split.pt
#
# FIX vs the previous version: added BatchNorm1d right before the LSTM
# stack (self.pre_lstm_bn). Diagnosis: with no normalization anywhere in
# the network, the two stacked unidirectional LSTMs over a 125-step
# sequence were collapsing the representation so that different INPUT
# SAMPLES produced nearly identical final hidden states (measured
# batch-to-batch variance dropped ~75x between the conv output and the
# last LSTM hidden state). With nothing left for the classifier to
# distinguish, the network could only learn the class prior -- exactly
# ln(11)=2.398, matching the frozen loss seen before. Also added a fixed
# random seed so a run is reproducible if you need to debug further.
#
# Outputs:
# - best checkpoint: mcldnn_best.pt
# - final test accuracy
# - accuracy per SNR
# ------------------------------------------------------------

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIG
# ============================================================

# Reproducibility block (added)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

DATA_FILE = "amc_data_split.pt"
CHECKPOINT = "mcldnn_best.pt"

BATCH_SIZE = 256
NUM_EPOCHS = 200
EARLY_STOP_PATIENCE = 20  # changed from 35 -> 20

LR = 1e-3
WEIGHT_DECAY = 0.0

VAL_SPLIT = 0.15
RANDOM_STATE = 42

USE_BAND_SELECTION = True
LOW_SNR_BAND = (-12, -6)


# ============================================================
# DATA AUGMENT (same IQ rotation style)
# ============================================================

def rotate_augment(X, y):
    I = X[:, 0, :]
    Q = X[:, 1, :]
    variants = [
        torch.stack([I, Q], dim=1),
        torch.stack([Q, -I], dim=1),
        torch.stack([-I, -Q], dim=1),
        torch.stack([-Q, I], dim=1),
    ]
    X_aug = torch.cat(variants, dim=0)
    y_aug = y.repeat(4)
    return X_aug, y_aug


# ============================================================
# MODEL (PyTorch MCLDNN-style, with pre-LSTM BatchNorm fix)
# ============================================================

class MCLDNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()
        self.dropout_p = dropout

        self.conv_iq = nn.Conv2d(1, 50, kernel_size=(2, 8), padding=(0, 4))
        self.conv_i = nn.Conv1d(1, 50, kernel_size=8, padding=7)
        self.conv_q = nn.Conv1d(1, 50, kernel_size=8, padding=7)

        self.conv_merge = nn.Conv2d(50, 50, kernel_size=(1, 8), padding=(0, 4))
        self.conv_final = nn.Conv2d(100, 100, kernel_size=(2, 5), padding=(0, 0))

        self.pre_lstm_bn = nn.BatchNorm1d(100)

        self.lstm1 = nn.LSTM(input_size=100, hidden_size=128, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=128, batch_first=True)

        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc_out = nn.Linear(128, num_classes)
        self.drop = nn.Dropout(self.dropout_p)

    def forward(self, x):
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
# EVAL HELPERS
# ============================================================

def evaluate_val(model, loader):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    band_loss = 0.0
    band_correct = 0
    band_n = 0

    with torch.no_grad():
        for xb, yb, snrb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            logits = model(xb)
            per_loss = F.cross_entropy(logits, yb, reduction="none")
            pred = logits.argmax(dim=1)

            total_loss += per_loss.sum().item()
            total_correct += (pred == yb).sum().item()
            total_n += yb.size(0)

            mask = ((snrb >= LOW_SNR_BAND[0]) & (snrb <= LOW_SNR_BAND[1])).to(DEVICE)
            if mask.any():
                band_loss += per_loss[mask].sum().item()
                band_correct += (pred[mask] == yb[mask]).sum().item()
                band_n += mask.sum().item()

    agg_loss = total_loss / total_n
    agg_acc = 100.0 * total_correct / total_n

    b_loss = band_loss / band_n if band_n else float("nan")
    b_acc = 100.0 * band_correct / band_n if band_n else float("nan")

    return agg_loss, agg_acc, b_loss, b_acc


def evaluate_test(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return 100.0 * correct / total


def accuracy_per_snr(model, X_test, y_test, snr_test):
    model.eval()
    snr_correct = {}
    snr_total = {}

    with torch.no_grad():
        for i in range(len(X_test)):
            x = X_test[i].unsqueeze(0).to(DEVICE)
            y = int(y_test[i].item())
            snr = int(snr_test[i])

            pred = model(x).argmax(dim=1).item()

            snr_total[snr] = snr_total.get(snr, 0) + 1
            if pred == y:
                snr_correct[snr] = snr_correct.get(snr, 0) + 1

    result = {}
    for snr in sorted(snr_total.keys()):
        result[snr] = 100.0 * snr_correct.get(snr, 0) / snr_total[snr]
    return result


# ============================================================
# MAIN
# ============================================================

if not os.path.isfile(DATA_FILE):
    raise FileNotFoundError(f"Missing data file: {DATA_FILE}")

data = torch.load(DATA_FILE, weights_only=False)

X_train_full = data["X_train"].float()
y_train_full = data["y_train"].long()

X_test = data["X_test"].float()
y_test = data["y_test"].long()

mods = data["mods"]
snr_train_full = np.asarray(data["snr_train"])
snr_test = np.asarray(data["snr_test"])

X_train_np, X_val_np, y_train_np, y_val_np, snr_train_np, snr_val_np = train_test_split(
    X_train_full.numpy(),
    y_train_full.numpy(),
    snr_train_full,
    test_size=VAL_SPLIT,
    random_state=RANDOM_STATE,
    stratify=y_train_full.numpy(),
)

X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)

X_val = torch.tensor(X_val_np, dtype=torch.float32)
y_val = torch.tensor(y_val_np, dtype=torch.long)
snr_val = torch.tensor(snr_val_np, dtype=torch.long)

X_train, y_train = rotate_augment(X_train, y_train)

print(f"Train samples after rotation augmentation: {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val, snr_val), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

model = MCLDNN(num_classes=len(mods)).to(DEVICE)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"MCLDNN trainable parameters: {num_params:,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.8, patience=20, min_lr=1e-7  # changed 10 -> 20
)

best_score = float("inf")
epochs_without_improvement = 0

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    val_loss, val_acc, band_loss, band_acc = evaluate_val(model, val_loader)
    scheduler.step(val_loss)

    score = band_loss if USE_BAND_SELECTION else val_loss

    if score < best_score:
        best_score = score
        torch.save(model.state_dict(), CHECKPOINT)
        epochs_without_improvement = 0
        marker = " (best)"
    else:
        epochs_without_improvement += 1
        marker = ""

    current_lr = optimizer.param_groups[0]["lr"]
    print(
        f"Epoch {epoch+1:3d}: "
        f"TrainLoss {train_loss:.4f} | "
        f"ValLoss {val_loss:.4f} (Acc {val_acc:.2f}%) | "
        f"Band{LOW_SNR_BAND} Loss {band_loss:.4f} (Acc {band_acc:.2f}%) | "
        f"LR {current_lr:.2e}{marker}"
    )

    if epoch < 3 and val_acc < 12.0:
        print(
            f"  [WARNING] Val acc still near the 9.09% random-guess floor "
            f"after epoch {epoch+1} -- if this persists past epoch 5-10, "
            f"stop and re-check rather than waiting out the full run."
        )

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:
        print(f"\nNo improvement in {EARLY_STOP_PATIENCE} epochs. Stopping at epoch {epoch+1}.")
        break

model.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location=DEVICE))
model.eval()

test_acc = evaluate_test(model, test_loader)
print(f"\n>> Final MCLDNN test accuracy: {test_acc:.2f}%")
print(f">> Checkpoint: {CHECKPOINT}")
print(f">> Params: {num_params:,}")

snr_acc = accuracy_per_snr(model, X_test, y_test, snr_test)

print("\nAccuracy per SNR:")
for snr in sorted(snr_acc.keys()):
    print(f"SNR {snr:4d} dB: {snr_acc[snr]:.2f}%")