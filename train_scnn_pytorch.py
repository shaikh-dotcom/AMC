# train_scnn_pytorch.py
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split


# =========================================================
# CONFIG
# =========================================================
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
CHECKPOINT = "scnn_best.pt"

BATCH_SIZE = 256
NUM_EPOCHS = 200

# patience 20 (as requested)
LR_PATIENCE = 20
EARLY_STOP_PATIENCE = 20

LR = 1e-3
VAL_SPLIT = 0.15
RANDOM_STATE = 42

LOW_SNR_BAND = (-12, -6)


# =========================================================
# AUGMENTATION (same IQ rotation style)
# =========================================================
def rotate_augment(X, y):
    # X: (N,2,128)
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


# =========================================================
# SCNN MODEL (padding fixed to preserve exact length=128)
# =========================================================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv1d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            padding=0,           # manual SAME padding in forward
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
        # TensorFlow/Keras "same" equivalent (works for even kernels too)
        total_pad = self.kernel_size - 1
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        x = F.pad(x, (pad_left, pad_right))
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SCNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()

        self.k1 = 16
        self.conv1 = nn.Conv1d(2, 128, kernel_size=self.k1, padding=0)  # manual SAME
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout)

        self.sepconv = DepthwiseSeparableConv1d(128, 64, kernel_size=8)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(dropout)

        # length stays 128 now
        self.fc = nn.Linear(64 * 128, num_classes)

    def forward(self, x):
        # x: (B,2,128)

        # manual SAME for conv1 (k=16)
        total_pad = self.k1 - 1
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        x = F.pad(x, (pad_left, pad_right))

        x = F.relu(self.conv1(x))
        x = self.bn1(x)
        x = self.drop1(x)

        x = F.relu(self.sepconv(x))
        x = self.bn2(x)
        x = self.drop2(x)

        x = x.flatten(1)
        logits = self.fc(x)
        return logits


# =========================================================
# EVAL HELPERS
# =========================================================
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
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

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
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            pred = model(xb).argmax(dim=1)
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

    out = {}
    for snr in sorted(snr_total.keys()):
        out[snr] = 100.0 * snr_correct.get(snr, 0) / snr_total[snr]
    return out


# =========================================================
# MAIN
# =========================================================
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

model = SCNN(num_classes=len(mods), dropout=0.5).to(DEVICE)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"SCNN trainable parameters: {num_params:,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.8,
    patience=LR_PATIENCE,
    min_lr=1e-7,
)

best_band_loss = float("inf")
epochs_without_improvement = 0

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    val_loss, val_acc, band_loss, band_acc = evaluate_val(model, val_loader)
    scheduler.step(val_loss)
    lr_now = optimizer.param_groups[0]["lr"]

    if band_loss < best_band_loss:
        best_band_loss = band_loss
        torch.save(model.state_dict(), CHECKPOINT)
        epochs_without_improvement = 0
        marker = " (best-band)"
    else:
        epochs_without_improvement += 1
        marker = ""

    print(
        f"Epoch {epoch+1:3d}: "
        f"TrainLoss {train_loss:.4f} | "
        f"ValLoss {val_loss:.4f} (Acc {val_acc:.2f}%) | "
        f"Band{LOW_SNR_BAND} Loss {band_loss:.4f} (Acc {band_acc:.2f}%) | "
        f"LR {lr_now:.2e}{marker}"
    )

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:
        print(f"\nNo band improvement in {EARLY_STOP_PATIENCE} epochs. Stopping at epoch {epoch+1}.")
        break

model.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location=DEVICE))
model.eval()

test_acc = evaluate_test(model, test_loader)
print(f"\n>> Final SCNN test accuracy: {test_acc:.2f}%")
print(f">> Checkpoint: {CHECKPOINT}")
print(f">> Trainable params: {num_params:,}")

snr_acc = accuracy_per_snr(model, X_test, y_test, snr_test)

print("\nAccuracy per SNR:")
for snr in sorted(snr_acc.keys()):
    print(f"SNR {snr:4d} dB: {snr_acc[snr]:.2f}%")