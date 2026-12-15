import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from lwamcnet_model import LWAMCNet


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print()


# ============================================================
# LOAD DATASET
# ============================================================

data = torch.load(
    "amc_data_split.pt",
    weights_only=False
)

X_train_full = data["X_train"]
y_train_full = data["y_train"]

X_test = data["X_test"]
y_test = data["y_test"]

mods = data["mods"]

snr_test = data["snr_test"]

snr_train_full = np.asarray(
    data["snr_train"]
)


print("Dataset:")
print(f"  X_train: {tuple(X_train_full.shape)}")
print(f"  y_train: {tuple(y_train_full.shape)}")
print(f"  X_test : {tuple(X_test.shape)}")
print(f"  Classes: {len(mods)}")
print(f"  Mods   : {mods}")
print()


# ============================================================
# EXACT SAME TRAIN/VALIDATION SPLIT
# ============================================================

X_train_base, X_val, y_train_base, y_val, snr_train, snr_val = train_test_split(
    X_train_full.numpy(),
    y_train_full.numpy(),
    snr_train_full,
    test_size=0.15,
    random_state=42,
    stratify=y_train_full.numpy()
)


X_train_base = torch.tensor(
    X_train_base,
    dtype=torch.float32
)

y_train_base = torch.tensor(
    y_train_base,
    dtype=torch.long
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val = torch.tensor(
    y_val,
    dtype=torch.long
)

snr_val = torch.tensor(
    snr_val,
    dtype=torch.long
)


# ============================================================
# EXACT SAME ROTATION AUGMENTATION
# ============================================================

def rotate_augment(X, y):

    I = X[:, 0, :]
    Q = X[:, 1, :]

    variants = [
        torch.stack([I, Q], dim=1),
        torch.stack([Q, -I], dim=1),
        torch.stack([-I, -Q], dim=1),
        torch.stack([-Q, I], dim=1)
    ]

    X_aug = torch.cat(
        variants,
        dim=0
    )

    y_aug = y.repeat(4)

    return X_aug, y_aug


X_train, y_train = rotate_augment(
    X_train_base,
    y_train_base
)

print(
    f"Train samples after augmentation: "
    f"{X_train.shape[0]}"
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=256,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val, snr_val),
    batch_size=256,
    shuffle=False
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=256,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

model = LWAMCNet(
    num_classes=len(mods),
    input_length=X_train.shape[-1],
    first_channels=64,
    channels=32,
    kernel_size=5
).to(device)


params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print("\n" + "=" * 70)
print("LWAMCNet")
print("=" * 70)

print(
    f"Trainable parameters: {params:,}"
)

print()


# ============================================================
# OPTIMIZER / SCHEDULER
# ============================================================

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.8,
    patience=10,
    min_lr=1e-7
)

criterion = nn.CrossEntropyLoss()


# ============================================================
# LOW-SNR CHECKPOINT SELECTION
# EXACT SAME PROTOCOL
# ============================================================

LOW_SNR_BAND = (-12, -6)


def evaluate_val():

    model.eval()

    total_loss = 0.0

    band_loss = 0.0
    band_correct = 0
    band_n = 0

    n = 0

    with torch.no_grad():

        for X_batch, y_batch, snr_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            out = model(X_batch)

            per_loss = F.cross_entropy(
                out,
                y_batch,
                reduction="none"
            )

            preds = out.argmax(dim=1)

            total_loss += per_loss.sum().item()
            n += y_batch.size(0)

            mask = (
                (snr_batch >= LOW_SNR_BAND[0])
                &
                (snr_batch <= LOW_SNR_BAND[1])
            ).to(device)

            if mask.any():

                band_loss += (
                    per_loss[mask]
                    .sum()
                    .item()
                )

                band_correct += (
                    preds[mask] == y_batch[mask]
                ).sum().item()

                band_n += mask.sum().item()

    return (
        total_loss / n,
        band_loss / band_n,
        100.0 * band_correct / band_n
    )


# ============================================================
# TRAINING
# ============================================================

best_band_loss = float("inf")

no_improve = 0

PATIENCE = 20
MAX_EPOCHS = 150


for epoch in range(MAX_EPOCHS):

    model.train()

    train_loss = 0.0
    train_n = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        out = model(X_batch)

        loss = criterion(
            out,
            y_batch
        )

        loss.backward()

        optimizer.step()

        train_loss += (
            loss.item()
            * y_batch.size(0)
        )

        train_n += y_batch.size(0)


    train_loss /= train_n

    agg_loss, band_loss, band_acc = evaluate_val()

    scheduler.step(agg_loss)

    current_lr = optimizer.param_groups[0]["lr"]


    if band_loss < best_band_loss:

        best_band_loss = band_loss

        torch.save(
            model.state_dict(),
            "lwamcnet_final.pt"
        )

        no_improve = 0

        marker = " (best)"

    else:

        no_improve += 1

        marker = ""


    print(
        f"Epoch {epoch + 1:3d}: "
        f"TrainLoss {train_loss:.4f} | "
        f"ValLoss {agg_loss:.4f} | "
        f"Band({LOW_SNR_BAND[0]}.."
        f"{LOW_SNR_BAND[1]}dB) "
        f"Loss {band_loss:.4f} "
        f"(Acc {band_acc:.2f}%) "
        f"LR {current_lr:.2e}"
        f"{marker}"
    )


    if no_improve >= PATIENCE:

        print(
            f"\nStopped: no improvement in "
            f"{PATIENCE} epochs."
        )

        break


# ============================================================
# LOAD BEST CHECKPOINT
# ============================================================

model.load_state_dict(
    torch.load(
        "lwamcnet_final.pt",
        weights_only=True
    )
)

model.eval()


# ============================================================
# OVERALL TEST ACCURACY
# ============================================================

correct = 0
total = 0


with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        preds = model(
            X_batch
        ).argmax(dim=1)

        correct += (
            preds == y_batch
        ).sum().item()

        total += y_batch.size(0)


final_accuracy = (
    100.0 * correct / total
)


print(
    f"\n>> Final test accuracy: "
    f"{final_accuracy:.2f}% "
    f"({params:,} params)"
)


# ============================================================
# ACCURACY PER SNR
# ============================================================

snr_correct = {}
snr_total = {}


with torch.no_grad():

    for i in range(len(X_test)):

        x = X_test[i].unsqueeze(0).to(device)

        y = y_test[i].item()

        snr = int(snr_test[i])

        pred = model(
            x
        ).argmax(dim=1).item()


        snr_total[snr] = (
            snr_total.get(snr, 0) + 1
        )


        if pred == y:

            snr_correct[snr] = (
                snr_correct.get(snr, 0) + 1
            )


# ============================================================
# PRINT SNR RESULTS
# ============================================================

print("\nAccuracy per SNR:")

snr_results = []

for snr in sorted(snr_total.keys()):

    acc = (
        100.0
        * snr_correct.get(snr, 0)
        / snr_total[snr]
    )

    snr_results.append(
        (snr, acc)
    )

    print(
        f"SNR {snr:4d} dB: "
        f"{acc:.2f}%"
    )


# ============================================================
# SAVE CSV
# ============================================================

import csv

with open(
    "lwamcnet_snr_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["SNR_dB", "Accuracy_percent"]
    )

    writer.writerows(
        snr_results
    )


print(
    "\nSaved:"
)

print(
    "  lwamcnet_final.pt"
)

print(
    "  lwamcnet_snr_results.csv"
)