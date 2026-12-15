import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from ulcnn_model import ULCNN
from CSPMNet import CSPMNet


# ============================================================
# CONFIG
# ============================================================

DATA_FILE = "amc_data_split.pt"

BATCH_SIZE = 256
TEST_SIZE = 0.15
RANDOM_STATE = 42

LR = 1e-3

SCHEDULER_FACTOR = 0.8
SCHEDULER_PATIENCE = 10
MIN_LR = 1e-7

MAX_EPOCHS = 100

# User requested:
EARLY_STOP_PATIENCE = 20

LOW_SNR_BAND = (-12, -6)

ULCNN_CKPT = "ulcnn_pat20_clean_snr.pt"
CSPMNET_CKPT = "cspmnet_pat20_clean_snr.pt"


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("CONTROLLED CLEAN-SNR EVALUATION")
print("=" * 70)
print(f"Using device: {device}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Validation split: {TEST_SIZE}")
print(f"Random state: {RANDOM_STATE}")
print(f"Early-stopping patience: {EARLY_STOP_PATIENCE}")
print(f"Checkpoint SNR band: {LOW_SNR_BAND[0]} to {LOW_SNR_BAND[1]} dB")
print()


# ============================================================
# LOAD DATA
# ============================================================

data = torch.load(
    DATA_FILE,
    weights_only=False
)

X_train_full = data["X_train"].float()
y_train_full = data["y_train"].long()

X_test = data["X_test"].float()
y_test = data["y_test"].long()

snr_train_full = np.asarray(data["snr_train"])
snr_test = np.asarray(data["snr_test"])

mods = data["mods"]

NUM_CLASSES = len(mods)

print(f"Training samples before augmentation: {len(X_train_full)}")
print(f"Clean test samples: {len(X_test)}")
print(f"Classes: {NUM_CLASSES}")
print()


# ============================================================
# SAME TRAIN/VALIDATION SPLIT
# ============================================================

(
    X_train,
    X_val,
    y_train,
    y_val,
    snr_train,
    snr_val,
) = train_test_split(
    X_train_full.numpy(),
    y_train_full.numpy(),
    snr_train_full,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train_full.numpy(),
)

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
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
# SAME I/Q ROTATION AUGMENTATION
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

    X_aug = torch.cat(
        variants,
        dim=0
    )

    y_aug = y.repeat(4)

    return X_aug, y_aug


X_train, y_train = rotate_augment(
    X_train,
    y_train
)

print(
    f"Training samples after rotation augmentation: "
    f"{len(X_train)}"
)

print(
    f"Validation samples: {len(X_val)}"
)
print()


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val, snr_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate_validation(model):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    band_loss = 0.0
    band_correct = 0
    band_n = 0

    with torch.no_grad():

        for X_batch, y_batch, snr_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            output = model(X_batch)

            if isinstance(output, tuple):
                logits = output[-1]
            else:
                logits = output

            per_sample_loss = F.cross_entropy(
                logits,
                y_batch,
                reduction="none"
            )

            pred = logits.argmax(
                dim=1
            )

            total_loss += (
                per_sample_loss.sum().item()
            )

            total_correct += (
                pred == y_batch
            ).sum().item()

            total_n += y_batch.size(0)

            band_mask = (
                (snr_batch >= LOW_SNR_BAND[0])
                &
                (snr_batch <= LOW_SNR_BAND[1])
            ).to(device)

            if band_mask.any():

                band_loss += (
                    per_sample_loss[band_mask]
                    .sum()
                    .item()
                )

                band_correct += (
                    pred[band_mask]
                    == y_batch[band_mask]
                ).sum().item()

                band_n += (
                    band_mask.sum().item()
                )

    val_loss = total_loss / total_n
    val_acc = 100.0 * total_correct / total_n

    if band_n:
        band_loss_value = band_loss / band_n
        band_acc = 100.0 * band_correct / band_n
    else:
        band_loss_value = float("nan")
        band_acc = float("nan")

    return (
        val_loss,
        val_acc,
        band_loss_value,
        band_acc,
    )


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(model, model_name, checkpoint_path):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LR,
    )

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("=" * 70)
    print(f"TRAINING: {model_name}")
    print("=" * 70)
    print(f"Trainable parameters: {params:,}")
    print()

    best_band_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):

        model.train()

        running_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            output = model(X_batch)

            if isinstance(output, tuple):
                logits = output[-1]
            else:
                logits = output

            loss = criterion(
                logits,
                y_batch
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = (
            running_loss
            / len(train_loader)
        )

        (
            val_loss,
            val_acc,
            band_loss,
            band_acc,
        ) = evaluate_validation(model)

        scheduler.step(val_loss)

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        if band_loss < best_band_loss:

            best_band_loss = band_loss

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

            epochs_without_improvement = 0

            marker = "  <-- BEST BAND"

        else:

            epochs_without_improvement += 1

            marker = ""

        print(
            f"Epoch {epoch + 1:3d}: "
            f"TrainLoss {train_loss:.4f} | "
            f"ValLoss {val_loss:.4f} | "
            f"ValAcc {val_acc:.2f}% | "
            f"BandLoss {band_loss:.4f} | "
            f"BandAcc {band_acc:.2f}% | "
            f"LR {current_lr:.2e}"
            f"{marker}"
        )

        if (
            epochs_without_improvement
            >= EARLY_STOP_PATIENCE
        ):

            print(
                f"\nStopping: no improvement in "
                f"{EARLY_STOP_PATIENCE} epochs."
            )

            break

    print()

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            weights_only=True,
            map_location=device,
        )
    )

    model.eval()

    return model


# ============================================================
# CLEAN TEST PER-SNR EVALUATION
# ============================================================

def evaluate_clean_per_snr(model, model_name):

    model.eval()

    snr_correct = {}
    snr_total = {}

    total_correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            output = model(X_batch)

            if isinstance(output, tuple):
                logits = output[-1]
            else:
                logits = output

            pred = logits.argmax(
                dim=1
            )

            total_correct += (
                pred == y_batch
            ).sum().item()

            total += y_batch.size(0)


    overall_acc = (
        100.0
        * total_correct
        / total
    )


    # Per-SNR
    with torch.no_grad():

        for i in range(len(X_test)):

            x = (
                X_test[i]
                .unsqueeze(0)
                .to(device)
            )

            y = int(
                y_test[i].item()
            )

            snr = int(
                snr_test[i]
            )

            output = model(x)

            if isinstance(output, tuple):
                logits = output[-1]
            else:
                logits = output

            pred = (
                logits.argmax(
                    dim=1
                ).item()
            )

            snr_total[snr] = (
                snr_total.get(snr, 0)
                + 1
            )

            if pred == y:

                snr_correct[snr] = (
                    snr_correct.get(snr, 0)
                    + 1
                )


    results = {}

    for snr in sorted(snr_total):

        results[snr] = (
            100.0
            * snr_correct.get(snr, 0)
            / snr_total[snr]
        )

    print("=" * 70)
    print(f"{model_name}: CLEAN TEST RESULTS")
    print("=" * 70)
    print(
        f"Overall accuracy: {overall_acc:.2f}%"
    )
    print()
    print("Accuracy per SNR:")

    for snr, acc in results.items():

        print(
            f"SNR {snr:4d} dB: "
            f"{acc:.2f}%"
        )

    print()

    return overall_acc, results


# ============================================================
# SNR RANGE AVERAGES
# ============================================================

def calculate_range_averages(results):

    low = [
        acc
        for snr, acc in results.items()
        if snr < -10
    ]

    mid = [
        acc
        for snr, acc in results.items()
        if -8 <= snr <= 0
    ]

    high = [
        acc
        for snr, acc in results.items()
        if snr > 2
    ]

    return {
        "low": np.mean(low),
        "mid": np.mean(mid),
        "high": np.mean(high),
    }


# ============================================================
# TRAIN ULCNN
# ============================================================

ulcnn = ULCNN(
    num_classes=NUM_CLASSES,
    n_neuron=16,
    n_mobileunit=6,
    kernel_size=5,
)

ulcnn = train_model(
    ulcnn,
    "ULCNN",
    ULCNN_CKPT,
)

ulcnn_overall, ulcnn_snr = (
    evaluate_clean_per_snr(
        ulcnn,
        "ULCNN",
    )
)


# ============================================================
# TRAIN CSPMNet
# ============================================================

cspmnet = CSPMNet(
    input_dim=[2, 128],
    output_dim=NUM_CLASSES,
)

cspmnet = train_model(
    cspmnet,
    "CSPMNet",
    CSPMNET_CKPT,
)

cspmnet_overall, cspmnet_snr = (
    evaluate_clean_per_snr(
        cspmnet,
        "CSPMNet",
    )
)


# ============================================================
# RANGE SUMMARY
# ============================================================

ulcnn_ranges = calculate_range_averages(
    ulcnn_snr
)

cspmnet_ranges = calculate_range_averages(
    cspmnet_snr
)


print("=" * 70)
print("SNR RANGE SUMMARY")
print("=" * 70)

print(
    f"{'Model':<15}"
    f"{'Low < -10':>15}"
    f"{'Mid -8..0':>15}"
    f"{'High > 2':>15}"
)

print("-" * 70)

print(
    f"{'ULCNN':<15}"
    f"{ulcnn_ranges['low']:>14.2f}%"
    f"{ulcnn_ranges['mid']:>14.2f}%"
    f"{ulcnn_ranges['high']:>14.2f}%"
)

print(
    f"{'CSPMNet':<15}"
    f"{cspmnet_ranges['low']:>14.2f}%"
    f"{cspmnet_ranges['mid']:>14.2f}%"
    f"{cspmnet_ranges['high']:>14.2f}%"
)

print("=" * 70)
print("DONE")
print("=" * 70)