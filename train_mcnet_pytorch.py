# ============================================================
# MCNet - faithful PyTorch port with the same evaluation
# protocol used for RoLA-Net / ULCNN / CSPMNet
#
# Input:
#   amc_data_split.pt
#
# Output:
#   mcnet_best.pt
#   Overall clean-test accuracy
#   Accuracy at all 20 SNR points
#   SNR-range averages
#
# Protocol:
#   Train/Val split = 85/15
#   random_state = 42
#   I/Q rotation augmentation x4
#   Batch size = 256
#   Adam, lr = 1e-3
#   ReduceLROnPlateau factor = 0.8, patience = 10
#   Early stopping patience = 20
#   Checkpoint selection band = -12 to -6 dB
# ============================================================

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
# CONFIGURATION
# ============================================================

SEED = 42

DATA_FILE = "amc_data_split.pt"
CHECKPOINT = "mcnet_best.pt"

BATCH_SIZE = 256
MAX_EPOCHS = 200

LR = 1e-3

LR_PATIENCE = 10
LR_FACTOR = 0.8
MIN_LR = 1e-7

EARLY_STOP_PATIENCE = 20

VAL_SPLIT = 0.15
RANDOM_STATE = 42

LOW_SNR_BAND = (-12, -6)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("=" * 70)
print("MCNet - CONTROLLED PYTORCH EXPERIMENT")
print("=" * 70)
print(f"Using device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Validation split: {VAL_SPLIT}")
print(f"Random state: {RANDOM_STATE}")
print(f"Learning rate: {LR}")
print(f"Early stopping patience: {EARLY_STOP_PATIENCE}")
print(
    f"Checkpoint SNR band: "
    f"{LOW_SNR_BAND[0]} to {LOW_SNR_BAND[1]} dB"
)
print()


# ============================================================
# I/Q ROTATION AUGMENTATION
# ============================================================

def rotate_augment(X, y):

    # X = (N, 2, 128)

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


# ============================================================
# KERAS-SAME CONV2D
# ============================================================

class Conv2DSame(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        bias=True,
    ):
        super().__init__()

        if isinstance(kernel_size, int):
            kh = kw = kernel_size
        else:
            kh, kw = kernel_size

        self.kh = kh
        self.kw = kw

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kh, kw),
            padding=(
                kh // 2,
                kw // 2
            ),
            bias=bias,
        )

    def forward(self, x):

        return self.conv(x)


# ============================================================
# ORIGINAL MCNET BLOCKS
#
# Original Keras implementation uses NHWC.
# PyTorch uses NCHW.
# All feature-map operations below preserve the
# same semantic dimensions.
# ============================================================


class PreBlock(nn.Module):

    def __init__(
        self,
        in_channels,
    ):
        super().__init__()

        # Conv2D(32, (1,3), same)
        self.conv1 = Conv2DSame(
            in_channels,
            32,
            (1, 3)
        )

        # Conv2D(32, (3,1), same)
        self.conv2 = Conv2DSame(
            in_channels,
            32,
            (3, 1)
        )

    def forward(self, x):

        x1 = F.relu(
            self.conv1(x)
        )

        x1 = F.avg_pool2d(
            x1,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        x2 = F.relu(
            self.conv2(x)
        )

        x2 = F.max_pool2d(
            x2,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        # Concatenate along channels
        return torch.cat(
            [x1, x2],
            dim=1
        )


class MBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        filters01=32,
        filters02=48,
        filters03=32,
        conv0=(1, 1),
        conv1=(1, 3),
        conv2=(3, 1),
        conv3=(1, 1),
    ):
        super().__init__()

        self.base = Conv2DSame(
            in_channels,
            filters01,
            conv0
        )

        self.branch1 = Conv2DSame(
            filters01,
            filters02,
            conv1
        )

        self.branch2 = Conv2DSame(
            filters01,
            filters02,
            conv2
        )

        self.branch3 = Conv2DSame(
            filters01,
            filters03,
            conv3
        )

    def forward(self, x):

        base = F.relu(
            self.base(x)
        )

        x0 = F.relu(
            self.branch1(base)
        )

        x1 = F.relu(
            self.branch2(base)
        )

        x2 = F.relu(
            self.branch3(base)
        )

        return torch.cat(
            [x0, x1, x2],
            dim=1
        )


class MBlockP(nn.Module):

    def __init__(
        self,
        in_channels,
        conv0=(1, 1),
        conv1=(1, 3),
        conv2=(3, 1),
        conv3=(1, 1),
    ):
        super().__init__()

        self.base = Conv2DSame(
            in_channels,
            32,
            conv0
        )

        self.branch1 = Conv2DSame(
            32,
            48,
            conv1
        )

        self.branch2 = Conv2DSame(
            32,
            48,
            conv2
        )

        self.branch3 = Conv2DSame(
            32,
            32,
            conv3
        )

    def forward(self, x):

        base = F.relu(
            self.base(x)
        )

        x0 = F.relu(
            self.branch1(base)
        )

        x0 = F.max_pool2d(
            x0,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        x1 = F.relu(
            self.branch2(base)
        )

        x1 = F.max_pool2d(
            x1,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        x2 = F.relu(
            self.branch3(base)
        )

        x2 = F.max_pool2d(
            x2,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        return torch.cat(
            [x0, x1, x2],
            dim=1
        )


# ============================================================
# MCNET MODEL
# ============================================================

class MCNet(nn.Module):

    def __init__(
        self,
        num_classes=11
    ):
        super().__init__()

        # ----------------------------------------------------
        # Original:
        # Reshape([2,128,1])
        # Conv2D(64,(3,7),same)
        # ----------------------------------------------------

        self.conv0 = Conv2DSame(
            1,
            64,
            (3, 7)
        )

        # ----------------------------------------------------
        # Pre-block
        # Input channels = 64
        # Output channels = 64
        # ----------------------------------------------------

        self.pre_block = PreBlock(
            64
        )

        # 1x1 Conv2D 64
        self.pre_fuse = Conv2DSame(
            64,
            64,
            (1, 1)
        )

        # ----------------------------------------------------
        # M-block P1
        # ----------------------------------------------------

        self.mblock_p1 = MBlockP(
            64,
            conv0=(1, 1),
            conv1=(3, 1),
            conv2=(1, 3),
            conv3=(1, 1)
        )

        # ----------------------------------------------------
        # M-block 1
        # ----------------------------------------------------

        self.mblock1 = MBlock(
            128,
            filters01=32,
            filters02=48,
            filters03=32,
            conv0=(1, 1),
            conv1=(1, 3),
            conv2=(3, 1),
            conv3=(1, 1)
        )

        # ----------------------------------------------------
        # M-block P2
        # ----------------------------------------------------

        self.mblock_p2 = MBlockP(
            128,
            conv0=(1, 1),
            conv1=(1, 3),
            conv2=(3, 1),
            conv3=(1, 1)
        )

        # ----------------------------------------------------
        # M-block 2
        # ----------------------------------------------------

        self.mblock2 = MBlock(
            128,
            filters01=32,
            filters02=48,
            filters03=32,
            conv0=(1, 1),
            conv1=(1, 3),
            conv2=(3, 1),
            conv3=(1, 3)
        )

        # Final BatchNorm from original MCNet
        self.bn = nn.BatchNorm2d(256)

        # Final classifier input:
        # H = 1, W = 2, C = 256
        self.fc = nn.Linear(
            256 * 1 * 2,
            num_classes
        )

    # --------------------------------------------------------
    # Keras NHWC reshape helper
    # --------------------------------------------------------

    @staticmethod
    def nhwc_reshape(
        x,
        new_h,
        new_w,
        new_c
    ):

        # NCHW -> NHWC
        x = x.permute(
            0, 2, 3, 1
        ).contiguous()

        x = x.reshape(
            x.shape[0],
            new_h,
            new_w,
            new_c
        )

        # NHWC -> NCHW
        x = x.permute(
            0, 3, 1, 2
        ).contiguous()

        return x

    def forward(self, x):

        # ----------------------------------------------------
        # Input
        # B,2,128
        # -> B,1,2,128
        # ----------------------------------------------------

        x = x.unsqueeze(1)

        # ----------------------------------------------------
        # Initial Conv
        # ----------------------------------------------------

        x = F.relu(
            self.conv0(x)
        )

        # x: B,64,2,128

        x = F.max_pool2d(
            x,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        # x: B,64,2,64

        # ----------------------------------------------------
        # Pre-block
        # ----------------------------------------------------

        x = self.pre_block(x)

        # B,64,2,32

        # ----------------------------------------------------
        # 1x1 Conv
        # ----------------------------------------------------

        x = F.relu(
            self.pre_fuse(x)
        )

        # ----------------------------------------------------
        # Jump branch 1
        #
        # Original:
        # maxpool -> reshape [2,8,128]
        # ----------------------------------------------------

        tmp1 = F.max_pool2d(
            x,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        # B,64,2,16
        # -> NHWC shape B,2,16,64
        # -> B,2,8,128
        # -> NCHW B,128,2,8

        tmp1 = self.nhwc_reshape(
            tmp1,
            2,
            8,
            128
        )

        # ----------------------------------------------------
        # Main branch pool
        # ----------------------------------------------------

        x = F.max_pool2d(
            x,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        # B,64,2,16

        # ----------------------------------------------------
        # M-block P1
        # ----------------------------------------------------

        x = self.mblock_p1(x)

        # B,128,2,8

        # Residual Add
        x = x + tmp1

        # ----------------------------------------------------
        # M-block 1
        # ----------------------------------------------------

        tmp2 = x

        x = self.mblock1(x)

        # B,128,2,8

        x = x + tmp2

        # ----------------------------------------------------
        # Jump Pool 2
        # ----------------------------------------------------

        tmp3 = F.max_pool2d(
            x,
            kernel_size=(1, 2),
            stride=(1, 2)
        )

        # B,128,2,4

        # ----------------------------------------------------
        # M-block P2
        # ----------------------------------------------------

        x = self.mblock_p2(x)

        # B,128,2,4

        x = x + tmp3

        # ----------------------------------------------------
        # M-block 2
        # ----------------------------------------------------

        tmp4 = x

        x = self.mblock2(x)

        # B,128,2,4

        x = x + tmp4

        # ----------------------------------------------------
        # Original:
        # concatenate([xm, xm_tmp4], axis=3)
        #
        # ----------------------------------------------------

        x = torch.cat(
            [x, tmp4],
            dim=1
        )

        # B,256,2,4

        # ----------------------------------------------------
        # AveragePooling2D
        #
        # pool=(2,1)
        # stride=(1,2)
        # ----------------------------------------------------

        x = F.avg_pool2d(
            x,
            kernel_size=(2, 1),
            stride=(1, 2)
        )

        # B,256,1,2

        x = self.bn(x)

        # ----------------------------------------------------
        # Flatten
        # ----------------------------------------------------

        x = x.flatten(1)

        # B,512

        # ----------------------------------------------------
        # Dense 11
        # ----------------------------------------------------

        logits = self.fc(x)

        return logits


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# VALIDATION
# ============================================================

def evaluate_val(
    model,
    loader
):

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

            per_loss = F.cross_entropy(
                logits,
                yb,
                reduction="none"
            )

            pred = logits.argmax(
                dim=1
            )

            total_loss += (
                per_loss.sum().item()
            )

            total_correct += (
                pred == yb
            ).sum().item()

            total_n += yb.size(0)

            mask = (
                (snrb >= LOW_SNR_BAND[0])
                &
                (snrb <= LOW_SNR_BAND[1])
            ).to(DEVICE)

            if mask.any():

                band_loss += (
                    per_loss[mask]
                    .sum()
                    .item()
                )

                band_correct += (
                    pred[mask]
                    == yb[mask]
                ).sum().item()

                band_n += (
                    mask.sum().item()
                )

    return (
        total_loss / total_n,
        100.0 * total_correct / total_n,
        band_loss / band_n if band_n else float("nan"),
        100.0 * band_correct / band_n
        if band_n else float("nan"),
    )


# ============================================================
# TEST ACCURACY
# ============================================================

def evaluate_test(
    model,
    loader
):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            pred = model(
                xb
            ).argmax(
                dim=1
            )

            correct += (
                pred == yb
            ).sum().item()

            total += yb.size(0)

    return 100.0 * correct / total


# ============================================================
# PER-SNR ACCURACY
# ============================================================

def accuracy_per_snr(
    model,
    X_test,
    y_test,
    snr_test
):

    model.eval()

    snr_correct = {}
    snr_total = {}

    with torch.no_grad():

        # Use batches instead of 44k individual forward passes
        loader = DataLoader(
            TensorDataset(
                X_test,
                y_test
            ),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        start = 0

        for xb, yb in loader:

            xb = xb.to(DEVICE)

            pred = model(
                xb
            ).argmax(
                dim=1
            ).cpu()

            n = len(yb)

            batch_snrs = snr_test[
                start:start + n
            ]

            for j in range(n):

                snr = int(
                    batch_snrs[j]
                )

                snr_total[snr] = (
                    snr_total.get(snr, 0)
                    + 1
                )

                if pred[j].item() == int(
                    yb[j].item()
                ):
                    snr_correct[snr] = (
                        snr_correct.get(snr, 0)
                        + 1
                    )

            start += n

    results = {}

    for snr in sorted(
        snr_total.keys()
    ):

        results[snr] = (
            100.0
            * snr_correct.get(snr, 0)
            / snr_total[snr]
        )

    return results


# ============================================================
# SNR RANGE AVERAGES
# ============================================================

def snr_range_summary(
    snr_results
):

    low = [
        v
        for s, v in snr_results.items()
        if s < -10
    ]

    mid = [
        v
        for s, v in snr_results.items()
        if -8 <= s <= 0
    ]

    high = [
        v
        for s, v in snr_results.items()
        if s > 2
    ]

    return {
        "low": np.mean(low),
        "mid": np.mean(mid),
        "high": np.mean(high),
        "max": max(
            snr_results.values()
        )
    }


# ============================================================
# LOAD DATA
# ============================================================

if not os.path.isfile(
    DATA_FILE
):
    raise FileNotFoundError(
        f"Missing data file: {DATA_FILE}"
    )

data = torch.load(
    DATA_FILE,
    weights_only=False
)

X_train_full = data[
    "X_train"
].float()

y_train_full = data[
    "y_train"
].long()

X_test = data[
    "X_test"
].float()

y_test = data[
    "y_test"
].long()

mods = data[
    "mods"
]

snr_train_full = np.asarray(
    data["snr_train"]
)

snr_test = np.asarray(
    data["snr_test"]
)

NUM_CLASSES = len(mods)


# ============================================================
# TRAIN/VALIDATION SPLIT
# ============================================================

(
    X_train_np,
    X_val_np,
    y_train_np,
    y_val_np,
    snr_train_np,
    snr_val_np
) = train_test_split(
    X_train_full.numpy(),
    y_train_full.numpy(),
    snr_train_full,
    test_size=VAL_SPLIT,
    random_state=RANDOM_STATE,
    stratify=y_train_full.numpy()
)

X_train = torch.tensor(
    X_train_np,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train_np,
    dtype=torch.long
)

X_val = torch.tensor(
    X_val_np,
    dtype=torch.float32
)

y_val = torch.tensor(
    y_val_np,
    dtype=torch.long
)

snr_val = torch.tensor(
    snr_val_np,
    dtype=torch.long
)


# ============================================================
# AUGMENTATION
# ============================================================

X_train, y_train = rotate_augment(
    X_train,
    y_train
)

print(
    f"Train samples after rotation augmentation: "
    f"{len(X_train)}"
)

print(
    f"Validation samples: {len(X_val)}"
)

print(
    f"Test samples: {len(X_test)}"
)


# ============================================================
# LOADERS
# ============================================================

train_loader = DataLoader(
    TensorDataset(
        X_train,
        y_train
    ),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(
        X_val,
        y_val,
        snr_val
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    TensorDataset(
        X_test,
        y_test
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

model = MCNet(
    num_classes=NUM_CLASSES
).to(DEVICE)

num_params = count_parameters(
    model
)

print(
    f"MCNet trainable parameters: "
    f"{num_params:,}"
)

print()


# ============================================================
# OPTIMIZER / SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LR
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=LR_FACTOR,
    patience=LR_PATIENCE,
    min_lr=MIN_LR
)


# ============================================================
# TRAIN
# ============================================================

best_band_loss = float(
    "inf"
)

epochs_without_improvement = 0

print("=" * 70)
print("TRAINING MCNet")
print("=" * 70)


for epoch in range(
    MAX_EPOCHS
):

    model.train()

    running_loss = 0.0

    for xb, yb in train_loader:

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            xb
        )

        loss = criterion(
            logits,
            yb
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
        )

    train_loss = (
        running_loss
        / len(train_loader)
    )

    (
        val_loss,
        val_acc,
        band_loss,
        band_acc
    ) = evaluate_val(
        model,
        val_loader
    )

    scheduler.step(
        val_loss
    )

    lr_now = (
        optimizer
        .param_groups[0]["lr"]
    )

    if band_loss < best_band_loss:

        best_band_loss = band_loss

        torch.save(
            model.state_dict(),
            CHECKPOINT
        )

        epochs_without_improvement = 0

        marker = " (best-band)"

    else:

        epochs_without_improvement += 1

        marker = ""

    print(
        f"Epoch {epoch+1:3d}: "
        f"TrainLoss {train_loss:.4f} | "
        f"ValLoss {val_loss:.4f} "
        f"(Acc {val_acc:.2f}%) | "
        f"Band{LOW_SNR_BAND} "
        f"Loss {band_loss:.4f} "
        f"(Acc {band_acc:.2f}%) | "
        f"LR {lr_now:.2e}"
        f"{marker}"
    )

    if (
        epochs_without_improvement
        >= EARLY_STOP_PATIENCE
    ):

        print(
            f"\nNo band improvement in "
            f"{EARLY_STOP_PATIENCE} epochs. "
            f"Stopping at epoch {epoch+1}."
        )

        break


# ============================================================
# LOAD BEST CHECKPOINT
# ============================================================

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        weights_only=True,
        map_location=DEVICE
    )
)

model.eval()


# ============================================================
# FINAL TEST
# ============================================================

test_acc = evaluate_test(
    model,
    test_loader
)

print()
print("=" * 70)
print("MCNET CLEAN TEST RESULTS")
print("=" * 70)

print(
    f"Final MCNet test accuracy: "
    f"{test_acc:.2f}%"
)

print(
    f"Checkpoint: {CHECKPOINT}"
)

print(
    f"Trainable parameters: "
    f"{num_params:,}"
)


# ============================================================
# PER-SNR
# ============================================================

snr_acc = accuracy_per_snr(
    model,
    X_test,
    y_test,
    snr_test
)

print()
print("Accuracy per SNR:")

for snr in sorted(
    snr_acc.keys()
):

    print(
        f"SNR {snr:4d} dB: "
        f"{snr_acc[snr]:.2f}%"
    )


# ============================================================
# RANGE SUMMARY
# ============================================================

ranges = snr_range_summary(
    snr_acc
)

print()
print("=" * 70)
print("SNR RANGE SUMMARY")
print("=" * 70)

print(
    f"Low  (< -10 dB): "
    f"{ranges['low']:.2f}%"
)

print(
    f"Mid  (-8 to 0 dB): "
    f"{ranges['mid']:.2f}%"
)

print(
    f"High (> 2 dB): "
    f"{ranges['high']:.2f}%"
)

print(
    f"Highest SNR-point accuracy: "
    f"{ranges['max']:.2f}%"
)

print("=" * 70)
print("DONE")
print("=" * 70)