"""
generate_graph_data.py

Single script to produce the two things you don't currently have:

  1. Full per-epoch training history (for a loss/accuracy-vs-epoch figure).
     Your existing logs only recorded "new best" epochs, so this mode
     RETRAINS the chosen model, logging every single epoch this time.

  2. A confusion matrix on the test set (for a confusion-matrix figure).
     This mode does NOT retrain -- it loads your existing best checkpoint
     (same filename your original training script already saved) and just
     runs inference once.

Assumes this file sits in the same directory as:
    amc_data_split.pt
    hybrid_model_cbn.py   CSPMNet.py   lwamcnet_model.py   ulcnn_model.py

Usage
-----
    # retrain RoLA-Net with full per-epoch logging
    python generate_graph_data.py --model rola_net --mode train

    # confusion matrix for RoLA-Net at SNR >= 10 dB, from the EXISTING checkpoint
    python generate_graph_data.py --model rola_net --mode confusion --snr_min 10

    # do both, for every model
    python generate_graph_data.py --model all --mode both --snr_min 10

Outputs (per model, written to the current directory)
-------------------------------------------------------
    <name>_training_history.csv   one row per epoch:
                                   epoch, train_loss, val_loss, val_acc,
                                   band_loss, band_acc, lr, is_best
    <name>_relog_best.pt          checkpoint from the RETRAIN run (kept
                                   separate from your original checkpoint
                                   so nothing you already have gets overwritten)
    <name>_confusion_matrix.npy   raw (num_classes, num_classes) integer array
    <name>_confusion_matrix.csv   same, with modulation-name row/col labels
"""

import argparse
import importlib
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ------------------------------------------------------------------
# Reproducibility -- your rola_net/cspmnet/lwamcnet/ulcnn scripts did
# NOT originally set a seed, so a retrain here can land a hair off the
# numbers already in your paper tables. mcldnn/scnn already had this
# seed, so those should reproduce closely.
# ------------------------------------------------------------------
SEED = 42
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_FILE = "amc_data_split.pt"
LOW_SNR_BAND = (-12, -6)   # same narrow-band checkpoint-selection window as all your scripts
BATCH_SIZE = 256


# ------------------------------------------------------------------
# MCLDNN and SCNN have no standalone model file in what you uploaded --
# copied verbatim from train_mcldnn_pytorch.py / train_scnn_pytorch.py
# so the architecture is guaranteed identical to what you already trained.
# ------------------------------------------------------------------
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
        return self.fc_out(h)


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv1d(in_ch, in_ch, kernel_size, padding=0, groups=in_ch, bias=False)
        self.pointwise = nn.Conv1d(in_ch, out_ch, 1, bias=True)

    def forward(self, x):
        total_pad = self.kernel_size - 1
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        x = F.pad(x, (pad_left, pad_right))
        return self.pointwise(self.depthwise(x))


class SCNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()
        self.k1 = 16
        self.conv1 = nn.Conv1d(2, 128, kernel_size=self.k1, padding=0)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout)
        self.sepconv = DepthwiseSeparableConv1d(128, 64, kernel_size=8)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(64 * 128, num_classes)

    def forward(self, x):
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
        return self.fc(x.flatten(1))


# ------------------------------------------------------------------
# Registry: one entry per model, capturing the exact hyperparameters
# and checkpoint filename each of your original scripts used.
# ------------------------------------------------------------------
def _build_rola_net(mods, T):
    m = importlib.import_module("hybrid_model_cbn")
    return m.HybridAMCNet(num_classes=len(mods), num_subbands=8, stem_channels=32, input_length=T)

def _build_cspmnet(mods, T):
    m = importlib.import_module("CSPMNet")
    return m.CSPMNet(input_dim=[2, T], output_dim=len(mods))

def _build_lwamcnet(mods, T):
    m = importlib.import_module("lwamcnet_model")
    return m.LWAMCNet(num_classes=len(mods), input_length=T, first_channels=64, channels=32, kernel_size=5)

def _build_ulcnn(mods, T):
    m = importlib.import_module("ulcnn_model")
    return m.ULCNN(num_classes=len(mods), n_neuron=16, n_mobileunit=6, kernel_size=5)

def _build_mcldnn(mods, T):
    return MCLDNN(num_classes=len(mods))

def _build_scnn(mods, T):
    return SCNN(num_classes=len(mods), dropout=0.5)


MODEL_REGISTRY = {
    "rola_net":  dict(build=_build_rola_net,  checkpoint="hybrid_cbn_final.pt",
                       returns_tuple=False, patience=20,  max_epochs=150, lr_patience=10),
    "cspmnet":   dict(build=_build_cspmnet,   checkpoint="cspmnet_pat20_clean_snr.pt",
                       returns_tuple=True,  patience=20,  max_epochs=100, lr_patience=10),
    "lwamcnet":  dict(build=_build_lwamcnet,  checkpoint="lwamcnet_final.pt",
                       returns_tuple=False, patience=20,  max_epochs=150, lr_patience=10),
    "ulcnn":     dict(build=_build_ulcnn,     checkpoint="ulcnn_pat20_clean_snr.pt",
                       returns_tuple=False, patience=20,  max_epochs=100, lr_patience=10),
    "mcldnn":    dict(build=_build_mcldnn,    checkpoint="mcldnn_best.pt",
                       returns_tuple=False, patience=20,  max_epochs=200, lr_patience=20),
    "scnn":      dict(build=_build_scnn,      checkpoint="scnn_best.pt",
                       returns_tuple=False, patience=20,  max_epochs=200, lr_patience=20),
}


# ------------------------------------------------------------------
# Shared data pipeline -- identical split/augmentation to every one
# of your original training scripts.
# ------------------------------------------------------------------
def rotate_augment(X, y):
    I, Q = X[:, 0, :], X[:, 1, :]
    variants = [torch.stack([I, Q], 1), torch.stack([Q, -I], 1),
                torch.stack([-I, -Q], 1), torch.stack([-Q, I], 1)]
    return torch.cat(variants, 0), y.repeat(4)


def load_data():
    data = torch.load(DATA_FILE, weights_only=False)
    X_train_full, y_train_full = data["X_train"].float(), data["y_train"].long()
    X_test, y_test = data["X_test"].float(), data["y_test"].long()
    mods = data["mods"]
    snr_train_full = np.asarray(data["snr_train"])
    snr_test = np.asarray(data["snr_test"])

    X_train_np, X_val_np, y_train_np, y_val_np, _, snr_val_np = train_test_split(
        X_train_full.numpy(), y_train_full.numpy(), snr_train_full,
        test_size=0.15, random_state=42, stratify=y_train_full.numpy(),
    )
    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.long)
    snr_val = torch.tensor(snr_val_np, dtype=torch.long)

    X_train, y_train = rotate_augment(X_train, y_train)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val, snr_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, mods, X_test, y_test, snr_test, X_train.shape[-1]


def get_logits(model, x, cfg):
    out = model(x)
    return out[1] if cfg["returns_tuple"] else out


# ------------------------------------------------------------------
# Mode 1: retrain with full per-epoch logging
# ------------------------------------------------------------------
def evaluate_val(model, loader, cfg):
    model.eval()
    total_loss = total_correct = total_n = 0
    band_loss = band_correct = band_n = 0
    with torch.no_grad():
        for xb, yb, snrb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = get_logits(model, xb, cfg)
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
    return (total_loss / total_n, 100.0 * total_correct / total_n,
            band_loss / band_n if band_n else float("nan"),
            100.0 * band_correct / band_n if band_n else float("nan"))


def train_with_full_logging(name):
    cfg = MODEL_REGISTRY[name]
    train_loader, val_loader, test_loader, mods, X_test, y_test, snr_test, T = load_data()

    model = cfg["build"](mods, T).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{name}] trainable parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=cfg["lr_patience"], min_lr=1e-7)
    criterion = nn.CrossEntropyLoss()

    ckpt_path = f"{name}_relog_best.pt"
    history_path = f"{name}_training_history.csv"

    best_band_loss = float("inf")
    no_improve = 0
    rows = []

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = get_logits(model, xb, cfg)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)

        val_loss, val_acc, band_loss, band_acc = evaluate_val(model, val_loader, cfg)
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        is_best = band_loss < best_band_loss
        if is_best:
            best_band_loss = band_loss
            torch.save(model.state_dict(), ckpt_path)
            no_improve = 0
        else:
            no_improve += 1

        # THE KEY DIFFERENCE vs your original scripts: log every epoch, not just best
        rows.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                          val_acc=val_acc, band_loss=band_loss, band_acc=band_acc,
                          lr=lr_now, is_best=int(is_best)))

        print(f"[{name}] Epoch {epoch:3d}: TrainLoss {train_loss:.4f} | "
              f"ValLoss {val_loss:.4f} (Acc {val_acc:.2f}%) | "
              f"Band Loss {band_loss:.4f} (Acc {band_acc:.2f}%){' (best)' if is_best else ''}")

        if no_improve >= cfg["patience"]:
            print(f"[{name}] Stopped: no improvement in {cfg['patience']} epochs.")
            break

    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{name}] Saved: {history_path}  ({len(rows)} epochs), {ckpt_path}")


# ------------------------------------------------------------------
# Mode 2: confusion matrix from the EXISTING checkpoint (no retraining)
# ------------------------------------------------------------------
def build_confusion_matrix(name, snr_min=None, snr_max=None):
    cfg = MODEL_REGISTRY[name]
    _, _, test_loader, mods, X_test, y_test, snr_test, T = load_data()

    model = cfg["build"](mods, T).to(DEVICE)
    state = torch.load(cfg["checkpoint"], map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"[{name}] loaded existing checkpoint: {cfg['checkpoint']}")

    all_preds, all_labels = [], []
    with torch.no_grad():
        for i in range(len(X_test)):
            snr = int(snr_test[i])
            if snr_min is not None and snr < snr_min:
                continue
            if snr_max is not None and snr > snr_max:
                continue
            x = X_test[i].unsqueeze(0).to(DEVICE)
            logits = get_logits(model, x, cfg)
            pred = logits.argmax(dim=1).item()
            all_preds.append(pred)
            all_labels.append(int(y_test[i].item()))

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(mods))))
    band_desc = f"SNR[{snr_min if snr_min is not None else 'min'}," \
                f"{snr_max if snr_max is not None else 'max'}]"
    print(f"[{name}] confusion matrix computed over {len(all_labels)} samples ({band_desc})")

    np.save(f"{name}_confusion_matrix.npy", cm)
    with open(f"{name}_confusion_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + list(mods))
        for label, row in zip(mods, cm):
            writer.writerow([label] + list(row))
    print(f"[{name}] Saved: {name}_confusion_matrix.npy, {name}_confusion_matrix.csv")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                         choices=list(MODEL_REGISTRY.keys()) + ["all"])
    parser.add_argument("--mode", required=True, choices=["train", "confusion", "both"])
    parser.add_argument("--snr_min", type=int, default=None,
                         help="Only include test samples with SNR >= this value "
                              "when building the confusion matrix.")
    parser.add_argument("--snr_max", type=int, default=None)
    args = parser.parse_args()

    names = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    for name in names:
        if args.mode in ("train", "both"):
            train_with_full_logging(name)
        if args.mode in ("confusion", "both"):
            build_confusion_matrix(name, snr_min=args.snr_min, snr_max=args.snr_max)