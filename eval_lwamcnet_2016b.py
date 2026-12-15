import pickle
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from lwamcnet_model import LWAMCNet


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print()


# ============================================================
# LOAD RADIO ML 2016.10b
# ============================================================

print("Loading RadioML2016.10b...")

with open(
    "RML2016.10b.dat",
    "rb"
) as f:

    data_10b = pickle.load(
        f,
        encoding="latin1"
    )


# ============================================================
# LOAD TRAINING CLASS MAPPING
# ============================================================

split = torch.load(
    "amc_data_split.pt",
    weights_only=False
)

mods_train = split["mods"]

mod_to_idx = {
    mod: i
    for i, mod in enumerate(mods_train)
}


print("Training classes:")
for i, mod in enumerate(mods_train):
    print(f"  {i}: {mod}")

print()


# ============================================================
# FIND AM-SSB CLASS
# ============================================================

if "AM-SSB" in mod_to_idx:

    amssb_idx = mod_to_idx["AM-SSB"]

else:

    amssb_idx = None


# ============================================================
# CHECK 2016.10b CLASSES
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

print("Classes found in 2016.10b:")
print(mods_10b)

print()

print("Dropped classes:")
print(dropped)

print()


# ============================================================
# BUILD 2016.10b EVALUATION DATASET
# ============================================================

X_list = []
y_list = []
snr_list = []

for (mod, snr), signals in data_10b.items():

    # Only classes known by the LWAMCNet output layer
    if mod not in mod_to_idx:
        continue

    label = mod_to_idx[mod]

    for sig in signals:

        X_list.append(sig)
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


print("=" * 70)
print("2016.10b EVALUATION DATASET")
print("=" * 70)

print(
    f"Samples: {X_10b.shape[0]:,}"
)

print(
    f"Shape  : {tuple(X_10b.shape)}"
)

print(
    f"SNRs   : {sorted(set(snr_10b))}"
)

print()


# ============================================================
# LOAD LWAMCNET
# ============================================================

ckpt_path = "lwamcnet_final.pt"

model = LWAMCNet(
    num_classes=len(mods_train),
    input_length=128,
    first_channels=64,
    channels=32,
    kernel_size=5
).to(device)


model.load_state_dict(
    torch.load(
        ckpt_path,
        weights_only=True,
        map_location=device
    )
)

model.eval()


params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print("=" * 70)
print("LWAMCNet")
print("=" * 70)

print(
    f"Trainable parameters: {params:,}"
)

print(
    f"Checkpoint: {ckpt_path}"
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
    batch_size=256,
    shuffle=False
)


# ============================================================
# EVALUATION
# ============================================================

correct_u = 0
correct_r = 0
total = 0

snr_correct_u = {}
snr_correct_r = {}
snr_total = {}


with torch.no_grad():

    sample_offset = 0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)

        # ----------------------------------------------------
        # Unrestricted
        # ----------------------------------------------------

        preds_u = logits.argmax(
            dim=1
        )

        correct_u += (
            preds_u == y_batch
        ).sum().item()

        # ----------------------------------------------------
        # Restricted
        # AM-SSB cannot be selected
        # ----------------------------------------------------

        if amssb_idx is not None:

            logits_masked = logits.clone()

            logits_masked[:, amssb_idx] = float("-inf")

            preds_r = logits_masked.argmax(
                dim=1
            )

        else:

            preds_r = preds_u


        correct_r += (
            preds_r == y_batch
        ).sum().item()

        total += y_batch.size(0)


        # ----------------------------------------------------
        # Per-SNR
        # ----------------------------------------------------

        batch_size = y_batch.size(0)

        batch_snrs = snr_10b[
            sample_offset:
            sample_offset + batch_size
        ]

        for j in range(batch_size):

            snr = int(
                batch_snrs[j]
            )

            snr_total[snr] = (
                snr_total.get(snr, 0) + 1
            )

            if preds_u[j].item() == y_batch[j].item():

                snr_correct_u[snr] = (
                    snr_correct_u.get(snr, 0) + 1
                )

            if preds_r[j].item() == y_batch[j].item():

                snr_correct_r[snr] = (
                    snr_correct_r.get(snr, 0) + 1
                )

        sample_offset += batch_size


# ============================================================
# FINAL OVERALL RESULTS
# ============================================================

acc_u = (
    100.0
    * correct_u
    / total
)

acc_r = (
    100.0
    * correct_r
    / total
)

gap = acc_r - acc_u


print("=" * 70)
print("LWAMCNet 2016.10b TEST")
print("=" * 70)

print(
    f"Unrestricted accuracy:               "
    f"{acc_u:.2f}%"
)

print(
    f"Restricted (AM-SSB masked) accuracy: "
    f"{acc_r:.2f}%"
)

print(
    f"AM-SSB attractor gap:                "
    f"{gap:.2f} points"
)

print(
    f"Samples evaluated:                   "
    f"{total:,}"
)

print(
    f"Parameters:                          "
    f"{params:,}"
)


# ============================================================
# PER-SNR RESULTS
# ============================================================

print("\nUnrestricted accuracy per SNR:")

snr_results_u = []

for snr in sorted(snr_total.keys()):

    acc = (
        100.0
        * snr_correct_u.get(snr, 0)
        / snr_total[snr]
    )

    snr_results_u.append(
        (snr, acc)
    )

    print(
        f"SNR {snr:4d} dB: "
        f"{acc:.2f}%"
    )


print("\nRestricted accuracy per SNR:")

snr_results_r = []

for snr in sorted(snr_total.keys()):

    acc = (
        100.0
        * snr_correct_r.get(snr, 0)
        / snr_total[snr]
    )

    snr_results_r.append(
        (snr, acc)
    )

    print(
        f"SNR {snr:4d} dB: "
        f"{acc:.2f}%"
    )


# ============================================================
# SAVE CSV
# ============================================================

with open(
    "lwamcnet_2016b_snr_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "SNR_dB",
            "Unrestricted_Accuracy_percent",
            "Restricted_Accuracy_percent"
        ]
    )

    for snr in sorted(snr_total.keys()):

        acc_u_snr = (
            100.0
            * snr_correct_u.get(snr, 0)
            / snr_total[snr]
        )

        acc_r_snr = (
            100.0
            * snr_correct_r.get(snr, 0)
            / snr_total[snr]
        )

        writer.writerow(
            [
                snr,
                acc_u_snr,
                acc_r_snr
            ]
        )


print(
    "\nSaved:"
)

print(
    "  lwamcnet_2016b_snr_results.csv"
)