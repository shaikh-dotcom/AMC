import csv
import torch
from torch.utils.data import DataLoader, TensorDataset

from lwamcnet_model import LWAMCNet


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(
    f"Using device: {device}"
)

if torch.cuda.is_available():
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

print()


# ============================================================
# LOAD DOMAIN-SHIFT DATA
# ============================================================

data = torch.load(
    "shifted_test_sets.pt",
    weights_only=False
)

conditions = data["conditions"]

y_test = data["y_test"]

mods = data["mods"]


print("Available test conditions:")

for name, X in conditions.items():

    print(
        f"  {name:12s}: "
        f"{tuple(X.shape)}"
    )

print()


# ============================================================
# BUILD LWAMCNET
# ============================================================

model = LWAMCNet(
    num_classes=len(mods),
    input_length=128,
    first_channels=64,
    channels=32,
    kernel_size=5
).to(device)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

ckpt_path = "lwamcnet_final.pt"

model.load_state_dict(
    torch.load(
        ckpt_path,
        weights_only=True,
        map_location=device
    )
)

model.eval()


num_params = sum(
    p.numel()
    for p in model.parameters()
)


print(
    f"LWAMCNet parameters: "
    f"{num_params:,}"
)

print(
    f"Loaded: {ckpt_path}"
)

print()


# ============================================================
# EVALUATE ONE CONDITION
# ============================================================

def evaluate_condition(X, y):

    loader = DataLoader(
        TensorDataset(
            X,
            y
        ),
        batch_size=256,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            outputs = model(
                X_batch
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == y_batch
            ).sum().item()

            total += y_batch.size(0)

    return (
        100.0
        * correct
        / total
    )


# ============================================================
# DOMAIN-SHIFT EVALUATION
# ============================================================

print("=" * 70)
print("LWAMCNet DOMAIN-SHIFT TEST")
print("=" * 70)

results = {}


for name, X in conditions.items():

    accuracy = evaluate_condition(
        X,
        y_test
    )

    results[name] = accuracy

    print(
        f"{name:15s}: "
        f"{accuracy:.2f}%"
    )


# ============================================================
# DOMAIN-SHIFT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LWAMCNet DOMAIN-SHIFT SUMMARY")
print("=" * 70)

clean_acc = results["clean"]


for name, accuracy in results.items():

    if name == "clean":

        print(
            f"{name:15s} "
            f"{accuracy:.2f}%"
        )

    else:

        drop = (
            clean_acc
            - accuracy
        )

        print(
            f"{name:15s} "
            f"{accuracy:.2f}% "
            f"(drop {drop:.2f} pp)"
        )


# ============================================================
# SAVE CSV
# ============================================================

with open(
    "lwamcnet_domain_shift_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "Condition",
            "Accuracy_percent",
            "Drop_from_clean_pp"
        ]
    )

    for name, accuracy in results.items():

        if name == "clean":

            drop = 0.0

        else:

            drop = (
                clean_acc
                - accuracy
            )

        writer.writerow(
            [
                name,
                accuracy,
                drop
            ]
        )


print(
    "\nSaved:"
)

print(
    "  lwamcnet_domain_shift_results.csv"
)