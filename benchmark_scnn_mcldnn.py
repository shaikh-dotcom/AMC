# benchmark_scnn_mcldnn.py
# ============================================================
# FLOPs + CPU/GPU latency benchmark for SCNN and MCLDNN
# Input: (B, 2, 128)
# Batch sizes: 1, 10, 100
# ============================================================

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIG
# ============================================================

SEED = 42

DEVICE_GPU = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_CPU = torch.device("cpu")

NUM_CLASSES = 11
INPUT_SHAPE = (2, 128)

BATCH_SIZES = [1, 10, 100]

WARMUP = 30
RUNS = 100

SCNN_CHECKPOINT = "scnn_best.pt"
MCLDNN_CHECKPOINT = "mcldnn_best.pt"

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print()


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


# ============================================================
# SCNN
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

        x = F.pad(x, (pad_left, pad_right))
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
# MCLDNN
# ============================================================

class MCLDNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()

        self.dropout_p = dropout

        self.conv_iq = nn.Conv2d(
            1,
            50,
            kernel_size=(2, 8),
            padding=(0, 4)
        )

        self.conv_i = nn.Conv1d(
            1,
            50,
            kernel_size=8,
            padding=7
        )

        self.conv_q = nn.Conv1d(
            1,
            50,
            kernel_size=8,
            padding=7
        )

        self.conv_merge = nn.Conv2d(
            50,
            50,
            kernel_size=(1, 8),
            padding=(0, 4)
        )

        self.conv_final = nn.Conv2d(
            100,
            100,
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

        xcatc = x_cat[
            :, :, :1, :t_common
        ]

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
            1,
            2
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
# LOAD CHECKPOINTS
# ============================================================

def load_model(name):

    if name == "SCNN":

        model = SCNN(
            num_classes=NUM_CLASSES,
            dropout=0.5
        )

        checkpoint = SCNN_CHECKPOINT

    elif name == "MCLDNN":

        model = MCLDNN(
            num_classes=NUM_CLASSES,
            dropout=0.5
        )

        checkpoint = MCLDNN_CHECKPOINT

    else:
        raise ValueError(f"Unknown model: {name}")

    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    state = torch.load(
        checkpoint,
        weights_only=True,
        map_location="cpu"
    )

    model.load_state_dict(
        state,
        strict=True
    )

    return model


# ============================================================
# FLOP COUNT
# ============================================================

def count_flops(model):

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        print("torch.utils.flop_counter is unavailable.")
        return None

    model = model.to("cpu").eval()

    x = torch.randn(
        1,
        INPUT_SHAPE[0],
        INPUT_SHAPE[1],
        dtype=torch.float32
    )

    try:

        with torch.inference_mode():

            with FlopCounterMode(
                display=False
            ) as flop_counter:

                model(x)

        return int(
            flop_counter.get_total_flops()
        )

    except Exception as exc:

        print(
            f"FLOP counting failed: {exc}"
        )

        return None


# ============================================================
# LATENCY
# ============================================================

def benchmark_latency(
    model,
    device,
    batch_size,
    warmup=WARMUP,
    runs=RUNS
):

    model = model.to(device).eval()

    x = torch.randn(
        batch_size,
        INPUT_SHAPE[0],
        INPUT_SHAPE[1],
        device=device,
        dtype=torch.float32
    )

    with torch.inference_mode():

        # Warm-up
        for _ in range(warmup):
            model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timed runs
        start = time.perf_counter()

        for _ in range(runs):
            model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

    total_batch_ms = (
        (end - start) * 1000.0 / runs
    )

    per_sample_ms = (
        total_batch_ms / batch_size
    )

    return total_batch_ms, per_sample_ms


# ============================================================
# FORMATTING
# ============================================================

def format_flops(flops):

    if flops is None:
        return "N/A"

    if flops >= 1e9:
        return f"{flops / 1e9:.6f} GFLOPs"

    if flops >= 1e6:
        return f"{flops / 1e6:.6f} MFLOPs"

    if flops >= 1e3:
        return f"{flops / 1e3:.3f} KFLOPs"

    return f"{flops:,} FLOPs"


def format_latency(x):

    if x is None:
        return "N/A"

    if isinstance(x, float) and np.isnan(x):
        return "OOM"

    return f"{x:.4f}"


# ============================================================
# MAIN
# ============================================================

models = {
    "SCNN": load_model("SCNN"),
    "MCLDNN": load_model("MCLDNN"),
}


# ============================================================
# FLOPS
# ============================================================

print("=" * 70)
print("FLOPs PER SAMPLE")
print("=" * 70)

print(
    f"{'Model':<15}"
    f"{'FLOPs/sample':>25}"
)

print("-" * 70)

flop_results = {}

for name, model in models.items():

    flops = count_flops(model)

    flop_results[name] = flops

    print(
        f"{name:<15}"
        f"{format_flops(flops):>25}"
    )

print()


# ============================================================
# CPU LATENCY
# ============================================================

print("=" * 90)
print("CPU LATENCY (ms/sample)")
print("=" * 90)

print(
    f"{'Model':<15}"
    f"{'B=1':>15}"
    f"{'B=10':>15}"
    f"{'B=100':>15}"
)

print("-" * 90)

for name, model in models.items():

    results = []

    for batch_size in BATCH_SIZES:

        try:

            _, per_sample = benchmark_latency(
                model,
                DEVICE_CPU,
                batch_size
            )

        except RuntimeError as exc:

            print(
                f"CPU benchmark failed "
                f"for {name}, B={batch_size}: {exc}"
            )

            per_sample = None

        results.append(per_sample)

    print(
        f"{name:<15}"
        f"{format_latency(results[0]):>15}"
        f"{format_latency(results[1]):>15}"
        f"{format_latency(results[2]):>15}"
    )

print()


# ============================================================
# GPU LATENCY
# ============================================================

if torch.cuda.is_available():

    print("=" * 90)
    print("GPU LATENCY (ms/sample)")
    print("=" * 90)

    print(
        f"{'Model':<15}"
        f"{'B=1':>15}"
        f"{'B=10':>15}"
        f"{'B=100':>15}"
    )

    print("-" * 90)

    for name, model in models.items():

        results = []

        for batch_size in BATCH_SIZES:

            try:

                _, per_sample = benchmark_latency(
                    model,
                    DEVICE_GPU,
                    batch_size
                )

            except RuntimeError as exc:

                if "out of memory" in str(exc).lower():

                    torch.cuda.empty_cache()

                    per_sample = float("nan")

                else:

                    print(
                        f"GPU benchmark failed "
                        f"for {name}, B={batch_size}: {exc}"
                    )

                    per_sample = None

            results.append(per_sample)

        print(
            f"{name:<15}"
            f"{format_latency(results[0]):>15}"
            f"{format_latency(results[1]):>15}"
            f"{format_latency(results[2]):>15}"
        )

else:

    print("CUDA not available. GPU latency not measured.")