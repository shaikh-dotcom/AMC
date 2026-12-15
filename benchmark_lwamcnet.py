# benchmark_lwamcnet.py

import os
import time
import numpy as np
import torch

from lwamcnet_model import LWAMCNet


# ============================================================
# CONFIG
# ============================================================

CHECKPOINT = "lwamcnet_final.pt"

NUM_CLASSES = 11
INPUT_SHAPE = (2, 128)

BATCH_SIZES = [1, 10, 100]

WARMUP = 30
RUNS = 100

CPU = torch.device("cpu")
GPU = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DEVICE
# ============================================================

print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print()


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.isfile(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}"
    )

model = LWAMCNet(
    num_classes=NUM_CLASSES,
    input_length=128,
    first_channels=64,
    channels=32,
    kernel_size=5
)

state = torch.load(
    CHECKPOINT,
    weights_only=True,
    map_location="cpu"
)

model.load_state_dict(
    state,
    strict=True
)

model.eval()


# ============================================================
# FLOP COUNT
# ============================================================

def count_flops(model):

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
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
            f"FLOP counter failed: {exc}"
        )

        return None


# ============================================================
# LATENCY
# ============================================================

def benchmark_latency(
    model,
    device,
    batch_size,
    warmup=30,
    runs=100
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
# FORMATTERS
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


def format_latency(value):

    if value is None:
        return "N/A"

    if isinstance(value, float) and np.isnan(value):
        return "OOM"

    return f"{value:.4f}"


# ============================================================
# PARAMETERS
# ============================================================

params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


# ============================================================
# FLOPS
# ============================================================

flops = count_flops(model)

print("=" * 70)
print("FLOPs PER SAMPLE")
print("=" * 70)

print(
    f"{'Model':<20}"
    f"{'FLOPs/sample':>25}"
)

print("-" * 70)

print(
    f"{'LWAMCNet':<20}"
    f"{format_flops(flops):>25}"
)

print()


# ============================================================
# CPU LATENCY
# ============================================================

print("=" * 80)
print("CPU LATENCY (ms/sample)")
print("=" * 80)

print(
    f"{'Model':<20}"
    f"{'B=1':>15}"
    f"{'B=10':>15}"
    f"{'B=100':>15}"
)

print("-" * 80)

cpu_results = []

for batch_size in BATCH_SIZES:

    try:

        _, per_sample = benchmark_latency(
            model,
            CPU,
            batch_size,
            warmup=WARMUP,
            runs=RUNS
        )

    except RuntimeError as exc:

        print(
            f"CPU benchmark failed at B={batch_size}: {exc}"
        )

        per_sample = None

    cpu_results.append(per_sample)

print(
    f"{'LWAMCNet':<20}"
    f"{format_latency(cpu_results[0]):>15}"
    f"{format_latency(cpu_results[1]):>15}"
    f"{format_latency(cpu_results[2]):>15}"
)

print()


# ============================================================
# GPU LATENCY
# ============================================================

if torch.cuda.is_available():

    print("=" * 80)
    print("GPU LATENCY (ms/sample)")
    print("=" * 80)

    print(
        f"{'Model':<20}"
        f"{'B=1':>15}"
        f"{'B=10':>15}"
        f"{'B=100':>15}"
    )

    print("-" * 80)

    gpu_results = []

    for batch_size in BATCH_SIZES:

        try:

            _, per_sample = benchmark_latency(
                model,
                GPU,
                batch_size,
                warmup=WARMUP,
                runs=RUNS
            )

        except RuntimeError as exc:

            if "out of memory" in str(exc).lower():

                torch.cuda.empty_cache()

                per_sample = float("nan")

            else:

                print(
                    f"GPU benchmark failed at B={batch_size}: {exc}"
                )

                per_sample = None

        gpu_results.append(per_sample)

    print(
        f"{'LWAMCNet':<20}"
        f"{format_latency(gpu_results[0]):>15}"
        f"{format_latency(gpu_results[1]):>15}"
        f"{format_latency(gpu_results[2]):>15}"
    )

else:

    print("CUDA not available. GPU latency not measured.")