import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 11
INPUT_SHAPE = (2, 128)

BATCH_SIZES = [1, 10, 100]

WARMUP = 50
RUNS = 200

DEVICE_CPU = torch.device("cpu")
DEVICE_GPU = torch.device("cuda")

# ============================================================
# IMPORT ONLY SAFE MODEL-DEFINITION FILES
# ============================================================

from hybrid_model_cbn import HybridAMCNet
from ulcnn_model import ULCNN
from CSPMNet import CSPMNet

# IMPORTANT:
# We DO NOT import train_scnn_pytorch.py
# We DO NOT import train_mcldnn_pytorch.py
# Their classes are defined below.


# ============================================================
# EXACT SCNN ARCHITECTURE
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

        x = F.pad(
            x,
            (pad_left, pad_right)
        )

        x = self.depthwise(x)
        x = self.pointwise(x)

        return x


class SCNN(nn.Module):

    def __init__(
        self,
        num_classes=11,
        dropout=0.5
    ):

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

        x = F.relu(
            self.conv1(x)
        )

        x = self.bn1(x)

        x = self.drop1(x)

        x = F.relu(
            self.sepconv(x)
        )

        x = self.bn2(x)

        x = self.drop2(x)

        x = x.flatten(1)

        logits = self.fc(x)

        return logits


# ============================================================
# EXACT MCLDNN ARCHITECTURE
# ============================================================

class MCLDNN(nn.Module):

    def __init__(
        self,
        num_classes=11,
        dropout=0.5
    ):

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

        self.fc1 = nn.Linear(
            128,
            128
        )

        self.fc2 = nn.Linear(
            128,
            128
        )

        self.fc_out = nn.Linear(
            128,
            num_classes
        )

        self.drop = nn.Dropout(
            self.dropout_p
        )

    def forward(self, x):

        iq = x.unsqueeze(1)

        i = x[:, 0:1, :]
        q = x[:, 1:2, :]

        x1 = F.relu(
            self.conv_iq(iq)
        )

        x2 = F.relu(
            self.conv_i(i)
        )

        x3 = F.relu(
            self.conv_q(q)
        )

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

        x1c = x1[
            ...,
            :t_common
        ]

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
# EXACT LWAMCNet ARCHITECTURE
# ============================================================

class DSCResidualUnit(nn.Module):

    def __init__(
        self,
        channels,
        kernel_size=5
    ):

        super().__init__()

        pad = kernel_size // 2

        self.dw1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=True
        )

        self.pw1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=1,
            bias=True
        )

        self.bn1 = nn.BatchNorm1d(
            channels
        )

        self.dw2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=True
        )

        self.pw2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=1,
            bias=True
        )

        self.bn2 = nn.BatchNorm1d(
            channels
        )

        self.relu = nn.ReLU(
            inplace=True
        )

    def forward(self, x):

        residual = x

        out = self.dw1(x)
        out = self.pw1(out)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.dw2(out)
        out = self.pw2(out)
        out = self.bn2(out)

        out = out + residual

        out = self.relu(out)

        return out


class DSCResidualStack(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels=32,
        kernel_size=5
    ):

        super().__init__()

        self.fuse = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True
        )

        self.unit1 = DSCResidualUnit(
            out_channels,
            kernel_size
        )

        self.unit2 = DSCResidualUnit(
            out_channels,
            kernel_size
        )

        self.pool = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

    def forward(self, x):

        x = self.fuse(x)

        x = self.unit1(x)

        x = self.unit2(x)

        x = self.pool(x)

        return x


class GDWConv(nn.Module):

    def __init__(
        self,
        channels,
        time_length
    ):

        super().__init__()

        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=time_length,
            groups=channels,
            bias=True
        )

        self.relu = nn.ReLU(
            inplace=True
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.relu(x)

        return x.squeeze(-1)


class LWAMCNet(nn.Module):

    def __init__(
        self,
        num_classes=11,
        input_length=128,
        first_channels=64,
        channels=32,
        kernel_size=5
    ):

        super().__init__()

        self.input_length = input_length

        self.first_conv = nn.Conv1d(
            in_channels=2,
            out_channels=first_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True
        )

        self.first_relu = nn.ReLU(
            inplace=True
        )

        self.stack1 = DSCResidualStack(
            first_channels,
            channels,
            kernel_size
        )

        self.stack2 = DSCResidualStack(
            channels,
            channels,
            kernel_size
        )

        self.stack3 = DSCResidualStack(
            channels,
            channels,
            kernel_size
        )

        final_length = input_length // 8

        self.gdwconv = GDWConv(
            channels,
            final_length
        )

        self.fc = nn.Linear(
            channels,
            num_classes
        )

    def forward(self, x):

        x = self.first_conv(x)

        x = self.first_relu(x)

        x = self.stack1(x)

        x = self.stack2(x)

        x = self.stack3(x)

        x = self.gdwconv(x)

        x = self.fc(x)

        return x


# ============================================================
# CHECKPOINTS
# ============================================================

CHECKPOINTS = {

    "RoLA-Net":
        "hybrid_cbn_final.pt",

    "ULCNN":
        "ulcnn_pat20_clean_snr.pt",

    "CSPMNet":
        "cspmnet_faithful_best.pt",

    "MCLDNN":
        "mcldnn_best.pt",

    "SCNN":
        "scnn_best.pt",

    "LWAMCNet":
        "lwamcnet_final.pt",
}


# ============================================================
# MODEL CONSTRUCTORS
# ============================================================

def create_models():

    models = {}

    # --------------------------------------------------------
    # RoLA-Net
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["RoLA-Net"]
    ):

        model = HybridAMCNet(
            num_classes=NUM_CLASSES,
            num_subbands=8,
            stem_channels=32,
            input_length=128,
        )

        state = torch.load(
            CHECKPOINTS["RoLA-Net"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["RoLA-Net"] = model

    else:

        print(
            "[SKIP] RoLA-Net checkpoint:",
            CHECKPOINTS["RoLA-Net"]
        )


    # --------------------------------------------------------
    # ULCNN
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["ULCNN"]
    ):

        model = ULCNN(
            num_classes=NUM_CLASSES,
            n_neuron=16,
            n_mobileunit=6,
            kernel_size=5,
        )

        state = torch.load(
            CHECKPOINTS["ULCNN"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["ULCNN"] = model

    else:

        print(
            "[SKIP] ULCNN checkpoint:",
            CHECKPOINTS["ULCNN"]
        )


    # --------------------------------------------------------
    # CSPMNet
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["CSPMNet"]
    ):

        model = CSPMNet(
            input_dim=[2, 128],
            output_dim=NUM_CLASSES
        )

        state = torch.load(
            CHECKPOINTS["CSPMNet"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["CSPMNet"] = model

    else:

        print(
            "[SKIP] CSPMNet checkpoint:",
            CHECKPOINTS["CSPMNet"]
        )


    # --------------------------------------------------------
    # MCLDNN
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["MCLDNN"]
    ):

        model = MCLDNN(
            num_classes=NUM_CLASSES
        )

        state = torch.load(
            CHECKPOINTS["MCLDNN"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["MCLDNN"] = model

    else:

        print(
            "[SKIP] MCLDNN checkpoint:",
            CHECKPOINTS["MCLDNN"]
        )


    # --------------------------------------------------------
    # SCNN
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["SCNN"]
    ):

        model = SCNN(
            num_classes=NUM_CLASSES,
            dropout=0.5
        )

        state = torch.load(
            CHECKPOINTS["SCNN"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["SCNN"] = model

    else:

        print(
            "[SKIP] SCNN checkpoint:",
            CHECKPOINTS["SCNN"]
        )


    # --------------------------------------------------------
    # LWAMCNet
    # --------------------------------------------------------

    if os.path.isfile(
        CHECKPOINTS["LWAMCNet"]
    ):

        model = LWAMCNet(
            num_classes=NUM_CLASSES,
            input_length=128,
            first_channels=64,
            channels=32,
            kernel_size=5
        )

        state = torch.load(
            CHECKPOINTS["LWAMCNet"],
            weights_only=True,
            map_location="cpu"
        )

        model.load_state_dict(
            state,
            strict=True
        )

        models["LWAMCNet"] = model

    else:

        print(
            "[SKIP] LWAMCNet checkpoint:",
            CHECKPOINTS["LWAMCNet"]
        )


    return models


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
# LOGIT HANDLER
# ============================================================

def get_logits(model, x):

    output = model(x)

    if isinstance(output, tuple):

        return output[-1]

    return output


# ============================================================
# FLOP COUNT
# ============================================================

def count_flops(model):

    try:

        from torch.utils.flop_counter import (
            FlopCounterMode
        )

    except ImportError:

        print(
            "FlopCounterMode unavailable."
        )

        return None


    model = model.to(
        DEVICE_CPU
    ).eval()

    x = torch.randn(
        1,
        INPUT_SHAPE[0],
        INPUT_SHAPE[1],
        device=DEVICE_CPU
    )


    try:

        with torch.no_grad():

            with FlopCounterMode(
                display=False
            ) as counter:

                _ = get_logits(
                    model,
                    x
                )

        return int(
            counter.get_total_flops()
        )

    except Exception as exc:

        print(
            f"FLOP counting failed: {exc}"
        )

        return None


# ============================================================
# LATENCY BENCHMARK
# ============================================================

def benchmark_latency(
    model,
    device,
    batch_size
):

    model = model.to(
        device
    ).eval()


    x = torch.randn(
        batch_size,
        INPUT_SHAPE[0],
        INPUT_SHAPE[1],
        device=device
    )


    with torch.inference_mode():

        # ----------------------------------------------------
        # Warmup
        # ----------------------------------------------------

        for _ in range(WARMUP):

            _ = get_logits(
                model,
                x
            )


        if device.type == "cuda":

            torch.cuda.synchronize()


        # ----------------------------------------------------
        # Timed runs
        # ----------------------------------------------------

        start = time.perf_counter()


        for _ in range(RUNS):

            _ = get_logits(
                model,
                x
            )


        if device.type == "cuda":

            torch.cuda.synchronize()


        elapsed = (
            time.perf_counter()
            - start
        )


    total_batch_ms = (
        elapsed
        * 1000.0
        / RUNS
    )


    per_sample_ms = (
        total_batch_ms
        / batch_size
    )


    return (
        total_batch_ms,
        per_sample_ms
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 100)
print("SIX-MODEL COMPLEXITY + LATENCY BENCHMARK")
print("=" * 100)

print(
    f"CUDA available: "
    f"{torch.cuda.is_available()}"
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print(
    "Input shape:",
    INPUT_SHAPE
)

print(
    "Batch sizes:",
    BATCH_SIZES
)

print(
    "Warmup:",
    WARMUP
)

print(
    "Timed runs:",
    RUNS
)

print()


# ============================================================
# LOAD
# ============================================================

models = create_models()

if len(models) == 0:

    raise RuntimeError(
        "No models were successfully loaded."
    )

print(
    "Successfully loaded:"
)

for name in models:

    print(
        "  -",
        name
    )

print()


# ============================================================
# COMPLEXITY
# ============================================================

print("=" * 100)
print("MODEL COMPLEXITY")
print("=" * 100)

print(
    f"{'Model':<15}"
    f"{'Params':>15}"
    f"{'FLOPs/sample':>25}"
)

print("-" * 100)


complexity_results = {}


for name, model in models.items():

    params = count_parameters(
        model
    )

    flops = count_flops(
        model
    )

    complexity_results[name] = {
        "params": params,
        "flops": flops
    }


    if flops is None:

        flop_text = "N/A"

    elif flops >= 1e9:

        flop_text = (
            f"{flops / 1e9:.6f} GFLOPs"
        )

    elif flops >= 1e6:

        flop_text = (
            f"{flops / 1e6:.6f} MFLOPs"
        )

    elif flops >= 1e3:

        flop_text = (
            f"{flops / 1e3:.3f} KFLOPs"
        )

    else:

        flop_text = (
            f"{flops:,} FLOPs"
        )


    print(
        f"{name:<15}"
        f"{params:>15,}"
        f"{flop_text:>25}"
    )


print()


# ============================================================
# CPU LATENCY
# ============================================================

print("=" * 100)
print("CPU LATENCY (ms/sample)")
print("=" * 100)

print(
    f"{'Model':<15}"
    f"{'B=1':>15}"
    f"{'B=10':>15}"
    f"{'B=100':>15}"
)

print("-" * 100)


cpu_results = {}


for name, model in models.items():

    cpu_results[name] = {}

    values = []


    for batch_size in BATCH_SIZES:

        try:

            _, per_sample = benchmark_latency(
                model,
                DEVICE_CPU,
                batch_size
            )

        except RuntimeError as exc:

            print(
                f"[CPU ERROR] "
                f"{name}, B={batch_size}: "
                f"{exc}"
            )

            per_sample = None


        cpu_results[name][
            batch_size
        ] = per_sample

        values.append(
            per_sample
        )


    def fmt(x):

        if x is None:

            return "N/A"

        return f"{x:.4f}"


    print(
        f"{name:<15}"
        f"{fmt(values[0]):>15}"
        f"{fmt(values[1]):>15}"
        f"{fmt(values[2]):>15}"
    )


print()


# ============================================================
# GPU LATENCY
# ============================================================

gpu_results = {}


if torch.cuda.is_available():

    print("=" * 100)
    print("GPU LATENCY (ms/sample)")
    print("=" * 100)

    print(
        f"{'Model':<15}"
        f"{'B=1':>15}"
        f"{'B=10':>15}"
        f"{'B=100':>15}"
    )

    print("-" * 100)


    for name, model in models.items():

        gpu_results[name] = {}

        values = []


        for batch_size in BATCH_SIZES:

            try:

                _, per_sample = benchmark_latency(
                    model,
                    DEVICE_GPU,
                    batch_size
                )

            except RuntimeError as exc:

                if "out of memory" in str(
                    exc
                ).lower():

                    torch.cuda.empty_cache()

                    per_sample = None

                    print(
                        f"[GPU OOM] "
                        f"{name}, B={batch_size}"
                    )

                else:

                    print(
                        f"[GPU ERROR] "
                        f"{name}, B={batch_size}: "
                        f"{exc}"
                    )

                    per_sample = None


            gpu_results[name][
                batch_size
            ] = per_sample

            values.append(
                per_sample
            )


        print(
            f"{name:<15}"
            f"{fmt(values[0]):>15}"
            f"{fmt(values[1]):>15}"
            f"{fmt(values[2]):>15}"
        )


    print()


# ============================================================
# FINAL PAPER TABLE
# ============================================================

print("=" * 150)
print("FINAL PAPER TABLE")
print("=" * 150)


print(
    f"{'Model':<15}"
    f"{'Params':>12}"
    f"{'FLOPs':>16}"
    f"{'CPU B1':>12}"
    f"{'CPU B10':>12}"
    f"{'CPU B100':>12}"
    f"{'GPU B1':>12}"
    f"{'GPU B10':>12}"
    f"{'GPU B100':>12}"
)

print("-" * 150)


for name in models:

    params = complexity_results[
        name
    ]["params"]

    flops = complexity_results[
        name
    ]["flops"]


    cpu1 = cpu_results[
        name
    ].get(1)

    cpu10 = cpu_results[
        name
    ].get(10)

    cpu100 = cpu_results[
        name
    ].get(100)


    gpu1 = gpu_results.get(
        name,
        {}
    ).get(1)

    gpu10 = gpu_results.get(
        name,
        {}
    ).get(10)

    gpu100 = gpu_results.get(
        name,
        {}
    ).get(100)


    if flops is None:

        flop_text = "N/A"

    elif flops >= 1e9:

        flop_text = (
            f"{flops / 1e9:.3f}G"
        )

    elif flops >= 1e6:

        flop_text = (
            f"{flops / 1e6:.3f}M"
        )

    else:

        flop_text = (
            f"{flops / 1e3:.3f}K"
        )


    print(
        f"{name:<15}"
        f"{params:>12,}"
        f"{flop_text:>16}"
        f"{fmt(cpu1):>12}"
        f"{fmt(cpu10):>12}"
        f"{fmt(cpu100):>12}"
        f"{fmt(gpu1):>12}"
        f"{fmt(gpu10):>12}"
        f"{fmt(gpu100):>12}"
    )


# ============================================================
# BENCHMARK INFORMATION
# ============================================================

print()
print("=" * 100)
print("BENCHMARK INFORMATION")
print("=" * 100)

print(
    "Latency unit : ms/sample"
)

print(
    "FLOPs        : per sample"
)

print(
    "Input        : (2, 128)"
)

print(
    "Batch sizes  : 1, 10, 100"
)

print(
    "Warmup runs  :",
    WARMUP
)

print(
    "Timed runs   :",
    RUNS
)

if torch.cuda.is_available():

    print(
        "GPU          :",
        torch.cuda.get_device_name(0)
    )

print()
print(
    "IMPORTANT: No training is performed by this script."
)
print(
    "SCNN/MCLDNN/LWAMCNet architectures are defined "
    "directly in this file."
)
print(
    "Only the saved checkpoints are loaded."
)

print("=" * 100)