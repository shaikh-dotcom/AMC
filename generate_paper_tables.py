"""
Clean single-file paper-table generator for the supplied RadioML/AMC project.

Run from the project directory.
Prints tables only (no training).

Fixes included:
- tuple-safe logits handling everywhere (for models like CSPMNet)
- safe checkpoint/model loading checks
- 2016.10b IQ shape correction ((128,2)->(2,128))
"""

import os
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------------------------------------------------
# Device
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# -----------------------------------------------------------------------------
# Files
# -----------------------------------------------------------------------------
DATA_SPLIT = "amc_data_split.pt"
SHIFTED_SETS = "shifted_test_sets.pt"
DATA_10B = "RML2016.10b.dat"

CKPT = {
    # 8-subband original ablations (hybrid_model.py family)
    "orig_aug_bn": "ablation_narrowband_aug_and_bn.pt",
    "orig_aug_only": "ablation_narrowband_aug_only.pt",
    "orig_bn_only": "ablation_narrowband_bn_only.pt",
    "orig_plain": "ablation_narrowband_plain.pt",

    # Backend/frontend width studies (param_lever_final.py family)
    "backend_cut": "lever_final_backend_cut_full.pt",
    "frontend_cut": "lever_final_frontend_cut_full.pt",
    "backend_final": "backend_cut_final.pt",

    # Proposed model
    "rola": "hybrid_cbn_final.pt",

    # Baselines
    "ulcnn": "ulcnn_pat20_clean_snr.pt",
    "cspmnet": "cspmnet_faithful_best.pt",

    # Optional reduced checkpoint (may not exist)
    "reduced_aug_bn": "ablation_narrowband_reduced_aug_and_bn.pt",
}


def exists(path):
    return os.path.isfile(path)


def ckpt_state(key):
    path = CKPT[key]
    if not exists(path):
        return None
    return torch.load(path, weights_only=True, map_location="cpu")


# -----------------------------------------------------------------------------
# Exact Hybrid/ablation architecture from hybrid_model.py
# -----------------------------------------------------------------------------
class HybridFrontEnd(nn.Module):
    def __init__(self, num_subbands=8, kernel_size=15, lags=(1, 2, 4, 8)):
        super().__init__()
        self.lags = lags
        pad = kernel_size // 2
        self.conv_r = nn.Conv1d(1, num_subbands, kernel_size, padding=pad, bias=False)
        self.conv_i = nn.Conv1d(1, num_subbands, kernel_size, padding=pad, bias=False)

    def forward(self, x):
        xr, xi = x[:, 0:1, :], x[:, 1:2, :]
        zr = self.conv_r(xr) - self.conv_i(xi)
        zi = self.conv_i(xr) + self.conv_r(xi)
        eps = 1e-6
        mag = torch.sqrt(zr ** 2 + zi ** 2 + eps)
        features = [torch.cat([torch.log1p(mag), zr, zi], dim=1)]
        for l in self.lags:
            zr_s = F.pad(zr, (l, 0))[:, :, :-l]
            zi_s = F.pad(zi, (l, 0))[:, :, :-l]
            dr = zr * zr_s + zi * zi_s
            di = zi * zr_s - zr * zi_s
            mag_d = torch.sqrt(dr ** 2 + di ** 2 + eps)
            features.append(torch.cat([torch.log1p(mag_d), dr, di], dim=1))
        return torch.cat(features, dim=1)


class HybridDSCUnit(nn.Module):
    def __init__(self, channels, kernel_size=5, use_batchnorm=False):
        super().__init__()
        pad = kernel_size // 2
        self.use_bn = use_batchnorm
        self.depthwise1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pointwise1 = nn.Conv1d(channels, channels, 1)
        self.depthwise2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pointwise2 = nn.Conv1d(channels, channels, 1)
        self.relu = nn.ReLU()
        if use_batchnorm:
            self.bn1 = nn.BatchNorm1d(channels)
            self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        out = self.pointwise1(self.depthwise1(x))
        if self.use_bn:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.pointwise2(self.depthwise2(out))
        if self.use_bn:
            out = self.bn2(out)
        return out + x


class HybridDSCStack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, use_batchnorm=False):
        super().__init__()
        self.fuse = nn.Conv1d(in_channels, out_channels, 1)
        self.unit1 = HybridDSCUnit(out_channels, kernel_size, use_batchnorm)
        self.unit2 = HybridDSCUnit(out_channels, kernel_size, use_batchnorm)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(self.unit2(self.unit1(self.fuse(x))))


class HybridGDWConv(nn.Module):
    def __init__(self, channels, time_length):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=time_length, groups=channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x)).squeeze(-1)


class HybridAMC(nn.Module):
    def __init__(self, num_classes=11, num_subbands=8, input_length=128, use_batchnorm=False):
        super().__init__()
        self.use_bn = use_batchnorm
        self.front_end = HybridFrontEnd(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        if use_batchnorm:
            self.front_bn = nn.BatchNorm1d(front_channels)
        self.stem = nn.Conv1d(front_channels, 64, kernel_size=1)
        self.stack1 = HybridDSCStack(64, 32, use_batchnorm=use_batchnorm)
        self.stack2 = HybridDSCStack(32, 32, use_batchnorm=use_batchnorm)
        self.stack3 = HybridDSCStack(32, 32, use_batchnorm=use_batchnorm)
        self.gdwconv = HybridGDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.front_end(x)
        if self.use_bn:
            x = self.front_bn(x)
        x = self.stem(x)
        x = self.stack1(x)
        x = self.stack2(x)
        x = self.stack3(x)
        x = self.gdwconv(x)
        return self.fc(x)


# -----------------------------------------------------------------------------
# Exact backend/frontend architecture from param_lever_final.py
# -----------------------------------------------------------------------------
class LeverFrontEnd(HybridFrontEnd):
    pass


class LeverDSCUnit(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        pad = kernel_size // 2
        self.dw1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels, 1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.dw2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw2 = nn.Conv1d(channels, channels, 1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.pw1(self.dw1(x))))
        out = self.bn2(self.pw2(self.dw2(out)))
        return out + x


class LeverDSCStack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.fuse = nn.Conv1d(in_channels, out_channels, 1)
        self.unit1 = LeverDSCUnit(out_channels, kernel_size)
        self.unit2 = LeverDSCUnit(out_channels, kernel_size)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(self.unit2(self.unit1(self.fuse(x))))


class LeverGDWConv(HybridGDWConv):
    pass


class LeverModel(nn.Module):
    def __init__(self, num_classes=11, num_subbands=8, stem_channels=64, input_length=128):
        super().__init__()
        self.front_end = LeverFrontEnd(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.front_bn = nn.BatchNorm1d(front_channels)
        self.stem = nn.Conv1d(front_channels, stem_channels, kernel_size=1)
        self.stack1 = LeverDSCStack(stem_channels, 32)
        self.stack2 = LeverDSCStack(32, 32)
        self.stack3 = LeverDSCStack(32, 32)
        self.gdwconv = LeverGDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.front_bn(self.front_end(x))
        x = self.stem(x)
        x = self.stack1(x)
        x = self.stack2(x)
        x = self.stack3(x)
        return self.fc(self.gdwconv(x))


# -----------------------------------------------------------------------------
# Exact proposed model from hybrid_model_cbn.py
# -----------------------------------------------------------------------------
class ComplexBatchNorm1d(nn.Module):
    def __init__(self, num_channels, eps=1e-4, momentum=0.1):
        super().__init__()
        C = num_channels
        self.eps = eps
        self.momentum = momentum
        init_val = 1.0 / (2 ** 0.5)
        self.gamma_rr = nn.Parameter(torch.full((C,), init_val))
        self.gamma_ii = nn.Parameter(torch.full((C,), init_val))
        self.gamma_ri = nn.Parameter(torch.zeros(C))
        self.beta_r = nn.Parameter(torch.zeros(C))
        self.beta_i = nn.Parameter(torch.zeros(C))
        self.register_buffer("running_mean_r", torch.zeros(C))
        self.register_buffer("running_mean_i", torch.zeros(C))
        self.register_buffer("running_Vrr", torch.full((C,), init_val))
        self.register_buffer("running_Vii", torch.full((C,), init_val))
        self.register_buffer("running_Vri", torch.zeros(C))

    def forward(self, xr, xi):
        if self.training:
            mu_r = xr.mean(dim=(0, 2))
            mu_i = xi.mean(dim=(0, 2))
            xr_c = xr - mu_r[None, :, None]
            xi_c = xi - mu_i[None, :, None]
            Vrr = (xr_c ** 2).mean(dim=(0, 2)) + self.eps
            Vii = (xi_c ** 2).mean(dim=(0, 2)) + self.eps
            Vri = (xr_c * xi_c).mean(dim=(0, 2))
            with torch.no_grad():
                m = self.momentum
                self.running_mean_r.mul_(1 - m).add_(m * mu_r)
                self.running_mean_i.mul_(1 - m).add_(m * mu_i)
                self.running_Vrr.mul_(1 - m).add_(m * Vrr)
                self.running_Vii.mul_(1 - m).add_(m * Vii)
                self.running_Vri.mul_(1 - m).add_(m * Vri)
        else:
            mu_r, mu_i = self.running_mean_r, self.running_mean_i
            Vrr, Vii, Vri = self.running_Vrr, self.running_Vii, self.running_Vri
            xr_c = xr - mu_r[None, :, None]
            xi_c = xi - mu_i[None, :, None]

        tau = Vrr + Vii
        delta = Vrr * Vii - Vri ** 2
        s = torch.sqrt(delta)
        t = torch.sqrt(tau + 2 * s)
        inv_st = 1.0 / (s * t)
        Wrr = ((Vii + s) * inv_st)[None, :, None]
        Wii = ((Vrr + s) * inv_st)[None, :, None]
        Wri = (-Vri * inv_st)[None, :, None]
        xr_n = Wrr * xr_c + Wri * xi_c
        xi_n = Wri * xr_c + Wii * xi_c
        g_rr = self.gamma_rr[None, :, None]
        g_ii = self.gamma_ii[None, :, None]
        g_ri = self.gamma_ri[None, :, None]
        b_r = self.beta_r[None, :, None]
        b_i = self.beta_i[None, :, None]
        return (
            g_rr * xr_n + g_ri * xi_n + b_r,
            g_ri * xr_n + g_ii * xi_n + b_i,
        )


class ComplexSubbandCBN(nn.Module):
    def __init__(self, num_subbands=8, kernel_size=15, lags=(1, 2, 4, 8)):
        super().__init__()
        self.lags = lags
        pad = kernel_size // 2
        self.conv_r = nn.Conv1d(1, num_subbands, kernel_size, padding=pad, bias=False)
        self.conv_i = nn.Conv1d(1, num_subbands, kernel_size, padding=pad, bias=False)
        self.complex_bn = ComplexBatchNorm1d(num_subbands)

    def forward(self, x):
        xr, xi = x[:, 0:1, :], x[:, 1:2, :]
        zr = self.conv_r(xr) - self.conv_i(xi)
        zi = self.conv_i(xr) + self.conv_r(xi)
        zr, zi = self.complex_bn(zr, zi)
        eps = 1e-6
        mag = torch.sqrt(zr ** 2 + zi ** 2 + eps)
        feats = [torch.cat([torch.log1p(mag), zr, zi], dim=1)]
        for l in self.lags:
            zr_s = F.pad(zr, (l, 0))[:, :, :-l]
            zi_s = F.pad(zi, (l, 0))[:, :, :-l]
            dr = zr * zr_s + zi * zi_s
            di = zi * zr_s - zr * zi_s
            mag_d = torch.sqrt(dr ** 2 + di ** 2 + eps)
            feats.append(torch.cat([torch.log1p(mag_d), dr, di], dim=1))
        return torch.cat(feats, dim=1)


class RoLADSCUnit(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        pad = kernel_size // 2
        self.dw1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels, 1)
        self.dw2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw2 = nn.Conv1d(channels, channels, 1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.pw1(self.dw1(x))))
        out = self.bn2(self.pw2(self.dw2(out)))
        return out + x


class RoLADSCStack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.fuse = nn.Conv1d(in_channels, out_channels, 1)
        self.unit1 = RoLADSCUnit(out_channels, kernel_size)
        self.unit2 = RoLADSCUnit(out_channels, kernel_size)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(self.unit2(self.unit1(self.fuse(x))))


class RoLA(nn.Module):
    def __init__(self, num_classes=11, num_subbands=8, stem_channels=32, input_length=128):
        super().__init__()
        self.front_end = ComplexSubbandCBN(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.stem = nn.Conv1d(front_channels, stem_channels, 1)
        self.stack1 = RoLADSCStack(stem_channels, 32)
        self.stack2 = RoLADSCStack(32, 32)
        self.stack3 = RoLADSCStack(32, 32)
        self.gdwconv = HybridGDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.front_end(x)
        x = self.stem(x)
        x = self.stack1(x)
        x = self.stack2(x)
        x = self.stack3(x)
        return self.fc(self.gdwconv(x))


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
if not exists(DATA_SPLIT):
    raise FileNotFoundError(f"Missing required file: {DATA_SPLIT}")

split = torch.load(DATA_SPLIT, weights_only=False)
X_test = split["X_test"].float()
y_test = split["y_test"].long()
snr_test = np.asarray(split["snr_test"])
mods = split["mods"]

TEST_LOADER = DataLoader(TensorDataset(X_test, y_test), batch_size=256, shuffle=False)

shifted = None
if exists(SHIFTED_SETS):
    shifted = torch.load(SHIFTED_SETS, weights_only=False)


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def load_model(model, key):
    state = ckpt_state(key)
    if state is None:
        print(f"  [SKIP] {CKPT[key]} not found.")
        return None
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        print(f"  [SKIP] {CKPT[key]} incompatible with requested architecture")
        print(f"         {exc}")
        return None
    return model.to(device).eval()


def get_logits(model, x):
    out = model(x)
    if isinstance(out, tuple):
        return out[-1]
    return out


def evaluate(model):
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in TEST_LOADER:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = get_logits(model, xb).argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return 100.0 * correct / total


def evaluate_band(model, lo=-12, hi=-6):
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(len(X_test)):
            s = int(snr_test[i])
            if not (lo <= s <= hi):
                continue
            x = X_test[i].unsqueeze(0).to(device)
            pred = get_logits(model, x).argmax(1).item()
            y = int(y_test[i])
            total += 1
            correct += int(pred == y)
    return 100.0 * correct / total if total else float("nan")


def evaluate_snr_points(model, points):
    out = {}
    with torch.no_grad():
        for target in points:
            correct = 0
            total = 0
            for i in range(len(X_test)):
                if int(snr_test[i]) != target:
                    continue
                pred = get_logits(model, X_test[i].unsqueeze(0).to(device)).argmax(1).item()
                total += 1
                correct += int(pred == int(y_test[i]))
            out[target] = 100.0 * correct / total if total else float("nan")
    return out


def benchmark_latency(model, dev, warmup=20, runs=100):
    model = model.to(dev).eval()
    x = torch.randn(1, 2, 128, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = get_logits(model, x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = get_logits(model, x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / runs


# -----------------------------------------------------------------------------
# TABLE 2: RoLA blueprint
# -----------------------------------------------------------------------------
print("=" * 70)
print("TABLE 2: RoLA-Net architecture blueprint")
print("=" * 70)
rola = load_model(RoLA(num_classes=len(mods), num_subbands=8, stem_channels=32), "rola")
if rola is not None:
    shapes = {}
    handles = []
    for name, child in rola.named_children():
        def make_hook(n):
            def hook(_m, _i, out):
                shapes[n] = tuple(out[0].shape) if isinstance(out, tuple) else tuple(out.shape)
            return hook
        handles.append(child.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        _ = rola(torch.randn(1, 2, 128, device=device))
    for h in handles:
        h.remove()
    print(f"{'Layer':<15}{'Output Shape':<22}{'Params':>12}")
    total = 0
    for name, child in rola.named_children():
        p = param_count(child)
        total += p
        print(f"{name:<15}{str(shapes.get(name, '-')):<22}{p:>12,}")
    print(f"{'TOTAL':<15}{'':<22}{total:>12,}")
print()

# -----------------------------------------------------------------------------
# TABLE 3: width/configuration study
# -----------------------------------------------------------------------------
print("=" * 70)
print("TABLE 3: Width configuration study")
print("=" * 70)
print(f"{'Config':<38}{'Params':>10}{'TestAcc':>12}{'BandAcc':>12}")

configs = [
    ("8 subbands / 64 stem (original)", "orig_aug_bn", lambda: HybridAMC(num_classes=len(mods), num_subbands=8, input_length=128, use_batchnorm=True)),
    ("8 subbands / 32 stem (backend-cut)", "backend_cut", lambda: LeverModel(num_classes=len(mods), num_subbands=8, stem_channels=32, input_length=128)),
    ("4 subbands / 64 stem (frontend-cut)", "frontend_cut", lambda: LeverModel(num_classes=len(mods), num_subbands=4, stem_channels=64, input_length=128)),
    ("4 subbands / 32 stem (reduced)", "reduced_aug_bn", lambda: HybridAMC(num_classes=len(mods), num_subbands=4, input_length=128, use_batchnorm=True)),
]

for name, key, factory in configs:
    state = ckpt_state(key)
    if state is None:
        print(f"{name:<38}SKIP (checkpoint missing)")
        continue
    model = load_model(factory(), key)
    if model is None:
        continue
    p = param_count(model)
    print(f"{name:<38}{p:>10,}{evaluate(model):>11.2f}%{evaluate_band(model):>11.2f}%")
print()

# -----------------------------------------------------------------------------
# TABLE 4: latency
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# TABLE 4: latency
# -----------------------------------------------------------------------------
print("=" * 70)
print("TABLE 4: Parameter + CPU/GPU latency benchmark")
print("=" * 70)

print(
    f"{'Model':<25}"
    f"{'Params':>12}"
    f"{'CPU ms':>12}"
    f"{'GPU ms':>12}"
)

bench = [
    (
        "RoLA-Net (ours)",
        RoLA(
            num_classes=len(mods),
            num_subbands=8,
            stem_channels=32
        ),
        "rola",
    ),
    (
        "backend_cut_full",
        LeverModel(
            num_classes=len(mods),
            num_subbands=8,
            stem_channels=32
        ),
        "backend_cut",
    ),
]

# Add ULCNN
if exists("ulcnn_model.py") and exists(CKPT["ulcnn"]):
    try:
        from ulcnn_model import ULCNN

        bench.append(
            (
                "ULCNN",
                ULCNN(
                    num_classes=len(mods),
                    n_neuron=16,
                    n_mobileunit=6,
                    kernel_size=5,
                ),
                "ulcnn",
            )
        )

    except Exception as exc:
        print(f"  [SKIP] ULCNN import failed: {exc}")


# Add CSPMNet
if exists("CSPMNet.py") and exists(CKPT["cspmnet"]):
    try:
        from CSPMNet import CSPMNet

        bench.append(
            (
                "CSPMNet",
                CSPMNet(
                    input_dim=[2, 128],
                    output_dim=len(mods),
                ),
                "cspmnet",
            )
        )

    except Exception as exc:
        print(f"  [SKIP] CSPMNet import failed: {exc}")


for name, model, key in bench:

    if not exists(CKPT[key]):
        print(f"  [SKIP] {CKPT[key]} not found.")
        continue

    model = load_model(
        model,
        key
    )

    if model is None:
        continue

    cpu_ms = benchmark_latency(
        model,
        torch.device("cpu")
    )

    gpu_ms = (
        benchmark_latency(
            model,
            torch.device("cuda")
        )
        if torch.cuda.is_available()
        else float("nan")
    )

    print(
        f"{name:<25}"
        f"{param_count(model):>12,}"
        f"{cpu_ms:>11.3f}"
        f"{gpu_ms:>11.3f}"
    )

print(
    "Note: Raspberry Pi/edge latency is not present "
    "in the supplied project.\n"
)

# -----------------------------------------------------------------------------
# TABLE 6: original 8-subband ablation matrix
# -----------------------------------------------------------------------------
print("=" * 70)
print("TABLE 6: 8-subband augmentation/BatchNorm ablation")
print("=" * 70)
print(f"{'Config':<28}{'Params':>10}{'TestAcc':>12}")
abl = [
    ("plain", "orig_plain", False),
    ("aug_only", "orig_aug_only", False),
    ("bn_only", "orig_bn_only", True),
    ("aug_and_bn", "orig_aug_bn", True),
]
for name, key, use_bn in abl:
    model = load_model(HybridAMC(num_classes=len(mods), num_subbands=8, input_length=128, use_batchnorm=use_bn), key)
    if model is None:
        continue
    print(f"{name:<28}{param_count(model):>10,}{evaluate(model):>11.2f}%")
print()

# -----------------------------------------------------------------------------
# TABLE 7: domain shift
# -----------------------------------------------------------------------------
if shifted is not None and "conditions" in shifted:
    print("=" * 70)
    print("TABLE 7: Domain-shift robustness")
    print("=" * 70)
    conditions = shifted["conditions"]
    models = [
        ("CSPMNet", "cspmnet"),
        ("ULCNN", "ulcnn"),
        ("RoLA-Net (ours)", "rola"),
    ]

    baseline_models = {}
    if exists("CSPMNet.py"):
        try:
            from CSPMNet import CSPMNet
            baseline_models["cspmnet"] = CSPMNet(input_dim=[2, 128], output_dim=len(mods))
        except Exception as exc:
            print(f"  [SKIP] CSPMNet import failed: {exc}")
    if exists("ulcnn_model.py"):
        try:
            from ulcnn_model import ULCNN
            baseline_models["ulcnn"] = ULCNN(num_classes=len(mods), n_neuron=16, n_mobileunit=6, kernel_size=5)
        except Exception as exc:
            print(f"  [SKIP] ULCNN import failed: {exc}")
    baseline_models["rola"] = RoLA(num_classes=len(mods), num_subbands=8, stem_channels=32)

    print(f"{'Model':<24}" + "".join(f"{c:>14}" for c in conditions.keys()))
    for name, key in models:
        model = baseline_models.get(key)
        if model is None or not exists(CKPT[key]):
            continue
        model = load_model(model, key)
        if model is None:
            continue

        vals = []
        for X in conditions.values():
            loader = DataLoader(TensorDataset(X, y_test), batch_size=256, shuffle=False)
            correct = total = 0
            with torch.no_grad():
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    pred = get_logits(model, xb).argmax(1)
                    correct += (pred == yb).sum().item()
                    total += yb.size(0)
            vals.append(100.0 * correct / total)

        print(f"{name:<24}" + "".join(f"{v:>13.2f}%" for v in vals))
    print()
else:
    print("TABLE 7 skipped: shifted_test_sets.pt not found.\n")

# -----------------------------------------------------------------------------
# TABLE 8: representative SNR points
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# TABLE 8: representative SNR points
# -----------------------------------------------------------------------------
print("=" * 70)
print("TABLE 8: SNR crossover matrix")
print("=" * 70)

points = [
    -20,
    -12,
    -6,
    0,
    6,
    12,
    18,
]

print(
    f"{'Model':<24}"
    + "".join(
        f"{s:>10}dB"
        for s in points
    )
)


# -------------------------------------------------------------
# Build the same baseline models used in Table 7
# -------------------------------------------------------------

snr_models = []

# RoLA-Net
rola_model = load_model(
    RoLA(
        num_classes=len(mods),
        num_subbands=8,
        stem_channels=32,
    ),
    "rola",
)

if rola_model is not None:
    snr_models.append(
        (
            "RoLA-Net (ours)",
            rola_model,
        )
    )


# Backend-cut
backend_model = load_model(
    LeverModel(
        num_classes=len(mods),
        num_subbands=8,
        stem_channels=32,
    ),
    "backend_cut",
)

if backend_model is not None:
    snr_models.append(
        (
            "backend_cut_full",
            backend_model,
        )
    )


# ULCNN
if exists("ulcnn_model.py") and exists(CKPT["ulcnn"]):

    try:
        from ulcnn_model import ULCNN

        ulcnn_model = load_model(
            ULCNN(
                num_classes=len(mods),
                n_neuron=16,
                n_mobileunit=6,
                kernel_size=5,
            ),
            "ulcnn",
        )

        if ulcnn_model is not None:
            snr_models.append(
                (
                    "ULCNN",
                    ulcnn_model,
                )
            )

    except Exception as exc:
        print(
            f"  [SKIP] ULCNN import failed: {exc}"
        )


# CSPMNet
if exists("CSPMNet.py") and exists(CKPT["cspmnet"]):

    try:
        from CSPMNet import CSPMNet

        cspmnet_model = load_model(
            CSPMNet(
                input_dim=[2, 128],
                output_dim=len(mods),
            ),
            "cspmnet",
        )

        if cspmnet_model is not None:
            snr_models.append(
                (
                    "CSPMNet",
                    cspmnet_model,
                )
            )

    except Exception as exc:
        print(
            f"  [SKIP] CSPMNet import failed: {exc}"
        )


# -------------------------------------------------------------
# Evaluate
# -------------------------------------------------------------

for name, model in snr_models:

    vals = evaluate_snr_points(
        model,
        points
    )

    print(
        f"{name:<24}"
        + "".join(
            f"{vals[s]:>9.2f}%"
            for s in points
        )
    )

print()

# -----------------------------------------------------------------------------
# TABLE 8b: 2016.10B zero-shot test (if present)
# -----------------------------------------------------------------------------
if exists(DATA_10B):
    print("=" * 70)
    print("CROSS-DATASET: RadioML2016.10B")
    print("=" * 70)
    print("Evaluating shared-class 10B test set when the raw file is present.\n")

    with open(DATA_10B, "rb") as f:
        data_10b = pickle.load(f, encoding="latin1")

    mod_to_idx = {m: i for i, m in enumerate(mods)}
    X_list, y_list, snr_list = [], [], []
    for (mod, snr), signals in data_10b.items():
        if mod not in mod_to_idx:
            continue
        for sig in signals:
            sig_arr = np.asarray(sig, dtype=np.float32)
            if sig_arr.shape == (128, 2):
                sig_arr = sig_arr.T
            X_list.append(sig_arr)
            y_list.append(mod_to_idx[mod])
            snr_list.append(snr)

    X10 = torch.tensor(np.asarray(X_list), dtype=torch.float32)
    y10 = torch.tensor(y_list, dtype=torch.long)
    _snr10 = np.asarray(snr_list)

    shared_loader = DataLoader(TensorDataset(X10, y10), batch_size=256, shuffle=False)
    amssb_idx = mod_to_idx.get("AM-SSB")

    def eval_10b(model, restrict=False):
        correct = total = 0
        with torch.no_grad():
            for xb, yb in shared_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = get_logits(model, xb)
                if restrict and amssb_idx is not None:
                    logits = logits.clone()
                    logits[:, amssb_idx] = float("-inf")
                pred = logits.argmax(1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        return 100.0 * correct / total

    for name, model in [
        ("RoLA-Net (ours)", load_model(RoLA(num_classes=len(mods), num_subbands=8, stem_channels=32), "rola")),
    ]:
        if model is None:
            continue
        print(f"{name}: unrestricted={eval_10b(model, False):.2f}%  restricted={eval_10b(model, True):.2f}%")
else:
    print("CROSS-DATASET 2016.10B skipped: RML2016.10b.dat not found.\n")

print("=" * 70)
print("DONE")
print("=" * 70)