"""
Discovers every number needed for the paper's tables directly from your
trained checkpoints and real data -- nothing hand-typed. Any checkpoint
that isn't found is skipped with a clear message, never guessed.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# =====================================================================
# CHECKPOINT PATHS -- edit these to match your actual filenames
# =====================================================================
CKPT = {
    "original_8_64":   "ablation_narrowband_aug_and_bn.pt",
    "backend_cut_8_32": "lever_final_backend_cut_full.pt",
    "frontend_cut_4_64": "lever_final_frontend_cut_full.pt",
    "reduced_4_32":     "ablation_narrowband_reduced_aug_and_bn.pt",
    "plain_8_64":       "ablation_narrowband_plain.pt",
    "aug_only_8_64":    "ablation_narrowband_aug_only.pt",
    "bn_only_8_64":     "ablation_narrowband_bn_only.pt",
    "rola_net":         "hybrid_cbn_final.pt",
    "ulcnn":            "ulcnn_faithful_best.pt",
    "cspmnet":          "cspmnet_faithful_best.pt",
}
DATA_SPLIT = "amc_data_split.pt"
SHIFTED_SETS = "shifted_test_sets.pt"  # optional -- skip Rician/CFO columns if missing


def exists(path):
    ok = os.path.isfile(path)
    if not ok:
        print(f"  [SKIP] {path} not found.")
    return ok


# =====================================================================
# MODEL DEFINITIONS -- one class per checkpoint family, matching
# exactly what trained each one, so state_dict loading is guaranteed
# correct (a mismatch here would silently produce wrong numbers).
# =====================================================================

class ComplexSubbandPhaseMotion(nn.Module):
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
        feats = [torch.cat([torch.log1p(mag), zr, zi], dim=1)]
        for l in self.lags:
            zr_s = F.pad(zr, (l, 0))[:, :, :-l]
            zi_s = F.pad(zi, (l, 0))[:, :, :-l]
            dr = zr * zr_s + zi * zi_s
            di = zi * zr_s - zr * zi_s
            mag_d = torch.sqrt(dr ** 2 + di ** 2 + eps)
            feats.append(torch.cat([torch.log1p(mag_d), dr, di], dim=1))
        return torch.cat(feats, dim=1)


class DSCResidualUnit(nn.Module):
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


class DSCResidualStack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.fuse = nn.Conv1d(in_channels, out_channels, 1)
        self.unit1 = DSCResidualUnit(out_channels, kernel_size)
        self.unit2 = DSCResidualUnit(out_channels, kernel_size)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(self.unit2(self.unit1(self.fuse(x))))


class GDWConv(nn.Module):
    def __init__(self, channels, time_length):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=time_length, groups=channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x)).squeeze(-1)


class HybridAMCNet_PlainBN(nn.Module):
    """Matches param_lever_final.py -- always-on real BatchNorm, no toggle."""
    def __init__(self, num_classes=11, num_subbands=8, stem_channels=64, input_length=128):
        super().__init__()
        self.front_end = ComplexSubbandPhaseMotion(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.front_bn = nn.BatchNorm1d(front_channels)
        self.stem = nn.Conv1d(front_channels, stem_channels, kernel_size=1)
        self.stack1 = DSCResidualStack(stem_channels, 32)
        self.stack2 = DSCResidualStack(32, 32)
        self.stack3 = DSCResidualStack(32, 32)
        self.gdwconv = GDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.front_bn(self.front_end(x))
        x = self.stack3(self.stack2(self.stack1(self.stem(x))))
        return self.fc(self.gdwconv(x))


class DSCResidualUnitToggle(nn.Module):
    """Matches ablation_narrowband.py -- BN existence controlled by use_batchnorm."""
    def __init__(self, channels, kernel_size=5, use_batchnorm=True):
        super().__init__()
        pad = kernel_size // 2
        self.use_bn = use_batchnorm
        self.dw1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels, 1)
        self.dw2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw2 = nn.Conv1d(channels, channels, 1)
        self.relu = nn.ReLU()
        if use_batchnorm:
            self.bn1 = nn.BatchNorm1d(channels)
            self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        out = self.pw1(self.dw1(x))
        if self.use_bn:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.pw2(self.dw2(out))
        if self.use_bn:
            out = self.bn2(out)
        return out + x


class DSCResidualStackToggle(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, use_batchnorm=True):
        super().__init__()
        self.fuse = nn.Conv1d(in_channels, out_channels, 1)
        self.unit1 = DSCResidualUnitToggle(out_channels, kernel_size, use_batchnorm)
        self.unit2 = DSCResidualUnitToggle(out_channels, kernel_size, use_batchnorm)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(self.unit2(self.unit1(self.fuse(x))))


class HybridAMCNet_Toggle(nn.Module):
    """Matches ablation_narrowband.py / ablation_study.py exactly."""
    def __init__(self, num_classes=11, num_subbands=8, input_length=128, use_batchnorm=True):
        super().__init__()
        self.front_end = ComplexSubbandPhaseMotion(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.stem = nn.Conv1d(front_channels, 64, kernel_size=1)
        self.stack1 = DSCResidualStackToggle(64, 32, use_batchnorm=use_batchnorm)
        self.stack2 = DSCResidualStackToggle(32, 32, use_batchnorm=use_batchnorm)
        self.stack3 = DSCResidualStackToggle(32, 32, use_batchnorm=use_batchnorm)
        self.gdwconv = GDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.stem(self.front_end(x))
        x = self.stack3(self.stack2(self.stack1(x)))
        return self.fc(self.gdwconv(x))


class HybridAMCNet_Toggle_Reduced(HybridAMCNet_Toggle):
    """Same as above but stem width follows num_subbands*15 -> 32 (the
    reduced config's stem), not the fixed 64 used in the 8-subband family."""
    def __init__(self, num_classes=11, num_subbands=4, input_length=128, use_batchnorm=True):
        nn.Module.__init__(self)
        self.front_end = ComplexSubbandPhaseMotion(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.stem = nn.Conv1d(front_channels, 32, kernel_size=1)
        self.stack1 = DSCResidualStackToggle(32, 32, use_batchnorm=use_batchnorm)
        self.stack2 = DSCResidualStackToggle(32, 32, use_batchnorm=use_batchnorm)
        self.stack3 = DSCResidualStackToggle(32, 32, use_batchnorm=use_batchnorm)
        self.gdwconv = GDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)


class ComplexBatchNorm1d(nn.Module):
    def __init__(self, num_channels, eps=1e-4, momentum=0.1):
        super().__init__()
        C = num_channels
        self.eps, self.momentum = eps, momentum
        init_val = 1.0 / (2 ** 0.5)
        self.gamma_rr = nn.Parameter(torch.full((C,), init_val))
        self.gamma_ii = nn.Parameter(torch.full((C,), init_val))
        self.gamma_ri = nn.Parameter(torch.zeros(C))
        self.beta_r = nn.Parameter(torch.zeros(C))
        self.beta_i = nn.Parameter(torch.zeros(C))
        self.register_buffer('running_mean_r', torch.zeros(C))
        self.register_buffer('running_mean_i', torch.zeros(C))
        self.register_buffer('running_Vrr', torch.full((C,), init_val))
        self.register_buffer('running_Vii', torch.full((C,), init_val))
        self.register_buffer('running_Vri', torch.zeros(C))

    def forward(self, xr, xi):
        mu_r, mu_i = self.running_mean_r, self.running_mean_i
        Vrr, Vii, Vri = self.running_Vrr, self.running_Vii, self.running_Vri
        if self.training:
            mu_r = xr.mean(dim=(0, 2)); mu_i = xi.mean(dim=(0, 2))
            xr_c = xr - mu_r[None, :, None]; xi_c = xi - mu_i[None, :, None]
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
            xr_c = xr - mu_r[None, :, None]; xi_c = xi - mu_i[None, :, None]
        tau = Vrr + Vii; delta = Vrr * Vii - Vri ** 2
        s = torch.sqrt(delta); t = torch.sqrt(tau + 2 * s); inv_st = 1.0 / (s * t)
        Wrr = ((Vii + s) * inv_st)[None, :, None]
        Wii = ((Vrr + s) * inv_st)[None, :, None]
        Wri = (-Vri * inv_st)[None, :, None]
        xr_n = Wrr * xr_c + Wri * xi_c
        xi_n = Wri * xr_c + Wii * xi_c
        g_rr, g_ii, g_ri = self.gamma_rr[None,:,None], self.gamma_ii[None,:,None], self.gamma_ri[None,:,None]
        b_r, b_i = self.beta_r[None,:,None], self.beta_i[None,:,None]
        return g_rr*xr_n + g_ri*xi_n + b_r, g_ri*xr_n + g_ii*xi_n + b_i


class ComplexSubbandPhaseMotion_CBN(nn.Module):
    """Matches hybrid_model_cbn.py -- ComplexBN applied to zr/zi directly."""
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


class RoLANet(nn.Module):
    """Matches hybrid_model_cbn.py exactly. This is RoLA-Net."""
    def __init__(self, num_classes=11, num_subbands=8, stem_channels=32, input_length=128):
        super().__init__()
        self.front_end = ComplexSubbandPhaseMotion_CBN(num_subbands=num_subbands)
        front_channels = 15 * num_subbands
        self.stem = nn.Conv1d(front_channels, stem_channels, kernel_size=1)
        self.stack1 = DSCResidualStack(stem_channels, 32)
        self.stack2 = DSCResidualStack(32, 32)
        self.stack3 = DSCResidualStack(32, 32)
        self.gdwconv = GDWConv(32, input_length // 8)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.front_end(x)
        x = self.stem(x)
        x = self.stack3(self.stack2(self.stack1(x)))
        return self.fc(self.gdwconv(x))


# =====================================================================
# DATA
# =====================================================================
split = torch.load(DATA_SPLIT, weights_only=False)
X_test, y_test, snr_test = split['X_test'], split['y_test'], split['snr_test']
mods = split['mods']
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=256, shuffle=False)

shifted = None
if exists(SHIFTED_SETS):
    shifted = torch.load(SHIFTED_SETS, weights_only=False)


def evaluate(model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            correct += (model(Xb).argmax(1) == yb).sum().item()
            total += yb.size(0)
    return 100 * correct / total


def evaluate_band(model, lo=-12, hi=-6):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(len(X_test)):
            snr = int(snr_test[i])
            if not (lo <= snr <= hi):
                continue
            x = X_test[i].unsqueeze(0).to(device)
            pred = model(x).argmax(1).item()
            total += 1
            if pred == y_test[i].item():
                correct += 1
    return 100 * correct / total if total else float('nan')


def evaluate_snr_points(model, points):
    model.eval()
    out = {}
    with torch.no_grad():
        for snr_target in points:
            correct, total = 0, 0
            for i in range(len(X_test)):
                if int(snr_test[i]) != snr_target:
                    continue
                x = X_test[i].unsqueeze(0).to(device)
                pred = model(x).argmax(1).item()
                total += 1
                if pred == y_test[i].item():
                    correct += 1
            out[snr_target] = 100 * correct / total if total else float('nan')
    return out


def evaluate_condition(model, X):
    model.eval()
    loader = DataLoader(TensorDataset(X, y_test), batch_size=256, shuffle=False)
    correct, total = 0, 0
    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            correct += (model(Xb).argmax(1) == yb).sum().item()
            total += yb.size(0)
    return 100 * correct / total


def load_model(cls, ckpt_key, **kwargs):
    path = CKPT[ckpt_key]
    if not exists(path):
        return None
    model = cls(**kwargs).to(device)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


# =====================================================================
# TABLE 2 -- Architecture blueprint, discovered via forward hooks
# =====================================================================
print("=" * 70)
print("TABLE 2: RoLA-Net architecture blueprint (discovered)")
print("=" * 70)

rola = load_model(RoLANet, "rola_net", num_classes=len(mods), num_subbands=8, stem_channels=32)
if rola is not None:
    shapes = {}
    def make_hook(name):
        def hook(module, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            shapes[name] = tuple(o.shape)
        return hook
    handles = [child.register_forward_hook(make_hook(name))
               for name, child in rola.named_children()]
    with torch.no_grad():
        rola(torch.randn(1, 2, 128).to(device))
    for h in handles:
        h.remove()

    print(f"{'Layer':<15}{'Output Shape':<20}{'Params':>10}")
    total = 0
    for name, child in rola.named_children():
        p = sum(x.numel() for x in child.parameters())
        total += p
        print(f"{name:<15}{str(shapes.get(name,'-')):<20}{p:>10,}")
    print(f"{'TOTAL':<15}{'':<20}{total:>10,}")
print()


# =====================================================================
# TABLE 3 -- Real 2x2 width/stem Pareto grid
# =====================================================================
print("=" * 70)
print("TABLE 3: Width configuration study (real 2x2 grid)")
print("=" * 70)

configs_t3 = [
    ("8 subbands / 64 stem (original)", HybridAMCNet_Toggle, "original_8_64",
     dict(num_classes=len(mods), num_subbands=8, use_batchnorm=True)),
    ("8 subbands / 32 stem (backend-cut)", HybridAMCNet_PlainBN, "backend_cut_8_32",
     dict(num_classes=len(mods), num_subbands=8, stem_channels=32)),
    ("4 subbands / 64 stem (frontend-cut)", HybridAMCNet_PlainBN, "frontend_cut_4_64",
     dict(num_classes=len(mods), num_subbands=4, stem_channels=64)),
    ("4 subbands / 32 stem (reduced)", HybridAMCNet_Toggle_Reduced, "reduced_4_32",
     dict(num_classes=len(mods), num_subbands=4, use_batchnorm=True)),
]

print(f"{'Config':<38}{'Params':>9}{'TestAcc':>10}{'Band Acc':>10}")
for name, cls, key, kwargs in configs_t3:
    m = load_model(cls, key, **kwargs)
    if m is None:
        continue
    p = sum(x.numel() for x in m.parameters())
    acc = evaluate(m)
    band = evaluate_band(m)
    print(f"{name:<38}{p:>9,}{acc:>9.2f}%{band:>9.2f}%")
print()


# =====================================================================
# TABLE 4 -- Real CPU + GPU latency benchmarking (no edge/Pi)
# =====================================================================
print("=" * 70)
print("TABLE 4: Parameter, latency benchmarking (CPU + GPU only)")
print("=" * 70)


def benchmark_latency(model, device_name, n_warmup=20, n_runs=100):
    dev = torch.device(device_name)
    model = model.to(dev)
    model.eval()
    x = torch.randn(1, 2, 128).to(dev)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        if device_name == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        if device_name == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return 1000 * elapsed / n_runs  # ms per single-sample inference


bench_models = []
m = load_model(RoLANet, "rola_net", num_classes=len(mods), num_subbands=8, stem_channels=32)
if m is not None: bench_models.append(("RoLA-Net (ours)", m))
m = load_model(HybridAMCNet_PlainBN, "backend_cut_8_32", num_classes=len(mods), num_subbands=8, stem_channels=32)
if m is not None: bench_models.append(("backend_cut_full", m))

print(f"{'Model':<20}{'Params':>9}{'CPU (ms)':>12}{'GPU (ms)':>12}")
for name, m in bench_models:
    p = sum(x.numel() for x in m.parameters())
    cpu_ms = benchmark_latency(m, "cpu")
    gpu_ms = benchmark_latency(m, "cuda") if torch.cuda.is_available() else float('nan')
    print(f"{name:<20}{p:>9,}{cpu_ms:>11.3f}{gpu_ms:>11.3f}")
print("Note: add ULCNN/CSPMNet to bench_models above once their class")
print("      definitions are pasted in (kept out here to avoid guessing")
print("      their exact constructor signature).")
print()


# =====================================================================
# TABLE 6 -- Full augmentation/BN regularization matrix (8 real rows)
# =====================================================================
print("=" * 70)
print("TABLE 6: Augmentation/BatchNorm ablation (discovered)")
print("=" * 70)

configs_t6 = [
    ("8-subband / plain",     HybridAMCNet_Toggle, "plain_8_64",
     dict(num_classes=len(mods), num_subbands=8, use_batchnorm=False)),
    ("8-subband / aug_only",  HybridAMCNet_Toggle, "aug_only_8_64",
     dict(num_classes=len(mods), num_subbands=8, use_batchnorm=False)),
    ("8-subband / bn_only",   HybridAMCNet_Toggle, "bn_only_8_64",
     dict(num_classes=len(mods), num_subbands=8, use_batchnorm=True)),
    ("8-subband / aug_and_bn", HybridAMCNet_Toggle, "original_8_64",
     dict(num_classes=len(mods), num_subbands=8, use_batchnorm=True)),
]

print(f"{'Config':<26}{'Params':>9}{'TestAcc':>10}")
for name, cls, key, kwargs in configs_t6:
    m = load_model(cls, key, **kwargs)
    if m is None:
        continue
    p = sum(x.numel() for x in m.parameters())
    acc = evaluate(m)
    print(f"{name:<26}{p:>9,}{acc:>9.2f}%")
print()


# =====================================================================
# TABLE 7 -- Domain-shift robustness (needs shifted_test_sets.pt)
# =====================================================================
if shifted is not None:
    print("=" * 70)
    print("TABLE 7: Domain-shift robustness (discovered)")
    print("=" * 70)
    conditions = shifted["conditions"]

    models_t7 = []
    m = load_model(RoLANet, "rola_net", num_classes=len(mods), num_subbands=8, stem_channels=32)
    if m is not None: models_t7.append(("RoLA-Net (ours)", m))
    # Add ULCNN / CSPMNet here once their class defs are pasted in.

    print(f"{'Model':<20}" + "".join(f"{c:>12}" for c in conditions.keys()))
    for name, m in models_t7:
        row = "".join(f"{evaluate_condition(m, X):>11.2f}%" for X in conditions.values())
        print(f"{name:<20}{row}")
    print()
else:
    print("TABLE 7 skipped: shifted_test_sets.pt not found.\n")


# =====================================================================
# TABLE 8 -- SNR crossover matrix at specific points
# =====================================================================
print("=" * 70)
print("TABLE 8: SNR crossover matrix (discovered)")
print("=" * 70)

snr_points = [-20, -12, -6, 0, 6, 12, 18]
models_t8 = []
m = load_model(RoLANet, "rola_net", num_classes=len(mods), num_subbands=8, stem_channels=32)
if m is not None: models_t8.append(("RoLA-Net (ours)", m))
m = load_model(HybridAMCNet_PlainBN, "backend_cut_8_32", num_classes=len(mods), num_subbands=8, stem_channels=32)
if m is not None: models_t8.append(("backend_cut_full", m))

print(f"{'Model':<20}" + "".join(f"{s:>8}dB" for s in snr_points))
for name, m in models_t8:
    accs = evaluate_snr_points(m, snr_points)
    row = "".join(f"{accs[s]:>9.2f}%" for s in snr_points)
    print(f"{name:<20}{row}")