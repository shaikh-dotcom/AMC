"""
multiseed_eval.py
==================
Multi-seed training + evaluation harness for the RoLA-Net paper's §3.1
hardening item.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

try:
    from scipy import stats as scipy_stats
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def _import_project_models(model_keys):
    """Only import the .py files actually needed for the requested models,
    so e.g. `--models rolanet cspmnet` doesn't require ulcnn_model.py /
    lwamcnet_model.py to be present."""
    global CSPMNet, ULCNN, LWAMCNet, HybridAMCNet
    if "cspmnet" in model_keys:
        from CSPMNet import CSPMNet as _CSPMNet
        CSPMNet = _CSPMNet
    if "ulcnn" in model_keys:
        from ulcnn_model import ULCNN as _ULCNN
        ULCNN = _ULCNN
    if "lwamcnet" in model_keys:
        from lwamcnet_model import LWAMCNet as _LWAMCNet
        LWAMCNet = _LWAMCNet
    if "rolanet" in model_keys:
        from hybrid_model_cbn import HybridAMCNet as _HybridAMCNet
        HybridAMCNet = _HybridAMCNet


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


class _DepthwiseSeparableConv1d(nn.Module):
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
        x = self.depthwise(x)
        return self.pointwise(x)


class SCNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()
        self.k1 = 16
        self.conv1 = nn.Conv1d(2, 128, kernel_size=self.k1, padding=0)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout)
        self.sepconv = _DepthwiseSeparableConv1d(128, 64, kernel_size=8)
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
        x = x.flatten(1)
        return self.fc(x)


def _build_configs():
    return {
        "rolanet": dict(
            display_name="RoLA-Net (HybridAMCNet + ComplexBN)",
            build=lambda nc, T: HybridAMCNet(num_classes=nc, num_subbands=8, stem_channels=32, input_length=T),
            lr=1e-3, sched_patience=10, sched_factor=0.8, min_lr=1e-7,
            max_epochs=150, early_stop_patience=20,
            returns_tuple=False, ckpt_prefix="hybrid_cbn_final",
        ),
        "cspmnet": dict(
            display_name="CSPMNet",
            build=lambda nc, T: CSPMNet(input_dim=[2, T], output_dim=nc),
            lr=1e-3, sched_patience=10, sched_factor=0.8, min_lr=1e-7,
            max_epochs=100, early_stop_patience=20,
            returns_tuple=True, ckpt_prefix="cspmnet_pat20_clean_snr",
        ),
        "mcldnn": dict(
            display_name="MCLDNN",
            build=lambda nc, T: MCLDNN(num_classes=nc),
            lr=1e-3, sched_patience=20, sched_factor=0.8, min_lr=1e-7,
            max_epochs=200, early_stop_patience=20,
            returns_tuple=False, ckpt_prefix="mcldnn_best",
        ),
        "ulcnn": dict(
            display_name="ULCNN",
            build=lambda nc, T: ULCNN(num_classes=nc, n_neuron=16, n_mobileunit=6, kernel_size=5),
            lr=1e-3, sched_patience=10, sched_factor=0.8, min_lr=1e-7,
            max_epochs=100, early_stop_patience=20,
            returns_tuple=False, ckpt_prefix="ulcnn_pat20_clean_snr",
        ),
        "lwamcnet": dict(
            display_name="LWAMCNet",
            build=lambda nc, T: LWAMCNet(num_classes=nc, input_length=T, first_channels=64, channels=32, kernel_size=5),
            lr=1e-3, sched_patience=10, sched_factor=0.8, min_lr=1e-7,
            max_epochs=150, early_stop_patience=20,
            returns_tuple=False, ckpt_prefix="lwamcnet_final",
        ),
        "scnn": dict(
            display_name="SCNN",
            build=lambda nc, T: SCNN(num_classes=nc, dropout=0.5),
            lr=1e-3, sched_patience=20, sched_factor=0.8, min_lr=1e-7,
            max_epochs=200, early_stop_patience=20,
            returns_tuple=False, ckpt_prefix="scnn_best",
        ),
    }


def _build_configs_metadata_only():
    """Just the display_name lookup, no model classes needed -- used by
    --summarize-only so aggregation never requires CSPMNet.py etc. to be
    importable."""
    return {k: dict(display_name=v["display_name"]) for k, v in _DISPLAY_NAMES.items()}


_DISPLAY_NAMES = {
    "rolanet": dict(display_name="RoLA-Net (HybridAMCNet + ComplexBN)"),
    "cspmnet": dict(display_name="CSPMNet"),
    "mcldnn": dict(display_name="MCLDNN"),
    "ulcnn": dict(display_name="ULCNN"),
    "lwamcnet": dict(display_name="LWAMCNet"),
    "scnn": dict(display_name="SCNN"),
}


LOW_SNR_BAND = (-12, -6)
ALL_MODEL_KEYS = ["rolanet", "cspmnet", "mcldnn", "ulcnn", "lwamcnet", "scnn"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rotate_augment(X, y):
    I = X[:, 0, :]
    Q = X[:, 1, :]
    variants = [
        torch.stack([I, Q], dim=1),
        torch.stack([Q, -I], dim=1),
        torch.stack([-I, -Q], dim=1),
        torch.stack([-Q, I], dim=1),
    ]
    X_aug = torch.cat(variants, dim=0)
    y_aug = y.repeat(4)
    return X_aug, y_aug


def load_data(data_dir: str):
    data = torch.load(os.path.join(data_dir, "amc_data_split.pt"), weights_only=False)
    X_train_full = data["X_train"].float()
    y_train_full = data["y_train"].long()
    X_test = data["X_test"].float()
    y_test = data["y_test"].long()
    mods = data["mods"]
    snr_train_full = np.asarray(data["snr_train"])

    X_train_np, X_val_np, y_train_np, y_val_np, _snr_train_np, snr_val_np = train_test_split(
        X_train_full.numpy(), y_train_full.numpy(), snr_train_full,
        test_size=0.15, random_state=42, stratify=y_train_full.numpy(),
    )

    X_train_base = torch.tensor(X_train_np, dtype=torch.float32)
    y_train_base = torch.tensor(y_train_np, dtype=torch.long)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.long)
    snr_val = torch.tensor(snr_val_np, dtype=torch.long)

    X_train, y_train = rotate_augment(X_train_base, y_train_base)

    shifted = torch.load(os.path.join(data_dir, "shifted_test_sets.pt"), weights_only=False)
    conditions = shifted["conditions"]
    shifted_y_test = shifted["y_test"]

    return dict(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val, snr_val=snr_val,
        X_test=X_test, y_test=y_test,
        mods=mods,
        conditions=conditions, shifted_y_test=shifted_y_test,
    )


def evaluate_val(model, loader, device, returns_tuple):
    model.eval()
    total_loss = total_correct = total_n = 0.0
    band_loss = band_correct = band_n = 0.0
    with torch.no_grad():
        for xb, yb, snrb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            logits = out[1] if returns_tuple else out
            per_loss = F.cross_entropy(logits, yb, reduction="none")
            pred = logits.argmax(dim=1)
            total_loss += per_loss.sum().item()
            total_correct += (pred == yb).sum().item()
            total_n += yb.size(0)
            mask = ((snrb >= LOW_SNR_BAND[0]) & (snrb <= LOW_SNR_BAND[1])).to(device)
            if mask.any():
                band_loss += per_loss[mask].sum().item()
                band_correct += (pred[mask] == yb[mask]).sum().item()
                band_n += mask.sum().item()
    agg_loss = total_loss / total_n
    b_loss = band_loss / band_n if band_n else float("inf")
    b_acc = 100.0 * band_correct / band_n if band_n else float("nan")
    return agg_loss, b_loss, b_acc


def evaluate_accuracy(model, X, y, device, returns_tuple, batch_size=256):
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            logits = out[1] if returns_tuple else out
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return 100.0 * correct / total


def train_and_evaluate_one(model_key, cfg, seed, data, num_classes, device, ckpt_dir, log_prefix):
    set_seed(seed)

    T = data["X_train"].shape[-1]
    model = cfg["build"](num_classes, T).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["sched_factor"], patience=cfg["sched_patience"], min_lr=cfg["min_lr"]
    )
    criterion = nn.CrossEntropyLoss()

    train_gen = torch.Generator()
    train_gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(data["X_train"], data["y_train"]),
        batch_size=256, shuffle=True, generator=train_gen,
    )
    val_loader = DataLoader(
        TensorDataset(data["X_val"], data["y_val"], data["snr_val"]),
        batch_size=256, shuffle=False,
    )

    ckpt_path = os.path.join(ckpt_dir, f"{cfg['ckpt_prefix']}_seed{seed}.pt")

    best_band_loss = float("inf")
    no_improve = 0
    epochs_run = 0

    for epoch in range(cfg["max_epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            logits = out[1] if cfg["returns_tuple"] else out
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        agg_loss, band_loss, band_acc = evaluate_val(model, val_loader, device, cfg["returns_tuple"])
        scheduler.step(agg_loss)
        epochs_run = epoch + 1

        if band_loss < best_band_loss:
            best_band_loss = band_loss
            torch.save(model.state_dict(), ckpt_path)
            no_improve = 0
            marker = " (best)"
        else:
            no_improve += 1
            marker = ""

        print(f"[{log_prefix}] epoch {epoch+1:3d}/{cfg['max_epochs']}: "
              f"val_loss={agg_loss:.4f} band_loss={band_loss:.4f} band_acc={band_acc:.2f}%{marker}")

        if no_improve >= cfg["early_stop_patience"]:
            print(f"[{log_prefix}] early stop at epoch {epoch+1}")
            break

    if not os.path.exists(ckpt_path):
        # Should only happen if the val set had zero samples in
        # LOW_SNR_BAND for every epoch (so band_loss was inf throughout
        # and the "< best_band_loss" check never fired). Fall back to
        # saving the final-epoch weights rather than crashing on load.
        print(f"[{log_prefix}] WARNING: no band-loss checkpoint was ever saved "
              f"(check LOW_SNR_BAND={LOW_SNR_BAND} against your SNR range) -- "
              f"saving final-epoch weights instead.")
        torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
    model.eval()

    clean_acc = evaluate_accuracy(model, data["X_test"], data["y_test"], device, cfg["returns_tuple"])

    shift_results = {}
    for cond_name, X_cond in data["conditions"].items():
        shift_results[cond_name] = evaluate_accuracy(
            model, X_cond, data["shifted_y_test"], device, cfg["returns_tuple"]
        )
    avg_drop = sum(clean_acc - acc for acc in shift_results.values()) / len(shift_results)

    return dict(
        clean_acc=clean_acc,
        shift=shift_results,
        avg_drop=avg_drop,
        epochs_trained=epochs_run,
        checkpoint=ckpt_path,
    )


def aggregate_and_write(results, model_keys, seeds, out_dir, configs):
    condition_names = sorted({
        name
        for seed_res in results.values()
        for model_res in seed_res.values()
        for name in model_res["shift"].keys()
    })

    summary_rows = []
    for model_key in model_keys:
        clean_vals = [results[s][model_key]["clean_acc"] for s in seeds if model_key in results[s]]
        drop_vals = [results[s][model_key]["avg_drop"] for s in seeds if model_key in results[s]]

        row = {
            "model": configs[model_key]["display_name"],
            "n_seeds": len(clean_vals),
            "clean_acc_mean": statistics.mean(clean_vals) if clean_vals else float("nan"),
            "clean_acc_std": statistics.stdev(clean_vals) if len(clean_vals) > 1 else 0.0,
            "avg_drop_mean": statistics.mean(drop_vals) if drop_vals else float("nan"),
            "avg_drop_std": statistics.stdev(drop_vals) if len(drop_vals) > 1 else 0.0,
        }
        for cond in condition_names:
            cvals = [
                results[s][model_key]["shift"][cond]
                for s in seeds
                if model_key in results[s] and cond in results[s][model_key]["shift"]
            ]
            row[f"{cond}_mean"] = statistics.mean(cvals) if cvals else float("nan")
            row[f"{cond}_std"] = statistics.stdev(cvals) if len(cvals) > 1 else 0.0
        summary_rows.append(row)

    summary_path = os.path.join(out_dir, "summary.csv")
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)
    print(f"\nWrote {summary_path}")

    return condition_names


def paired_seed_values(results, seeds, model_key, metric):
    vals = []
    for s in seeds:
        if model_key in results.get(s, {}):
            vals.append(results[s][model_key][metric])
    return vals


def run_significance(results, seeds, model_keys, out_dir):
    sig_path = os.path.join(out_dir, "significance.txt")
    lines = []

    if not HAVE_SCIPY:
        lines.append("scipy not installed -- skipped significance tests.")
        lines.append("Install with: pip install scipy --break-system-packages")
        with open(sig_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n{lines[0]} Wrote {sig_path}")
        return

    comparisons = []
    if "rolanet" in model_keys and "cspmnet" in model_keys:
        comparisons.append(("rolanet", "cspmnet"))
    if "rolanet" in model_keys and "mcldnn" in model_keys:
        comparisons.append(("rolanet", "mcldnn"))

    for metric in ("clean_acc", "avg_drop"):
        lines.append(f"\n=== Metric: {metric} ===")
        for a, b in comparisons:
            va = paired_seed_values(results, seeds, a, metric)
            vb = paired_seed_values(results, seeds, b, metric)
            n = min(len(va), len(vb))
            if n < 2:
                lines.append(f"{a} vs {b}: fewer than 2 paired seeds available, skipped.")
                continue
            va, vb = va[:n], vb[:n]
            diffs = [x - y for x, y in zip(va, vb)]

            t_stat, t_p = scipy_stats.ttest_rel(va, vb)
            try:
                w_stat, w_p = scipy_stats.wilcoxon(va, vb)
            except ValueError as e:
                w_stat, w_p = float("nan"), float("nan")
                lines.append(f"  (Wilcoxon could not be computed: {e})")

            lines.append(
                f"{a} vs {b}  (n={n} paired seeds, mean diff={statistics.mean(diffs):+.3f}):\n"
                f"  paired t-test:      t={t_stat:.3f}, p={t_p:.4f}\n"
                f"  Wilcoxon signed-rank: W={w_stat:.3f}, p={w_p:.4f}\n"
                f"  {'SIGNIFICANT at alpha=0.05' if t_p < 0.05 else 'NOT statistically distinguishable at alpha=0.05'}"
            )

    with open(sig_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {sig_path}")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="e.g. --seeds 1 2 3 4 5")
    parser.add_argument("--models", nargs="+", default=["all"],
                         help=f"any of {ALL_MODEL_KEYS} or 'all'")
    parser.add_argument("--data-dir", default=".", help="directory containing amc_data_split.pt etc.")
    parser.add_argument("--out-dir", default="multiseed_results")
    parser.add_argument("--summarize-only", action="store_true",
                         help="Skip training entirely. Just (re)write summary.csv and "
                              "significance.txt from the per_seed_results.json already "
                              "sitting in --out-dir. Use this any time you want the "
                              "aggregated tables without re-running/continuing training "
                              "-- e.g. after an interrupted sweep, or to regenerate the "
                              "CSV after manually editing the JSON.")
    args = parser.parse_args()

    model_keys = ALL_MODEL_KEYS if args.models == ["all"] else args.models
    for k in model_keys:
        if k not in ALL_MODEL_KEYS:
            print(f"Unknown model key '{k}'. Valid keys: {ALL_MODEL_KEYS}", file=sys.stderr)
            sys.exit(1)

    if args.summarize_only:
        configs = _build_configs_metadata_only()
        results_path = os.path.join(args.out_dir, "per_seed_results.json")
        if not os.path.exists(results_path):
            print(f"No {results_path} found -- nothing to summarize.", file=sys.stderr)
            sys.exit(1)
        with open(results_path) as f:
            raw = json.load(f)
        results = {int(s): v for s, v in raw.items()}
        seeds = sorted(results.keys())
        print(f"Summarizing {sum(len(v) for v in results.values())} existing "
              f"(seed, model) results from {results_path} -- no training will run.")
        aggregate_and_write(results, model_keys, seeds, args.out_dir, configs)
        run_significance(results, seeds, model_keys, args.out_dir)
        return

    # Safe to build the config dict before importing project modules: the
    # per-model `build=lambda ...` closures aren't called until training
    # actually starts, by which point _import_project_models() has run.
    _import_project_models(model_keys)
    configs = _build_configs()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    results_path = os.path.join(args.out_dir, "per_seed_results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            raw = json.load(f)
        results = {int(s): v for s, v in raw.items()}
        print(f"Resuming: loaded {sum(len(v) for v in results.values())} existing (seed, model) results from {results_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading data (this happens once, not per seed/model)...")
    data = load_data(args.data_dir)
    num_classes = len(data["mods"])
    print(f"Classes: {num_classes} | Train (post-aug): {data['X_train'].shape[0]} | "
          f"Val: {data['X_val'].shape[0]} | Test: {data['X_test'].shape[0]} | "
          f"Domain-shift conditions: {list(data['conditions'].keys())}")

    for seed in args.seeds:
        results.setdefault(seed, {})
        for model_key in model_keys:
            if model_key in results[seed]:
                print(f"[seed {seed} | {model_key}] already done, skipping (resume).")
                continue
            log_prefix = f"seed{seed}/{model_key}"
            print(f"\n{'='*70}\nTraining {configs[model_key]['display_name']}  (seed={seed})\n{'='*70}")
            res = train_and_evaluate_one(
                model_key, configs[model_key], seed, data, num_classes, device, ckpt_dir, log_prefix
            )
            results[seed][model_key] = res
            print(f"[{log_prefix}] clean_acc={res['clean_acc']:.2f}%  avg_drop={res['avg_drop']:.2f}pp")

            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nAll runs done. Raw results in {results_path}")

    aggregate_and_write(results, model_keys, args.seeds, args.out_dir, configs)
    run_significance(results, args.seeds, model_keys, args.out_dir)


if __name__ == "__main__":
    main()