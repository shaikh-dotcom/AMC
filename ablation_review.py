"""Reviewer ablations for RoLA-Net. Put next to Multiseed-eval.py and run:

    python ablation_review.py --seeds 1 2 3 4 5

realbn : ComplexBN swapped for independent real BatchNorm on zr and zi
nolags : phase-motion lags removed (stem shrinks from 120 to 24 input channels)
Same data, seeds, training loop and test sets as the main multi-seed run.
Re-running resumes from ablation_results/per_seed.json.
"""
import argparse, importlib.util, json, os, statistics

import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("mse", "Multiseed-eval.py")
mse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mse)
from hybrid_model_cbn import HybridAMCNet


class SplitRealBN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bn_r = nn.BatchNorm1d(channels)
        self.bn_i = nn.BatchNorm1d(channels)

    def forward(self, xr, xi):
        return self.bn_r(xr), self.bn_i(xi)


def build_realbn(num_classes, T):
    m = HybridAMCNet(num_classes=num_classes, stem_channels=32, input_length=T)
    m.front_end.complex_bn = SplitRealBN(8)
    return m


def build_nolags(num_classes, T):
    m = HybridAMCNet(num_classes=num_classes, stem_channels=32, input_length=T)
    m.front_end.lags = ()
    m.stem = nn.Conv1d(3 * 8, 32, kernel_size=1)
    return m


VARIANTS = {"realbn": build_realbn, "nolags": build_nolags}

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
parser.add_argument("--data-dir", default=".")
parser.add_argument("--out-dir", default="ablation_results")
parser.add_argument("--full-results", default="multiseed_results_run1/per_seed_results.json")
args = parser.parse_args()

ckpt_dir = os.path.join(args.out_dir, "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)
path = os.path.join(args.out_dir, "per_seed.json")
results = json.load(open(path)) if os.path.exists(path) else {}

data = mse.load_data(args.data_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base = mse._build_configs()["rolanet"]
print("device:", device)

# seed-first order, so both variants have results early
for seed in args.seeds:
    for name, build in VARIANTS.items():
        row = results.setdefault(str(seed), {})
        if name in row:
            continue
        cfg = dict(base, build=build, ckpt_prefix=name)
        res = mse.train_and_evaluate_one(name, cfg, seed, data, len(data["mods"]),
                                         device, ckpt_dir, f"seed{seed}/{name}")
        res["params"] = sum(p.numel() for p in build(len(data["mods"]), 128).parameters())
        row[name] = res
        with open(path, "w") as f:
            json.dump(results, f, indent=2)

full = json.load(open(args.full_results))
conds = ["clean", "rician_K10", "rician_K3", "rician_K1", "rayleigh_K0", "cfo"]


def value(r, c):
    return r["clean_acc"] if c == "clean" else r["shift"][c]


print("\nmean +- std; 'diff' is full model minus variant, paired by seed")
for name in VARIANTS:
    seeds = [s for s in results if name in results[s] and s in full]
    if len(seeds) < 2:
        continue
    print(f"\n{name}  (n={len(seeds)}, params={results[seeds[0]][name]['params']:,})")
    for c in conds:
        v = [value(results[s][name], c) for s in seeds]
        d = [value(full[s]["rolanet"], c) - value(results[s][name], c) for s in seeds]
        print(f"  {c:12s} {statistics.mean(v):6.2f} +- {statistics.stdev(v):4.2f}   "
              f"diff {statistics.mean(d):+6.2f} +- {statistics.stdev(d):4.2f}")
