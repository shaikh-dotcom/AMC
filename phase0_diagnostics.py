#!/usr/bin/env python
"""
phase0_diagnostics.py -- eval-only diagnostics on the trained multi-seed checkpoints.

NO TRAINING.  It loads the checkpoints from the 5-seed run and re-evaluates them
on perturbed copies of the *same* 10A test frames stored in shifted_test_sets.pt.
Put it next to Multiseed-eval.py and run from the code folder:

    python phase0_diagnostics.py                       # everything, all 6 models x 5 seeds
    python phase0_diagnostics.py --quick 4000          # smoke test on 4000 frames (not for reporting)
    python phase0_diagnostics.py --models rolanet lwamcnet --experiments p1 p5
    python phase0_diagnostics.py --help

Needs: shifted_test_sets.pt (data dir) and multiseed_results_run1/checkpoints/*.pt.
Before doing anything it re-evaluates every checkpoint on the stored test sets and
compares with multiseed_results_run1/per_seed_results.json (as verify_data.py does).
If those numbers do not match, it stops: the data or the checkpoints are not the ones
behind the paper.

Experiments
-----------
 p1  Fading decomposition.  The exact complex gain h of every frame is recovered from
     the stored sets (faded = h * clean, so h = <faded, clean> / <clean, clean>), then
        full       = h * x                 (identical to the stored set / Table III)
        phase-only = (h / |h|) * x         (random constant phase, gain removed)
        gain-only  = |h| * x               (random real gain, phase removed)
     Tells you whether the 20-25 pp drops come from phase, from gain, or from both.
 p2  Accuracy vs a FIXED rotation angle theta (x * exp(j theta)), every --angle-step deg.
     Training saw only 0/90/180/270 deg.
 p3  Accuracy vs a fixed gain, -20 .. +10 dB.
 p4  Accuracy vs |CFO| (cycles/sample, random sign per frame, phase ramp starts at 0).
 p5  Test-time BatchNorm re-estimation ("AdaBN"): reset BN/ComplexBN running statistics,
     re-estimate them from UNLABELED shifted frames, evaluate.  Cross-fitted: statistics
     come from one random half of the test set, accuracy is measured on the other half,
     then swapped, so no evaluated frame is used to adapt.  Run on 'clean' too: that row
     is the control for "adaptation alone changes accuracy".
 p6  Per-class accuracy and confusion matrices under the six stored conditions.
 p7  (extra) Blind test-time corrections, no retraining:
        rms     = scale each frame to the median RMS of the clean frames
        phase4  = derotate by angle(sum x^4)/4   (constant phase up to a multiple of 90 deg,
                  which is exactly the ambiguity the 4-rotation training already tolerates)
        rms+phase4
     'clean' rows are the do-no-harm control.

How to read the results (hypotheses, not conclusions)
-----------------------------------------------------
 - p1: big phase-only drop and small gain-only drop -> constant-phase sensitivity;
       the reverse -> amplitude/normalisation sensitivity.
 - p2: dips between 0/90/180/270 deg mean the models only learned the four trained angles.
 - p5: large recovery -> a statistics mismatch (BN), not features that fail.
 - p7: recovery from rms -> gain; from phase4 -> phase.  Both are free to try at test time.
       Caveat: the 4th-power estimate is only defined up to a modulation-dependent offset
       (e.g. pi/4-offset QPSK and square QAM land on different orientations), so phase4 is
       not the identity on clean data.  Read the 'clean' rows first: they show what the
       correction costs when nothing is wrong.  A gain here says "the models are phase
       sensitive"; it is not a proposed receiver.
 Every fading perturbation here is applied AFTER the dataset's noise, so the SNR does not
 change: any accuracy loss is a loss of invariance, not extra noise.

Outputs (in --out-dir): phase0_summary.txt, phase0_long.csv, phase0_raw.json,
phase0_per_class.csv, phase0_confusions.npz and fig_*.png.
Accuracies are percentages; 'hi' means frames with SNR >= 0 dB.
"""

import argparse
import copy
import csv
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

MODEL_ORDER = ["rolanet", "cspmnet", "mcldnn", "ulcnn", "lwamcnet", "scnn"]
SHORT = {"rolanet": "RoLA-Net", "cspmnet": "CSPMNet", "mcldnn": "MCLDNN",
         "ulcnn": "ULCNN", "lwamcnet": "LWAMCNet", "scnn": "SCNN"}
STORED = ["clean", "rician_K10", "rician_K3", "rician_K1", "rayleigh_K0", "cfo"]
FADING = STORED[1:5]
NICE = {"clean": "clean", "rician_K10": "Rician K=10", "rician_K3": "Rician K=3",
        "rician_K1": "Rician K=1", "rayleigh_K0": "Rayleigh", "cfo": "CFO"}
HI_SNR_DB = 0
GAINS_DB = [-20, -15, -10, -6, -3, 0, 3, 6, 10]
CFOS = [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02]
CORRECTIONS = ["rms", "phase4", "rms+phase4"]
COLORS = {"rolanet": "#0072B2", "cspmnet": "#D55E00", "mcldnn": "#009E73",
          "ulcnn": "#CC79A7", "lwamcnet": "#E69F00", "scnn": "#666666"}
MARKERS = {"rolanet": "o", "cspmnet": "s", "mcldnn": "^", "ulcnn": "D", "lwamcnet": "v", "scnn": "x"}


# ---------------------------------------------------------------------------
# Complex-signal helpers.  Frames are (N, 2, L) real tensors, channel 0 = I, 1 = Q.
# ---------------------------------------------------------------------------

def to_c(X):
    return torch.complex(X[:, 0], X[:, 1])


def from_c(z):
    return torch.stack([z.real, z.imag], dim=1)


def rotate(X, theta_rad):
    return from_c(to_c(X) * torch.polar(torch.ones(()), torch.tensor(float(theta_rad))))


def scale(X, g):
    return X * g


def add_cfo(X, f_abs, gen):
    """x[n] * exp(j 2 pi f n), f = +/- f_abs with a random sign per frame."""
    N, _, L = X.shape
    sign = (torch.randint(0, 2, (N, 1), generator=gen) * 2 - 1).float()
    n = torch.arange(L, dtype=torch.float32).view(1, L)
    ph = 2 * np.pi * sign * f_abs * n
    return from_c(to_c(X) * torch.polar(torch.ones_like(ph), ph))


def recover_gain(clean, faded):
    """Per-frame complex gain h with faded = h * clean.  Also returns the relative residual."""
    zc, zf = to_c(clean).to(torch.complex128), to_c(faded).to(torch.complex128)
    h = (zf * zc.conj()).sum(-1) / (zc.abs() ** 2).sum(-1).clamp_min(1e-30)
    resid = (zf - h[:, None] * zc).abs().pow(2).sum(-1).sqrt() / zf.abs().pow(2).sum(-1).sqrt().clamp_min(1e-30)
    return h, resid


def frame_rms(X):
    return (X ** 2).sum(1).mean(-1).sqrt()


def rms_normalize(X, target):
    return X * (target / frame_rms(X).clamp_min(1e-12))[:, None, None]


def phase4_align(X):
    z = to_c(X)
    phi = torch.angle((z ** 4).sum(-1)) / 4.0
    return from_c(z * torch.polar(torch.ones_like(phi), -phi)[:, None])


def apply_correction(X, name, target_rms):
    if name == "rms":
        return rms_normalize(X, target_rms)
    if name == "phase4":
        return phase4_align(X)
    if name == "rms+phase4":
        return phase4_align(rms_normalize(X, target_rms))
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Harness / model loading (reuses Multiseed-eval.py so every model is built the same way)
# ---------------------------------------------------------------------------

def load_harness(code_dir, keys):
    code_dir = os.path.abspath(code_dir)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    spec = importlib.util.spec_from_file_location("mse", os.path.join(code_dir, "Multiseed-eval.py"))
    mse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mse)
    mse._import_project_models(keys)
    return mse, mse._build_configs()


def load_models(cfgs, keys, seeds, ckpt_dir, device, T, num_classes):
    models, missing = {}, []
    for k in keys:
        for s in seeds:
            path = os.path.join(ckpt_dir, f"{cfgs[k]['ckpt_prefix']}_seed{s}.pt")
            if not os.path.exists(path):
                missing.append(path)
                continue
            m = cfgs[k]["build"](num_classes, T).to(device)
            m.load_state_dict(torch.load(path, weights_only=True, map_location=device))
            m.eval()
            models[(k, s)] = m
    return models, missing


@torch.no_grad()
def predict(model, X, returns_tuple, bs):
    out = []
    for i in range(0, X.shape[0], bs):
        o = model(X[i:i + bs])
        out.append((o[1] if returns_tuple else o).argmax(1))
    return torch.cat(out)


def score(ok, hi):
    return {"acc": 100.0 * ok.float().mean().item(),
            "acc_hi": 100.0 * ok[hi].float().mean().item() if bool(hi.any()) else float("nan")}


# ---------------------------------------------------------------------------
# Test-time BatchNorm re-estimation
# ---------------------------------------------------------------------------

def is_bn(mod):
    return isinstance(mod, nn.modules.batchnorm._BatchNorm) or type(mod).__name__ == "ComplexBatchNorm1d"


@torch.no_grad()
def adapt_bn(model, X_unlabeled, bs=512):
    """Return a COPY of `model` whose BN / ComplexBN running statistics are the plain average
    of per-batch statistics over X_unlabeled.  Only those layers are put in train mode, so
    dropout and recurrent layers stay in eval mode.  Returns None if the model has no BN."""
    m = copy.deepcopy(model).eval()
    bns = [mod for mod in m.modules() if is_bn(mod)]
    if not bns:
        return None
    handles = []
    for mod in bns:
        mod.train()
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average over batches

        else:  # custom ComplexBatchNorm1d: emulate a cumulative average with momentum 1/k
            counter = {"k": 0}

            def pre_hook(module, inputs, counter=counter):
                counter["k"] += 1
                module.momentum = 1.0 / counter["k"]
            handles.append(mod.register_forward_pre_hook(pre_hook))
    n = X_unlabeled.shape[0]
    stop = n - bs + 1 if n >= bs else 1
    for i in range(0, stop, bs):
        m(X_unlabeled[i:i + bs])
    for h in handles:
        h.remove()
    return m.eval()


# ---------------------------------------------------------------------------
# Result store
# ---------------------------------------------------------------------------

class Results:
    def __init__(self):
        self.d = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # exp -> label -> model -> seed -> metrics

    def put(self, exp, label, model, seed, metrics):
        self.d[exp][label][model][seed] = metrics

    def vals(self, exp, label, model, metric="acc"):
        return [v[metric] for _, v in sorted(self.d[exp][label][model].items())]

    def mean_std(self, exp, label, model, metric="acc"):
        v = np.array(self.vals(exp, label, model, metric), dtype=float)
        if v.size == 0:
            return float("nan"), float("nan")
        return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0

    def paired(self, exp_a, lab_a, exp_b, lab_b, model, metric="acc"):
        """a - b per seed."""
        A, B = self.d[exp_a][lab_a][model], self.d[exp_b][lab_b][model]
        seeds = sorted(set(A) & set(B))
        return np.array([A[s][metric] - B[s][metric] for s in seeds], dtype=float)

    def models(self, exp, label):
        return [m for m in MODEL_ORDER if m in self.d[exp][label]]

    def to_jsonable(self):
        return {e: {l: {m: {str(s): v for s, v in sd.items()} for m, sd in md.items()} for l, md in ld.items()}
                for e, ld in self.d.items()}


class Ctx:
    def __init__(self, models, cfgs, device, bs, y, hi, num_classes):
        self.models, self.cfgs, self.device, self.bs = models, cfgs, device, bs
        self.y, self.hi, self.num_classes = y, hi, num_classes

    def evaluate(self, R, exp, label, X, want_conf=None):
        """Evaluate every loaded model on X (a CPU tensor), store accuracy; optionally confusions."""
        Xd = X.to(self.device)
        for (k, s), model in self.models.items():
            pred = predict(model, Xd, self.cfgs[k]["returns_tuple"], self.bs)
            ok = pred == self.y
            R.put(exp, label, k, s, score(ok, self.hi))
            if want_conf is not None:
                idx = (self.y * self.num_classes + pred).bincount(minlength=self.num_classes ** 2)
                want_conf[(k, s, label)] = idx.view(self.num_classes, self.num_classes).cpu().numpy()


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_base(ctx, R, conds, confs):
    for c in STORED:
        ctx.evaluate(R, "base", c, conds[c], want_conf=confs)


def verify_against_reference(R, ref_path, tol=0.05):
    if not os.path.exists(ref_path):
        print(f"[verify] {ref_path} not found -> skipped")
        return True
    ref = json.load(open(ref_path))
    bad, checked = [], 0
    for c in STORED:
        for m in R.models("base", c):
            for s, v in R.d["base"][c][m].items():
                r = ref.get(str(s), {}).get(m)
                if r is None:
                    continue
                want = r["clean_acc"] if c == "clean" else r["shift"][c]
                checked += 1
                if abs(v["acc"] - want) > tol:
                    bad.append((m, s, c, v["acc"], want))
    if bad:
        print(f"[verify] MISMATCH on {len(bad)} of {checked} numbers (tolerance {tol} pp):")
        for m, s, c, got, want in bad[:12]:
            print(f"   {m:9s} seed{s} {c:12s} now {got:6.2f}  stored {want:6.2f}")
        return False
    print(f"[verify] OK: {checked} accuracies reproduce per_seed_results.json (tolerance {tol} pp)")
    return True


def run_p1(ctx, R, clean, conds):
    z = to_c(clean)
    worst = 0.0
    for c in FADING:
        h, resid = recover_gain(clean, conds[c])
        worst = max(worst, float(resid.max()))
    print(f"[p1] largest relative residual of faded - h*clean over all frames: {worst:.2e}")
    if worst > 1e-3:
        print("[p1] WARNING: the stored fading sets are not a pure per-frame complex gain "
              "(renormalised or noisy?). Skipping p1.")
        return
    for c in FADING:
        h, _ = recover_gain(clean, conds[c])
        h = h.to(torch.complex64)
        ctx.evaluate(R, "p1", f"{c}|full", conds[c])
        ctx.evaluate(R, "p1", f"{c}|phase", from_c(z * torch.polar(torch.ones_like(h.abs()), torch.angle(h))[:, None]))
        ctx.evaluate(R, "p1", f"{c}|gain", from_c(z * h.abs()[:, None]))


def run_p2(ctx, R, clean, step):
    for deg in np.arange(0, 360, step):
        ctx.evaluate(R, "p2", f"{deg:g}", rotate(clean, np.deg2rad(deg)))


def run_p3(ctx, R, clean):
    for db in GAINS_DB:
        ctx.evaluate(R, "p3", f"{db:g}", scale(clean, 10 ** (db / 20)))


def run_p4(ctx, R, clean, gen):
    for f in CFOS:
        ctx.evaluate(R, "p4", f"{f:g}", add_cfo(clean, f, gen))


def run_p5(ctx, R, conds, gen):
    N = ctx.y.shape[0]
    perm = torch.randperm(N, generator=gen).to(ctx.device)
    halves = (perm[: N // 2], perm[N // 2:])
    skipped = set()
    for c in STORED:
        X = conds[c].to(ctx.device)
        for (k, s), model in ctx.models.items():
            base = R.d["base"][c][k][s]
            R.put("p5", f"{c}|baseline", k, s, base)
            ok = torch.zeros(N, dtype=torch.bool, device=ctx.device)
            for fit, ev in ((halves[0], halves[1]), (halves[1], halves[0])):
                m2 = adapt_bn(model, X[fit])
                if m2 is None:
                    skipped.add(k)
                    break
                ok[ev] = predict(m2, X[ev], ctx.cfgs[k]["returns_tuple"], ctx.bs) == ctx.y[ev]
            else:
                R.put("p5", f"{c}|adabn", k, s, score(ok, ctx.hi))
    for k in skipped:
        print(f"[p5] {k}: no BatchNorm layers, skipped")


def run_p6_outputs(R, confs, mods, out_dir):
    np.savez_compressed(os.path.join(out_dir, "phase0_confusions.npz"),
                        **{f"{k}__seed{s}__{c}": v for (k, s, c), v in confs.items()})
    rows = []
    for k in MODEL_ORDER:
        for c in STORED:
            mats = [v for (kk, s, cc), v in sorted(confs.items()) if kk == k and cc == c]
            if not mats:
                continue
            rec = np.stack([100.0 * np.diag(m) / np.maximum(m.sum(1), 1) for m in mats])
            for i, name in enumerate(mods):
                rows.append([k, c, name, f"{rec[:, i].mean():.3f}",
                             f"{rec[:, i].std(ddof=1) if len(rec) > 1 else 0.0:.3f}", len(rec)])
    with open(os.path.join(out_dir, "phase0_per_class.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "class", "recall_mean", "recall_std", "n_seeds"])
        w.writerows(rows)


def run_p7(ctx, R, conds, target_rms):
    for c in STORED:
        for corr in CORRECTIONS:
            ctx.evaluate(R, "p7", f"{c}|{corr}", apply_correction(conds[c], corr, target_rms))


def identity_checks(R):
    """Perturbations that must be the identity have to reproduce the clean accuracy exactly."""
    pairs = [("p2", "0", "angle 0 deg"), ("p3", "0", "gain 0 dB"), ("p4", "0", "CFO 0")]
    for exp, label, what in pairs:
        if label not in R.d[exp]:
            continue
        for k in R.models(exp, label):
            d = R.paired(exp, label, "base", "clean", k)
            if np.abs(d).max() > 1e-6:
                print(f"[check] WARNING {what}: {k} differs from clean by up to {np.abs(d).max():.4f} pp")
    if "rician_K10|full" in R.d["p1"]:
        for c in FADING:
            for k in R.models("p1", f"{c}|full"):
                d = R.paired("p1", f"{c}|full", "base", c, k)
                if np.abs(d).max() > 1e-6:
                    print(f"[check] WARNING p1 'full' != stored {c} for {k}")


# ---------------------------------------------------------------------------
# Text tables
# ---------------------------------------------------------------------------

def ms(m, s, w=4):
    return f"{m:5.1f}±{s:{w - 1}.1f}" if s == s else "  n/a  "


def table(title, rows, cols, cell, first="model"):
    w0 = max(len(first), max((len(r) for r in rows), default=0))
    cw = max(10, max(len(c) for c in cols) + 1)
    out = [title, f"{first:<{w0}} " + " ".join(f"{c:>{cw}}" for c in cols), "-" * (w0 + (cw + 1) * len(cols))]
    for r in rows:
        out.append(f"{r:<{w0}} " + " ".join(f"{cell(r, c):>{cw}}" for c in cols))
    return "\n".join(out) + "\n"


def summarize(R, args, mods, confs):
    lines = []
    rows = lambda exp, lab: [SHORT[k] for k in R.models(exp, lab)]
    key = lambda s: [k for k, v in SHORT.items() if v == s][0]

    if R.d["p1"]:
        for metric, tag in (("acc", "all SNRs"), ("acc_hi", f"SNR >= {HI_SNR_DB} dB only")):
            for c in FADING:
                r = rows("p1", f"{c}|full")
                cell = lambda m, col, c=c, metric=metric: (
                    lambda d: ms(d.mean(), d.std(ddof=1) if len(d) > 1 else 0.0) if len(d) else "n/a")(
                    R.paired("base", "clean", "p1", f"{c}|{col}", key(m), metric))
                lines.append(table(f"[p1] {NICE[c]}: accuracy DROP vs clean in pp, {tag} (mean±std over seeds)",
                                   r, ["full", "phase", "gain"], cell))

    if R.d["p2"]:
        labels = sorted(R.d["p2"], key=float)
        r = rows("p2", labels[0])

        def cell(m, col):
            k = key(m)
            if col in labels:
                return ms(*R.mean_std("p2", col, k))
            curve = np.array([[R.mean_std("p2", l, k)[0]] for l in labels]).ravel()
            if col == "worst":
                i = int(curve.argmin())
                return f"{curve[i]:.1f}@{float(labels[i]):g}"
            return f"{curve.mean():.1f}"
        cols = [c for c in ("0", "45", "90", "180") if c in labels] + ["worst", "mean"]
        lines.append(table("[p2] accuracy (%) under a fixed rotation; 'worst' = lowest seed-mean over angles, "
                           "'mean' = average over all angles", r, cols, cell))
        lines.append("      (training used only 0/90/180/270 deg)\n")

    for exp, labels, ttl in (("p3", [f"{g:g}" for g in GAINS_DB], "[p3] accuracy (%) vs gain in dB"),
                             ("p4", [f"{f:g}" for f in CFOS], "[p4] accuracy (%) vs |CFO| in cycles/sample")):
        if R.d[exp]:
            r = rows(exp, labels[0])
            lines.append(table(ttl, r, labels, lambda m, c, exp=exp: f"{R.mean_std(exp, c, key(m))[0]:.1f}"))

    if R.d["p5"]:
        r = rows("p5", "clean|adabn")
        cell = lambda m, c: (lambda d: ms(d.mean(), d.std(ddof=1) if len(d) > 1 else 0.0)
                             if len(d) else "n/a")(R.paired("p5", f"{c}|adabn", "p5", f"{c}|baseline", key(m)))
        lines.append(table("[p5] change in accuracy from test-time BN re-estimation, pp "
                           "(adapted - baseline, cross-fitted halves, mean±std over seeds)",
                           r, STORED, cell))
        lines.append("      'clean' column = control: adaptation alone, no shift.\n")

    if confs:
        rl = [k for k in MODEL_ORDER if any(kk == k for (kk, _, _) in confs)]
        if "rolanet" in rl:
            mats = {c: np.mean([v / np.maximum(v.sum(1, keepdims=True), 1) * 100
                                for (kk, s, cc), v in confs.items() if kk == "rolanet" and cc == c], axis=0)
                    for c in STORED}
            hdr = f"{'class':<8}" + "".join(f"{NICE[c]:>13}" for c in STORED)
            out = ["[p6] RoLA-Net per-class accuracy (%), mean over seeds", hdr, "-" * len(hdr)]
            for i, name in enumerate(mods):
                out.append(f"{name:<8}" + "".join(f"{mats[c][i, i]:>13.1f}" for c in STORED))
            lines.append("\n".join(out) + "\n")
            for c in ("rayleigh_K0", "cfo"):
                M = mats[c].copy()
                np.fill_diagonal(M, 0)
                top = np.dstack(np.unravel_index(np.argsort(-M.ravel())[:5], M.shape))[0]
                lines.append(f"      most common errors under {NICE[c]} (true -> predicted, % of true class): " +
                             "; ".join(f"{mods[i]}->{mods[j]} {M[i, j]:.0f}%" for i, j in top) + "\n")
            lines.append("      per-class numbers for every model: phase0_per_class.csv\n")

    if R.d["p7"]:
        rows7 = [f"{SHORT[k]} / {NICE[c]}" for k in R.models("p7", "clean|rms") for c in ("clean", "rayleigh_K0", "cfo")]

        def cell(r, col):
            ms_, c_ = r.split(" / ")
            k, c = key(ms_), [kk for kk, v in NICE.items() if v == c_][0]
            return ms(*R.mean_std("base", c, k)) if col == "none" else ms(*R.mean_std("p7", f"{c}|{col}", k))
        lines.append(table("[p7] accuracy (%) with a blind test-time correction (none = unmodified input)",
                           rows7, ["none"] + CORRECTIONS, cell, first="model / condition"))
    return "\n".join(lines)


def write_long_csv(R, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "label", "model", "n_seeds", "acc_mean", "acc_std", "acc_hi_mean", "acc_hi_std"])
        for exp in R.d:
            for label in R.d[exp]:
                for k in R.models(exp, label):
                    a, b = R.mean_std(exp, label, k, "acc")
                    c, d = R.mean_std(exp, label, k, "acc_hi")
                    w.writerow([exp, label, k, len(R.d[exp][label][k]), f"{a:.4f}", f"{b:.4f}", f"{c:.4f}", f"{d:.4f}"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(R, out_dir, n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    def curves(exp, xlabel, title, fname, xs_fmt=float, vlines=(), log_note=None):
        if not R.d[exp]:
            return
        labels = sorted(R.d[exp], key=xs_fmt)
        xs = np.array([xs_fmt(l) for l in labels])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
        for ax, metric, sub in zip(axes, ("acc", "acc_hi"), ("all SNRs", f"SNR ≥ {HI_SNR_DB} dB")):
            for k in R.models(exp, labels[0]):
                ms_ = np.array([R.mean_std(exp, l, k, metric) for l in labels])
                ax.plot(xs, ms_[:, 0], color=COLORS[k], marker=MARKERS[k], ms=3.5, lw=1.5 if k != "rolanet" else 2.4,
                        label=SHORT[k])
                ax.fill_between(xs, ms_[:, 0] - ms_[:, 1], ms_[:, 0] + ms_[:, 1], color=COLORS[k], alpha=0.12, lw=0)
            for v, txt in vlines:
                ax.axvline(v, color="0.6", ls=":", lw=0.8)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("accuracy (%)")
            ax.set_title(sub, fontsize=9)
            ax.grid(alpha=0.25)
        axes[0].legend(frameon=False, ncol=2, fontsize=8)
        fig.suptitle(f"{title}  (mean ± std, {n_seeds} seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=200)
        plt.close(fig)

    curves("p2", "rotation angle (degrees)", "Accuracy vs fixed rotation", "fig_p2_rotation.png",
           vlines=[(a, "") for a in (0, 90, 180, 270, 360)])
    curves("p3", "gain (dB)", "Accuracy vs fixed gain", "fig_p3_gain.png", vlines=[(0, "")])
    curves("p4", "|CFO| (cycles / sample)", "Accuracy vs carrier frequency offset", "fig_p4_cfo.png",
           vlines=[(0.01, "")])

    if R.d["p1"]:
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
        models = R.models("p1", f"{FADING[0]}|full")
        x = np.arange(len(models))
        for ax, c in zip(axes, FADING):
            for j, (var, col) in enumerate((("full", "#444444"), ("phase", "#0072B2"), ("gain", "#E69F00"))):
                vals = [R.paired("base", "clean", "p1", f"{c}|{var}", k) for k in models]
                ax.bar(x + (j - 1) * 0.27, [v.mean() for v in vals], 0.27, yerr=[v.std(ddof=1) if len(v) > 1 else 0 for v in vals],
                       color=col, label=var, capsize=1.5, error_kw={"lw": 0.8})
            ax.set_xticks(x)
            ax.set_xticklabels([SHORT[k] for k in models], rotation=40, ha="right", fontsize=8)
            ax.set_title(NICE[c], fontsize=9)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("accuracy drop vs clean (pp)")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Fading decomposition: full vs phase-only vs gain-only  (mean ± std, {n_seeds} seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_p1_fading_decomposition.png"), dpi=200)
        plt.close(fig)

    if R.d["p5"]:
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        models = R.models("p5", "clean|adabn")
        x = np.arange(len(STORED))
        w = 0.8 / max(len(models), 1)
        for j, k in enumerate(models):
            d = [R.paired("p5", f"{c}|adabn", "p5", f"{c}|baseline", k) for c in STORED]
            ax.bar(x + (j - (len(models) - 1) / 2) * w, [v.mean() if len(v) else 0 for v in d], w,
                   yerr=[v.std(ddof=1) if len(v) > 1 else 0 for v in d], color=COLORS[k], label=SHORT[k],
                   capsize=1.2, error_kw={"lw": 0.7})
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([NICE[c] for c in STORED])
        ax.set_ylabel("Δ accuracy from BN re-estimation (pp)")
        ax.legend(frameon=False, ncol=3, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"Test-time BN re-estimation (cross-fitted)  (mean ± std, {n_seeds} seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_p5_bn_reestimation.png"), dpi=200)
        plt.close(fig)

    if R.d["p7"]:
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=False)
        models = R.models("p7", "clean|rms")
        x = np.arange(len(models))
        for ax, c in zip(axes.ravel(), STORED):
            for j, (corr, col) in enumerate((("none", "#999999"), ("rms", "#E69F00"), ("phase4", "#0072B2"),
                                             ("rms+phase4", "#009E73"))):
                vals = [R.mean_std("base", c, k) if corr == "none" else R.mean_std("p7", f"{c}|{corr}", k) for k in models]
                ax.bar(x + (j - 1.5) * 0.2, [v[0] for v in vals], 0.2, yerr=[v[1] for v in vals], color=col,
                       label=corr, capsize=1.2, error_kw={"lw": 0.7})
            ax.set_xticks(x)
            ax.set_xticklabels([SHORT[k] for k in models], rotation=40, ha="right", fontsize=8)
            ax.set_title(NICE[c], fontsize=9)
            ax.set_ylabel("accuracy (%)")
            ax.grid(axis="y", alpha=0.25)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        fig.suptitle(f"Blind test-time corrections (no retraining)  (mean ± std, {n_seeds} seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_p7_blind_corrections.png"), dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Eval-only Phase 0 diagnostics (see the module docstring).")
    ap.add_argument("--code-dir", default=".", help="folder with Multiseed-eval.py and the model files")
    ap.add_argument("--data-dir", default=".", help="folder with shifted_test_sets.pt")
    ap.add_argument("--ckpt-dir", default="multiseed_results_run1/checkpoints")
    ap.add_argument("--reference", default="multiseed_results_run1/per_seed_results.json")
    ap.add_argument("--out-dir", default="phase0_results")
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER, choices=MODEL_ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--experiments", nargs="+", default=["p1", "p2", "p3", "p4", "p5", "p6", "p7"],
                    choices=["p1", "p2", "p3", "p4", "p5", "p6", "p7"])
    ap.add_argument("--angle-step", type=float, default=15.0, help="degrees between p2 angles")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--quick", type=int, default=0, help="use a random subset of N test frames (smoke test only)")
    ap.add_argument("--rng-seed", type=int, default=2026, help="seed for the perturbations drawn here (p4, p5 split)")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    mse, cfgs = load_harness(args.code_dir, args.models)

    shifted = torch.load(os.path.join(args.data_dir, "shifted_test_sets.pt"), weights_only=False)
    conds = {c: shifted["conditions"][c].float() for c in STORED}
    y = shifted["y_test"].long()
    snr = torch.as_tensor(np.asarray(shifted["snr_test"]))
    mods = [m.decode() if isinstance(m, bytes) else str(m) for m in shifted["mods"]]
    gen = torch.Generator().manual_seed(args.rng_seed)

    quick = args.quick and args.quick < y.shape[0]
    if quick:
        idx = torch.randperm(y.shape[0], generator=torch.Generator().manual_seed(0))[: args.quick]
        conds = {c: v[idx] for c, v in conds.items()}
        y, snr = y[idx], snr[idx]
        print(f"*** QUICK MODE: {args.quick} frames. Numbers are NOT comparable with the paper. ***")
    clean = conds["clean"]
    N, _, T = clean.shape
    hi = (snr >= HI_SNR_DB).to(device)
    y = y.to(device)
    print(f"test frames: {N}  length: {T}  classes: {len(mods)}  device: {device}")

    models, missing = load_models(cfgs, args.models, args.seeds, args.ckpt_dir, device, T, len(mods))
    if missing:
        print(f"missing {len(missing)} checkpoint(s), e.g. {missing[0]}")
    if not models:
        sys.exit("no checkpoints loaded -- check --ckpt-dir")
    print(f"loaded {len(models)} checkpoints: " + ", ".join(
        f"{SHORT[k]}x{sum(1 for (kk, _) in models if kk == k)}" for k in MODEL_ORDER if any(kk == k for kk, _ in models)))

    ctx = Ctx(models, cfgs, device, args.batch_size, y, hi, len(mods))
    R, confs = Results(), {}
    run_base(ctx, R, conds, confs)
    if not quick and not args.skip_verify:
        if not verify_against_reference(R, args.reference):
            sys.exit(2)
    elif quick:
        print("[verify] skipped in quick mode")

    r = frame_rms(clean)
    target_rms = float(r.median())
    q = torch.quantile(r, torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0])).tolist()
    print(f"clean per-frame RMS  min {q[0]:.4g}  p5 {q[1]:.4g}  median {q[2]:.4g}  p95 {q[3]:.4g}  max {q[4]:.4g}"
          f"   (a narrow range means frames are already power-normalised)")

    for e in args.experiments:
        t1 = time.time()
        if e == "p1":
            run_p1(ctx, R, clean, conds)
        elif e == "p2":
            run_p2(ctx, R, clean, args.angle_step)
        elif e == "p3":
            run_p3(ctx, R, clean)
        elif e == "p4":
            run_p4(ctx, R, clean, gen)
        elif e == "p5":
            run_p5(ctx, R, conds, gen)
        elif e == "p7":
            run_p7(ctx, R, conds, target_rms)
        print(f"{e} done in {time.time() - t1:.0f}s" if e != "p6" else "p6 (confusions) computed with the baseline pass")

    identity_checks(R)
    n_seeds = len({s for _, s in models})
    summary = summarize(R, args, mods, confs if "p6" in args.experiments else {})
    header = (f"Phase 0 diagnostics | {len(models)} checkpoints | {N} test frames | seeds {sorted({s for _, s in models})}"
              + (" | QUICK MODE" if quick else ""))
    text = header + "\n" + "=" * len(header) + "\n\n" + summary
    print("\n" + text)
    with open(os.path.join(args.out_dir, "phase0_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    write_long_csv(R, os.path.join(args.out_dir, "phase0_long.csv"))
    with open(os.path.join(args.out_dir, "phase0_raw.json"), "w") as f:
        json.dump({"args": vars(args), "target_rms": target_rms, "results": R.to_jsonable()}, f, indent=1)
    if "p6" in args.experiments:
        run_p6_outputs(R, confs, mods, args.out_dir)
    if not args.no_plots:
        make_figures(R, args.out_dir, n_seeds)
    print(f"\nwrote results to {args.out_dir}/  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
