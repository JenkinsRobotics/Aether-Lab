"""
UNIVERSAL PERCEPTRON MODULE DEMO 14 - TRINARY PAIR-MONITORS & THE STANDARDIZED SPECIALIST STACK COLUMN

Two linked experiments extending Demo 13 (pair_monitor.py) and testing the user's "Standardized Specialist
Stack Column" architecture (GOALS.md §5 Specialist Roles + demo_24 DESIGN.md 6-layer cortical column):

PART 1 - Closing the Trinary (-1/0/+1) Pair-Monitor Gap (Direct follow-up to Demo 13)
    Demo 13's crude post-hoc trinary rounding (1 global scale) dropped OOD AUROC ~5 pts (92% -> 86-87%).
    Here we test, on the exact same frozen 0-9 networks (step & JR-BitNet), purely unsupervised (0 labels, 0 OOD):
      1. Post-hoc trinary (1 global scale)           [Demo 13 baseline]
      2. Post-hoc trinary (per-neuron row scale)     [-1/0/+1 add-only, 1 scale/row]
      3. Trained trinary L2/3 (1 global scale)       [STE -1/0/+1, zero diagonal, MSE on clean train]
      4. Trained trinary L2/3 (per-neuron scale)     [STE -1/0/+1, zero diagonal, 1 scale/row]
      5. Float precision upper bound                 [full float64 W_pred reference]

PART 2 - Standardized Specialist Stack Column (2 stacked columns: Col 1 [784->128] -> Col 2 [128->64->10])
    Every column has the exact same reusable 6-layer cortical blueprint, built from -1/0/+1 trinary weights:
      L4   Sensory / content encoder   : transforms column input x_in -> representation z
      L2/3 Lateral trinary pair-monitor: trained -1/0/+1 zero-diag peer predictor -> lateral surprise + healing + pair memory
      L6   Top-down trinary replay     : trained -1/0/+1 decoder z -> x_hat -> replay surprise + top-down occlusion fill-in
      L5   Output / adaptive highway   : Col 1 fast 1-hop exit (gated by confidence AND L1 surprise); Col 2 final readout
      L1   Modulator / knowing gate    : z-scored fusion of (L2/3 + L6) surprise across stacked columns (calibrated on clean train ONLY)

    Head-to-head comparison of 6 architectures (same 784->128->64->10 capacity, official MNIST 54k/6k/10k):
      0. Bare JR-BitNet MLP                   (no column layers; Softmax MSP baseline)
      1. Homogeneous `step` Column Stack      (L4=step, L2/3=trinary on step, L6=trinary)
      2. Homogeneous `JR-BitNet` Column Stack (L4=ReLU, L2/3=trinary on RAW ReLU - shows naive homogeneous trap!)
      3. Homogeneous `TrinaryIO` Column Stack (L4=band -1/0/+1, L2/3=trinary on band, L6=trinary)
      4. Mixed Specialist Column (BitNet L4)  (L4=JR-BitNet, L2/3=trinary on L4 norm/bin, L6=trinary replay, L5=gated highway, L1=modulator)
      5. Mixed Specialist Column (b1.58 L4)   (L4=JR-BitNet-b1.58 integer, L2/3=trinary on L4 norm/bin, L6=trinary replay, L5/L1)

    Measured honestly across 6 axes (all thresholds/healing gains tuned on val ONLY; test scored once):
      A. Clean 0-9 accuracy + 2-bit trinary memory footprint (kB)
      B. OOD & Contradiction Detection (5 OOD sets: Shuffled, Fashion, EMNIST Letters, Upside-Down, Chimeras) + L2/3 vs L6 vs Col1 vs Col2 ablation
      C. Zero-Shot Occlusion & Lesion Healing (L2/3 lateral alone vs L2/3 + L6 top-down replay + L1-triggered clean-digit safety check)
      D. Surprise-Gated Adaptive Highway (accuracy, % skipping Col 2, and % of OOD safely blocked from fast exit!)
      E. Continual Learning (frozen 0-9 -> unseen EMNIST A-J: 0% forgetting + L1-routed zero-replay joint 20-class accuracy)

    python3 "Universal Perceptron/Module Demos/demo_14_specialist_column/specialist_column.py"
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "Universal Bio-Perceptron").exists()), Path(__file__).resolve().parents[2])
sys.path[:0] = [
    str(ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron"),
    str(ROOT / "Archive" / "legacy_demos" / "demo_1_handwritten_digits"),
    str(HERE.parent / "demo_13_pair_monitor"),
]
import universal_neuron as U  # noqa: E402
import pair_monitor as PM  # noqa: E402

torch.set_num_threads(8)


# =============================================================================
# Reusable Trinary (-1 / 0 / +1) Specialist Column Primitives
# =============================================================================

def trinarize_matrix(W, per_row=False, zero_diag=False):
    """Post-hoc BitNet absmean trinary quantization (-1 / 0 / +1 with scale per-row or global)."""
    W = W.clone().double()
    if zero_diag:
        W.fill_diagonal_(0.0)
    if per_row:
        denom = max(W.shape[1] - (1 if zero_diag else 0), 1)
        s = (W.abs().sum(1, keepdim=True) / denom).clamp(min=1e-6)
    else:
        denom = max(W.numel() - (W.shape[0] if zero_diag else 0), 1)
        s = (W.abs().sum() / denom).clamp(min=1e-6)
    Wt = (W / s).round().clamp(-1, 1) * s
    if zero_diag:
        Wt.fill_diagonal_(0.0)
    return Wt


class TrinaryPeerMonitor(nn.Module):
    """Layer 2/3: trained trinary (-1 / 0 / +1) zero-diagonal peer predictor (add-only weights)."""

    def __init__(self, d, per_row=True):
        super().__init__()
        self.d = d
        self.per_row = per_row
        self.raw = nn.Parameter(torch.randn(d, d) * (0.05 / math.sqrt(d)))
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("mask", 1.0 - torch.eye(d))

    def weight_tri(self):
        w = self.raw * self.mask
        if self.per_row:
            s = (w.abs().sum(1, keepdim=True) / max(self.d - 1, 1)).clamp(min=1e-5)
        else:
            s = (w.abs().sum() / max(self.d * (self.d - 1), 1)).clamp(min=1e-5)
        q = (w / s).round().clamp(-1, 1) * self.mask
        return w + (q * s - w).detach()

    def forward(self, h):
        return F.linear(h, self.weight_tri(), self.bias)

    @torch.no_grad()
    def sparsity(self):
        w = self.weight_tri()
        return float((w == 0).float().mean())


class TrinaryReplay(nn.Module):
    """Layer 6: trained trinary (-1 / 0 / +1) top-down decoder predicting column input from L4 code."""

    def __init__(self, d_code, d_in, per_row=True, sigmoid_out=False):
        super().__init__()
        self.d_code, self.d_in = d_code, d_in
        self.per_row = per_row
        self.sigmoid_out = sigmoid_out
        self.raw = nn.Parameter(torch.randn(d_in, d_code) * (1.0 / math.sqrt(d_code)))
        self.bias = nn.Parameter(torch.zeros(d_in))

    def weight_tri(self):
        w = self.raw
        s = (w.abs().mean(1, keepdim=True) if self.per_row else w.abs().mean()).clamp(min=1e-5)
        q = (w / s).round().clamp(-1, 1)
        return w + (q * s - w).detach()

    def forward(self, z):
        y = F.linear(z, self.weight_tri(), self.bias)
        return torch.sigmoid(y) if self.sigmoid_out else y


def train_trinary_peer(H_tr, per_row=True, epochs=18, lr=5e-4, seed=0):
    """Train L2/3 trinary peer predictor unsupervised on clean hidden vectors H_tr (0 labels)."""
    torch.manual_seed(seed)
    H = H_tr.float()
    d = H.shape[1]
    mod = TrinaryPeerMonitor(d, per_row=per_row)
    with torch.no_grad():
        mod.bias.copy_(H.mean(0))
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(H)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for idx in perm.split(256):
            xb = H[idx]
            loss = F.mse_loss(mod(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def train_trinary_replay(Z_tr, X_tr, per_row=True, sigmoid_out=False, epochs=12, lr=8e-3, seed=0):
    """Train L6 trinary top-down replay decoder unsupervised (predict X_tr from L4 code Z_tr)."""
    torch.manual_seed(seed)
    Z, X = Z_tr.float(), X_tr.float()
    mod = TrinaryReplay(Z.shape[1], X.shape[1], per_row=per_row, sigmoid_out=sigmoid_out)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(Z)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for idx in perm.split(256):
            pred = mod(Z[idx])
            loss = F.mse_loss(pred, X[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def l2_norm(H):
    return H / H.norm(dim=1, keepdim=True).clamp(min=1e-6)


# =============================================================================
# PART 1: Closing the Trinary (-1/0/+1) Pair-Monitor Gap
# =============================================================================

def run_part1(mnist_data, ood_sets):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = mnist_data
    print("=" * 94)
    print("PART 1: CLOSING THE TRINARY (-1 / 0 / +1) PAIR-MONITOR GAP (unsupervised, 0 labels, 0 OOD)")
    print("=" * 94)

    out = {}
    for label, setting in [("step", "Trinary In, Perceptron (step)"), ("JR-BitNet", "JR-BitNet")]:
        net, _, _ = PM.train_base(setting, X_tr, y_tr, X_va, y_va, n_out=10, epochs=10, seed=0)
        h1_tr, h2_tr, lg_tr = PM.extract(net, X_tr)
        H_tr = torch.cat([h1_tr, h2_tr], dim=1)
        mon = PM.PairMonitor(h1_tr, h2_tr, lg_tr)

        # Evaluate on scale-invariant views:
        #   - for step: binary firing == H (and L2-normalized H / ||H||)
        #   - for JR-BitNet: both binary firing (h > 0) AND L2-normalized (h / ||h||)
        views = [("L2-Norm (h/||h||)", l2_norm)]
        if label == "JR-BitNet":
            views.insert(0, ("BinFire (h>0)", lambda H: (H > 0).float()))

        out[label] = {}
        print(f"\n  Base network: {setting}")
        for vname, vfn in views:
            V_tr = vfn(H_tr).double()
            mu_v = V_tr.mean(0)
            Vc = V_tr - mu_v
            Sig_v = (Vc.T @ Vc) / len(V_tr)
            _, W_flt = mon.precision(Sig_v, lam=0.05)

            W_tri_glob = trinarize_matrix(W_flt, per_row=False, zero_diag=True)
            W_tri_row = trinarize_matrix(W_flt, per_row=True, zero_diag=True)

            t0 = time.time()
            peer_glob = train_trinary_peer(V_tr, per_row=False, epochs=20, lr=5e-4, seed=0)
            peer_row = train_trinary_peer(V_tr, per_row=True, epochs=20, lr=5e-4, seed=0)
            t_tr = time.time() - t0

            def eval_view(X):
                h1, h2, lg = PM.extract(net, X)
                V = vfn(torch.cat([h1, h2], dim=1)).double()
                msp = 1.0 - lg.softmax(1).max(1).values.double()
                err_flt = ((V - (mu_v + (V - mu_v) @ W_flt.T)) ** 2).sum(1)
                err_pg = ((V - (mu_v + (V - mu_v) @ W_tri_glob.T)) ** 2).sum(1)
                err_pr = ((V - (mu_v + (V - mu_v) @ W_tri_row.T)) ** 2).sum(1)
                with torch.no_grad():
                    Vf = V.float()
                    err_tg = ((Vf - peer_glob(Vf)) ** 2).sum(1).double()
                    err_tr = ((Vf - peer_row(Vf)) ** 2).sum(1).double()
                return {
                    "Softmax MSP": msp,
                    "PostHoc Tri(glob)": err_pg,
                    "PostHoc Tri(row)": err_pr,
                    "Trained Tri(glob)": err_tg,
                    "Trained Tri(row)": err_tr,
                    "Float Precision": err_flt,
                }

            id_s = eval_view(X_te)
            methods = list(id_s.keys())
            aucs = {m: [] for m in methods}
            fprs = {m: [] for m in methods}
            per_ood = {}
            for oname, Xo in ood_sets.items():
                os = eval_view(Xo)
                per_ood[oname] = {}
                for m in methods:
                    a, f = PM.exact_auroc(id_s[m], os[m])
                    aucs[m].append(a)
                    fprs[m].append(f)
                    per_ood[oname][m] = {"auroc": a, "fpr95": f}

            print(f"    View: {vname} (trained trinary monitors in {t_tr:.1f}s; zero-weight sparsity={100*peer_row.sparsity():.1f}%)")
            print("      " + f"{'Method':20s} | {'Mean AUROC':>10s} | {'Mean FPR@95':>11s} | {'Shuffled':>8s} | {'Fashion':>8s} | {'Letters':>8s} | {'UpsideDn':>8s} | {'Chimera':>8s}")
            summary = {}
            for m in methods:
                ma, mf = float(np.mean(aucs[m])), float(np.mean(fprs[m]))
                summary[m] = {"mean_auroc": ma, "mean_fpr95": mf}
                vals = [per_ood[k][m]["auroc"] for k in ood_sets]
                print(
                    f"      {m:20s} | {100*ma:9.2f}% | {100*mf:10.2f}% | "
                    + " | ".join(f"{100*v:7.2f}%" for v in vals)
                )
            out[label][vname] = {"summary": summary, "per_ood": per_ood}
    return out


# =============================================================================
# PART 2: Standardized Specialist Stack Column (2 Stacked Columns)
# =============================================================================

class StandardColumn:
    """One reusable cortical stack column with all 6 specialist layers built on Universal / trinary ops:
         L4   : Universal Perceptron encoder (d_in -> d_out)
         L2/3 : Trained trinary (-1/0/+1) lateral pair-monitor (peer prediction, surprise, lateral healing)
         L6   : Trained trinary (-1/0/+1) top-down replay decoder (d_out -> d_in: replay surprise + fill-in)
         L5   : Optional fast 1-hop highway readout (for early exit from lower columns)
         L1   : Calibrated local surprise statistics (mean/std on clean train ONLY — zero OOD leakage)
    """

    def __init__(self, l4_layer, d_in, d_out, l23_mode="norm", l6_sigmoid=False, is_step_like=False):
        self.l4 = l4_layer
        self.d_in, self.d_out = d_in, d_out
        self.l23_mode = l23_mode        # "raw" (naive ReLU), "norm" (h/||h||), "bin" (h>0), "native" (step/band)
        self.l6_sigmoid = l6_sigmoid
        self.is_step_like = is_step_like
        self.l23 = None                 # TrinaryPeerMonitor (trained -1/0/+1, per-row scale)
        self.l23_heal = None            # TrinaryPeerMonitor operating directly in L4 space for healing
        self.l6 = None                  # TrinaryReplay (trained -1/0/+1, per-row scale)
        self.l5_W = None                # Optional 1-hop trinary/cov highway W
        self.l5_b = None
        self.stats = {}                 # Clean-train calibration for L1 modulator

    @torch.no_grad()
    def encode(self, x):
        z, _ = self.l4(x, None)
        return z

    def view_l23(self, z):
        if self.l23_mode == "norm":
            return l2_norm(z)
        if self.l23_mode == "bin":
            return (z > 0).float()
        return z

    def fit_local(self, X_in_tr, Z_tr, logits_tr=None, seed=0):
        """Purely local, unsupervised fitting of L2/3 (pairs), L6 (replay), L5 (highway), L1 (baseline stats)."""
        V_tr = self.view_l23(Z_tr)
        lr_v = 5e-4 if self.l23_mode in ("norm", "bin") else 1e-3
        self.l23 = train_trinary_peer(V_tr, per_row=True, epochs=20, lr=lr_v, seed=seed)
        # Healing operates in L4's native value space (for norm/bin modes, keep a native trinary peer predictor too)
        if self.l23_mode in ("raw", "native"):
            self.l23_heal = self.l23
        else:
            self.l23_heal = train_trinary_peer(Z_tr, per_row=True, epochs=18, lr=1e-3, seed=seed + 10)

        # Layer 6 top-down replay: predict column input X_in from L4 representation Z_tr
        X_target = X_in_tr if self.l6_sigmoid else l2_norm(X_in_tr)
        lr_6 = 2e-3 if self.l6_sigmoid else 5e-4
        self.l6 = train_trinary_replay(Z_tr, X_target, per_row=True, sigmoid_out=self.l6_sigmoid, epochs=15, lr=lr_6, seed=seed + 20)

        # Optional Layer 5 fast highway (unsupervised co-firing between L4 and base's own logits, 0 labels!)
        if logits_tr is not None:
            Zd = Z_tr.double()
            mu = Zd.mean(0)
            Zc = Zd - mu
            S = (Zc.T @ Zc) / len(Zc)
            lam = 0.05 * S.diagonal().mean().clamp(min=1e-6)
            Lg = logits_tr.double()
            mu_lg = Lg.mean(0)
            S_zy = (Zc.T @ (Lg - mu_lg)) / len(Zc)
            W = torch.linalg.solve(S + lam * torch.eye(self.d_out, dtype=torch.float64), S_zy)
            self.l5_mu = mu.float()
            self.l5_W = W.float()
            self.l5_b = mu_lg.float()
            # Also store a pure trinary version of the L5 highway
            self.l5_W_tri = trinarize_matrix(W, per_row=False, zero_diag=False).float()

        # Calibrate L1 modulator statistics on CLEAN training data ONLY (zero OOD leakage!)
        with torch.no_grad():
            e23 = self.surprise_l23(Z_tr)
            e6 = self.surprise_l6(X_in_tr, Z_tr)
            self.stats = {
                "l23_mu": float(e23.mean()),
                "l23_std": float(e23.std().clamp(min=1e-6)),
                "l6_mu": float(e6.mean()),
                "l6_std": float(e6.std().clamp(min=1e-6)),
            }

    @torch.no_grad()
    def surprise_l23(self, z):
        v = self.view_l23(z)
        return ((v - self.l23(v)) ** 2).sum(1).double()

    @torch.no_grad()
    def surprise_l6(self, x_in, z):
        x_hat = self.l6(z)
        if self.l6_sigmoid:
            # Scale-invariant normalized reconstruction error (prevents brightness bias!)
            err = ((x_in - x_hat) ** 2).sum(1)
            denom = (x_in ** 2).sum(1).clamp(min=1.0)
            return (err / denom).double()
        x_t = l2_norm(x_in)
        return ((x_t - x_hat) ** 2).sum(1).double()

    @torch.no_grad()
    def l1_zscores(self, x_in, z):
        z23 = (self.surprise_l23(z) - self.stats["l23_mu"]) / self.stats["l23_std"]
        z6 = (self.surprise_l6(x_in, z) - self.stats["l6_mu"]) / self.stats["l6_std"]
        return z23, z6

    @torch.no_grad()
    def highway_logits(self, z, trinary=False):
        W = self.l5_W_tri if trinary else self.l5_W
        return (z - self.l5_mu) @ W + self.l5_b

    @torch.no_grad()
    def heal_lateral(self, z, alpha=0.5, steps=1, boost_only=False):
        h = z.clone()
        for _ in range(steps):
            pred = self.l23_heal(h)
            if self.is_step_like:
                pred = pred.clamp(0.0, 1.0)
            elif self.l23_mode != "native":
                pred = pred.clamp(min=0.0)
            if boost_only:
                h = torch.where(z == 0, (1 - alpha) * h + alpha * pred, h)
            else:
                h = (1 - alpha) * z + alpha * pred
        if self.is_step_like:
            h = (h > 0.5).float()
        return h

    @torch.no_grad()
    def replay(self, z):
        return self.l6(z)


class StackedColumnSystem:
    """Two standardized columns stacked in series: Col 1 (784->128) -> Col 2 (128->64) -> Readout (10)."""

    def __init__(self, name, l4_setting, l23_mode="norm", use_column=True):
        self.name = name
        self.l4_setting = l4_setting
        self.l23_mode = l23_mode
        self.use_column = use_column
        self.base = None
        self.col1 = None
        self.col2 = None

    def fit(self, X_tr, y_tr, X_va, y_va, seed=0):
        self.base, va_acc, tr_s = PM.train_base(self.l4_setting, X_tr, y_tr, X_va, y_va, n_out=10, epochs=10, seed=seed)
        if not self.use_column:
            return va_acc, tr_s
        h1_tr, h2_tr, lg_tr = PM.extract(self.base, X_tr)
        is_step = self.l4_setting == "Trinary In, Perceptron (step)"
        self.col1 = StandardColumn(self.base.l1, 784, 128, l23_mode=self.l23_mode, l6_sigmoid=True, is_step_like=is_step)
        self.col2 = StandardColumn(self.base.l2, 128, 64, l23_mode=self.l23_mode, l6_sigmoid=False, is_step_like=is_step)
        t0 = time.time()
        self.col1.fit_local(X_tr, h1_tr, logits_tr=lg_tr, seed=seed)
        self.col2.fit_local(h1_tr, h2_tr, logits_tr=None, seed=seed + 100)
        return va_acc, tr_s + (time.time() - t0)

    def weight_kb(self):
        """2-bit packed trinary weights + fp16 biases/scales + decimal readout (following Bio-Perceptron Standard 10)."""
        # Base: 784*128 + 128*64 trinary weights (2 bits) + 64*10 fp16 readout + biases
        base_tri = 784 * 128 + 128 * 64
        base_fp16 = 64 * 10 + 128 + 64 + 10
        kb_base = (base_tri * 2 / 8 + base_fp16 * 2) / 1024.0
        if not self.use_column:
            return {"base_kb": kb_base, "column_extra_kb": 0.0, "total_kb": kb_base}
        # Extra column weights: L2/3 (128^2 + 64^2) + L6 (128*784 + 64*128) + L5 highway (128*10), all trinary 2-bit!
        # Plus per-row scales & biases at fp16
        extra_tri = (128 * 128 + 64 * 64) + (128 * 784 + 64 * 128) + (128 * 10)
        extra_fp16 = (128 + 64) * 2 + (784 + 128) * 2 + 10
        kb_extra = (extra_tri * 2 / 8 + extra_fp16 * 2) / 1024.0
        return {"base_kb": kb_base, "column_extra_kb": kb_extra, "total_kb": kb_base + kb_extra}

    @torch.no_grad()
    def evaluate_ood(self, X_te, ood_sets):
        def scores_for(X):
            h1, h2, lg = PM.extract(self.base, X)
            msp = 1.0 - lg.softmax(1).max(1).values.double()
            if not self.use_column:
                return {"L1 (Softmax MSP)": msp}
            c1_23, c1_6 = self.col1.l1_zscores(X, h1)
            c2_23, c2_6 = self.col2.l1_zscores(h1, h2)
            # Clean, zero-OOD-leakage equal z-score fusions for ablation!
            return {
                "Softmax MSP": msp,
                "Col1 L2/3 (pairs)": c1_23,
                "Col1 L6 (replay)": c1_6,
                "Col2 L2/3 (pairs)": c2_23,
                "Col2 L6 (replay)": c2_6,
                "L2/3 only (C1+C2)": c1_23 + c2_23,
                "L6 only (C1+C2)": c1_6 + c2_6,
                "Col1 only (L23+L6)": c1_23 + c1_6,
                "Full L1 (C1+C2 all)": c1_23 + c1_6 + c2_23 + c2_6,
            }

        id_sc = scores_for(X_te)
        methods = list(id_sc.keys())
        per_ood = {}
        avg_auc = {m: [] for m in methods}
        avg_fpr = {m: [] for m in methods}
        for name, Xo in ood_sets.items():
            oo_sc = scores_for(Xo)
            per_ood[name] = {}
            for m in methods:
                a, f = PM.exact_auroc(id_sc[m], oo_sc[m])
                per_ood[name][m] = {"auroc": a, "fpr95": f}
                avg_auc[m].append(a)
                avg_fpr[m].append(f)
        summary = {m: {"auroc": float(np.mean(avg_auc[m])), "fpr95": float(np.mean(avg_fpr[m]))} for m in methods}
        return {"summary": summary, "per_ood": per_ood}

    @torch.no_grad()
    def evaluate_healing(self, X_va, y_va, X_te, y_te):
        clean_acc = float((PM.extract(self.base, X_te)[2].argmax(1) == y_te).float().mean())
        if not self.use_column:
            res = {"clean": clean_acc}
            for k, fn in [
                ("bottom_50", PM.occlude_bottom_half),
                ("center_12", PM.occlude_center_box),
                ("drop_60", PM.occlude_pixel_drop),
            ]:
                acc = float((PM.extract(self.base, fn(X_te))[2].argmax(1) == y_te).float().mean())
                res[k] = {"raw": acc, "l23_only": acc, "l23_plus_l6": acc}
            # 40% h1 lesion
            h1_te, _, _ = PM.extract(self.base, X_te)
            g = torch.Generator().manual_seed(12)
            mask = (torch.rand(h1_te.shape, generator=g) >= 0.40).float()
            acc_les = float((self.base.from_h1(h1_te * mask)[1].argmax(1) == y_te).float().mean())
            res["lesion_40"] = {"raw": acc_les, "l23_only": acc_les, "l23_plus_l6": acc_les}
            res["clean_l1_gated"] = clean_acc
            return res

        # Tune healing hyperparams ONLY on VAL!
        out = {"clean": clean_acc}
        # Calibrate L1 trigger threshold on clean VAL (95th percentile -> at most 5% of clean digits trigger healing)
        h1_cva, h2_cva, _ = PM.extract(self.base, X_va)
        z_cva = sum(self.col1.l1_zscores(X_va, h1_cva)) + sum(self.col2.l1_zscores(h1_cva, h2_cva))
        l1_heal_thr = float(torch.quantile(z_cva, 0.95))

        def run_l23_l6(X_in, cfg_l23, cfg_l6):
            a23, st23, boost23 = cfg_l23
            beta6, loops6, dark_thr = cfg_l6
            x_cur = X_in
            for _ in range(loops6):
                h1 = self.col1.encode(x_cur)
                if a23 > 0:
                    h1 = self.col1.heal_lateral(h1, alpha=a23, steps=st23, boost_only=boost23)
                if beta6 > 0:
                    x_rep = self.col1.replay(h1)
                    if dark_thr > 0:
                        # Top-down fill-in ONLY into silent/missing pixels (no occlusion-location oracle!)
                        x_cur = torch.where(X_in < dark_thr, torch.clamp(X_in + beta6 * x_rep, 0.0, 1.0), X_in)
                    else:
                        x_cur = (1.0 - beta6) * X_in + beta6 * x_rep
            h1_f = self.col1.encode(x_cur)
            if a23 > 0:
                h1_f = self.col1.heal_lateral(h1_f, alpha=a23, steps=st23, boost_only=boost23)
            _, lg = self.base.from_h1(h1_f)
            return lg, x_cur

        saved_cfgs = {}
        for k, fn in [
            ("bottom_50", PM.occlude_bottom_half),
            ("center_12", PM.occlude_center_box),
            ("drop_60", PM.occlude_pixel_drop),
        ]:
            Xva_c, Xte_c = fn(X_va), fn(X_te)
            h1_va, _, lg_va = PM.extract(self.base, Xva_c)
            h1_te, _, lg_te = PM.extract(self.base, Xte_c)
            raw_va = float((lg_va.argmax(1) == y_va).float().mean())
            raw_te = float((lg_te.argmax(1) == y_te).float().mean())

            # Step A: L2/3 lateral healing only (tuned on VAL)
            best_l23, best_v = (0.0, 1, False), raw_va
            for boost in (False, True):
                for steps in (1, 2):
                    for a in (0.2, 0.4, 0.6, 0.8, 1.0):
                        h = self.col1.heal_lateral(h1_va, alpha=a, steps=steps, boost_only=boost)
                        v = float((self.base.from_h1(h)[1].argmax(1) == y_va).float().mean())
                        if v > best_v:
                            best_v, best_l23 = v, (a, steps, boost)
            h1_te_23 = self.col1.heal_lateral(h1_te, alpha=best_l23[0], steps=best_l23[1], boost_only=best_l23[2])
            acc_l23_te = float((self.base.from_h1(h1_te_23)[1].argmax(1) == y_te).float().mean())

            # Step B: L2/3 + L6 Top-Down Replay fill-in (tuned on VAL)
            best_l6, best_v6 = (0.0, 1, 0.05), best_v
            for dark_thr in (0.05, 0.0):
                for loops in (1, 2):
                    for beta in (0.3, 0.5, 0.75, 1.0):
                        lg_v, _ = run_l23_l6(Xva_c, best_l23, (beta, loops, dark_thr))
                        v = float((lg_v.argmax(1) == y_va).float().mean())
                        if v > best_v6:
                            best_v6, best_l6 = v, (beta, loops, dark_thr)
            lg_te_6, _ = run_l23_l6(Xte_c, best_l23, best_l6)
            acc_l6_te = float((lg_te_6.argmax(1) == y_te).float().mean())
            out[k] = {"raw": raw_te, "l23_only": acc_l23_te, "l23_plus_l6": acc_l6_te, "cfg_l6": best_l6}
            saved_cfgs[k] = (best_l23, best_l6)

        # Hidden lesion (40% h1 neurons silenced -> pure L2/3 lateral healing + blind test)
        h1_va0, _, _ = PM.extract(self.base, X_va)
        h1_te0, _, _ = PM.extract(self.base, X_te)
        m_va = (torch.rand(h1_va0.shape, generator=torch.Generator().manual_seed(11)) >= 0.40).float()
        m_te = (torch.rand(h1_te0.shape, generator=torch.Generator().manual_seed(12)) >= 0.40).float()
        h1_val, h1_tel = h1_va0 * m_va, h1_te0 * m_te
        raw_lv = float((self.base.from_h1(h1_val)[1].argmax(1) == y_va).float().mean())
        raw_lt = float((self.base.from_h1(h1_tel)[1].argmax(1) == y_te).float().mean())
        best_les, best_lv = (0.0, 1, False), raw_lv
        for boost in (False, True):
            for steps in (1, 2, 3):
                for a in (0.3, 0.5, 0.7, 0.9, 1.0):
                    h = self.col1.heal_lateral(h1_val, alpha=a, steps=steps, boost_only=boost)
                    v = float((self.base.from_h1(h)[1].argmax(1) == y_va).float().mean())
                    if v > best_lv:
                        best_lv, best_les = v, (a, steps, boost)
        h_te_les = self.col1.heal_lateral(h1_tel, alpha=best_les[0], steps=best_les[1], boost_only=best_les[2])
        acc_les_te = float((self.base.from_h1(h_te_les)[1].argmax(1) == y_te).float().mean())
        out["lesion_40"] = {"raw": raw_lt, "l23_only": acc_les_te, "l23_plus_l6": acc_les_te}

        # Clean-digit safety check: what happens if L1-triggered healing (using bottom_50 loop) runs on CLEAN digits?
        h1_cte, h2_cte, lg_cte = PM.extract(self.base, X_te)
        z_cte = sum(self.col1.l1_zscores(X_te, h1_cte)) + sum(self.col2.l1_zscores(h1_cte, h2_cte))
        trig = z_cte > l1_heal_thr
        lg_healed_all, _ = run_l23_l6(X_te, *saved_cfgs["bottom_50"])
        lg_safe = torch.where(trig[:, None], lg_healed_all, lg_cte)
        out["clean_l1_gated"] = float((lg_safe.argmax(1) == y_te).float().mean())
        out["clean_trigger_rate"] = float(trig.float().mean())
        return out

    @torch.no_grad()
    def evaluate_highway(self, X_va, y_va, X_te, y_te, ood_sets):
        if not self.use_column:
            acc = float((PM.extract(self.base, X_te)[2].argmax(1) == y_te).float().mean())
            return {
                "acc": acc,
                "frac_skip_col2": 0.0,
                "trinary_1hop_acc": acc,
                "ood_blocked_conf_only": 0.0,
                "ood_blocked_l1_gated": 0.0,
            }
        h1_va, _, lg_va = PM.extract(self.base, X_va)
        h1_te, _, lg_te = PM.extract(self.base, X_te)
        full_va = float((lg_va.argmax(1) == y_va).float().mean())

        # Col 1 L5 highway logits + Col 1 L1 surprise (computed BEFORE Col 2 even runs!)
        s_va = self.col1.highway_logits(h1_va, trinary=False)
        s_te = self.col1.highway_logits(h1_te, trinary=False)
        tri_1hop = float((self.col1.highway_logits(h1_te, trinary=True).argmax(1) == y_te).float().mean())

        c1_z_va = sum(self.col1.l1_zscores(X_va, h1_va))
        c1_z_te = sum(self.col1.l1_zscores(X_te, h1_te))
        # Block fast exit whenever Col 1 L1 surprise is above the 92nd percentile of clean val digits!
        surp_thr = float(torch.quantile(c1_z_va, 0.92))

        m_va = s_va.topk(2, dim=1).values
        margin_va = m_va[:, 0] - m_va[:, 1]
        m_te = s_te.topk(2, dim=1).values
        margin_te = m_te[:, 0] - m_te[:, 1]

        best_tau = float("inf")
        for q in np.linspace(0.05, 0.95, 37):
            tau = float(torch.quantile(margin_va, float(q)))
            fast = (margin_va >= tau) & (c1_z_va <= surp_thr)
            pred = torch.where(fast, s_va.argmax(1), lg_va.argmax(1))
            if float((pred == y_va).float().mean()) >= full_va - 0.0025:
                best_tau = tau
                break
        fast_te = (margin_te >= best_tau) & (c1_z_te <= surp_thr)
        pred_te = torch.where(fast_te, s_te.argmax(1), lg_te.argmax(1))
        acc_te = float((pred_te == y_te).float().mean())

        # Safety check: what fraction of OOD inputs are BLOCKED from falsely taking the fast highway?
        blocked_conf_only, blocked_l1_gated = [], []
        for Xo in ood_sets.values():
            h1_o, _, _ = PM.extract(self.base, Xo)
            s_o = self.col1.highway_logits(h1_o, trinary=False)
            mo = s_o.topk(2, dim=1).values
            marg_o = mo[:, 0] - mo[:, 1]
            c1_zo = sum(self.col1.l1_zscores(Xo, h1_o))
            blocked_conf_only.append(float((marg_o < best_tau).float().mean()))
            blocked_l1_gated.append(float(((marg_o < best_tau) | (c1_zo > surp_thr)).float().mean()))

        return {
            "acc": acc_te,
            "frac_skip_col2": float(fast_te.float().mean()),
            "trinary_1hop_acc": tri_1hop,
            "ood_blocked_conf_only": float(np.mean(blocked_conf_only)),
            "ood_blocked_l1_gated": float(np.mean(blocked_l1_gated)),
        }

    @torch.no_grad()
    def evaluate_continual(self, X_old_tr, y_old_tr, X_old_te, y_old_te, X_new_tr, y_new_tr, X_new_te, y_new_te):
        """Frozen 0-9 -> unseen EMNIST A-J (0% old forgetting!) + zero-replay L1-routed joint 20-class accuracy."""
        h1_otr, h2_otr, lg_otr = PM.extract(self.base, X_old_tr)
        h1_ote, h2_ote, lg_ote = PM.extract(self.base, X_old_te)
        h1_ntr, h2_ntr, _ = PM.extract(self.base, X_new_tr)
        h1_nte, h2_nte, lg_nte = PM.extract(self.base, X_new_te)

        old_acc = float((lg_ote.argmax(1) == y_old_te).float().mean())
        mon = PM.PairMonitor(h1_otr, h2_otr, lg_otr)
        pi, pj = PM.select_monitored_pairs(mon, max_h1_pairs=1024)

        def feats(h1, h2):
            H = torch.cat([h1, h2], dim=1)
            Z, P = PM.build_pair_features(H, mon.mu, mon.std, pi, pj, mon.R)
            Zn = Z / Z.norm(dim=1, keepdim=True).clamp(min=1e-8)
            Pn = P / P.norm(dim=1, keepdim=True).clamp(min=1e-8)
            return Zn, torch.cat([Zn, Pn], dim=1)

        Z_ntr, ZP_ntr = feats(h1_ntr, h2_ntr)
        Z_nte, ZP_nte = feats(h1_nte, h2_nte)
        _, ZP_ote = feats(h1_ote, h2_ote)

        W1, b1 = PM.fit_ridge_slot(Z_ntr, y_new_tr, 10, lam=10.0)
        W2, b2 = PM.fit_ridge_slot(ZP_ntr, y_new_tr, 10, lam=50.0)
        new_1st = float(((Z_nte @ W1 + b1).argmax(1) == y_new_te).float().mean())
        new_2nd = float(((ZP_nte @ W2 + b2).argmax(1) == y_new_te).float().mean())

        # Zero-replay Joint 20-class routing via Column's L1 gate (or Softmax MSP for Bare MLP)
        def gate_s(X, h1, h2, lg):
            if not self.use_column:
                return 1.0 - lg.softmax(1).max(1).values.double()
            return sum(self.col1.l1_zscores(X, h1)) + sum(self.col2.l1_zscores(h1, h2))

        g_otr = gate_s(X_old_tr[:5000], h1_otr[:5000], h2_otr[:5000], lg_otr[:5000])
        g_ntr = gate_s(X_new_tr[:5000], h1_ntr[:5000], h2_ntr[:5000], PM.extract(self.base, X_new_tr[:5000])[2])
        g_ote = gate_s(X_old_te, h1_ote, h2_ote, lg_ote)
        g_nte = gate_s(X_new_te, h1_nte, h2_nte, lg_nte)

        cands = torch.quantile(torch.cat([g_otr, g_ntr]), torch.linspace(0.1, 0.9, 41, dtype=torch.float64))
        best_th, best_r = float(cands[0]), -1.0
        for th in cands:
            r = 0.5 * float((g_otr <= th).float().mean()) + 0.5 * float((g_ntr > th).float().mean())
            if r > best_r:
                best_r, best_th = r, float(th)

        y_joint = torch.cat([y_old_te, y_new_te + 10])
        g_joint = torch.cat([g_ote, g_nte])
        pred_old = torch.cat([lg_ote.argmax(1), lg_nte.argmax(1)])
        ZP_joint = torch.cat([ZP_ote, ZP_nte], dim=0)
        pred_new = (ZP_joint @ W2 + b2).argmax(1) + 10
        pred_routed = torch.where(g_joint <= best_th, pred_old, pred_new)
        joint_acc = float((pred_routed == y_joint).float().mean())
        gate_auc, _ = PM.exact_auroc(g_ote, g_nte)

        return {
            "old_0_9": old_acc,
            "new_aj_1st": new_1st,
            "new_aj_pair": new_2nd,
            "zero_replay_joint_20": joint_acc,
            "l1_gate_auroc": gate_auc,
        }


def run_part2(mnist_data, ood_sets, emnist_data):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = mnist_data
    (Xe_tr, ye_tr), (Xe_te, ye_te) = emnist_data
    m_tr, m_te = ye_tr < 10, ye_te < 10
    X_aj_tr, y_aj_tr = Xe_tr[m_tr], ye_tr[m_tr]
    X_aj_te, y_aj_te = Xe_te[m_te], ye_te[m_te]

    print("\n" + "=" * 94)
    print("PART 2: STANDARDIZED SPECIALIST STACK COLUMN (Col 1 [784->128] -> Col 2 [128->64->10])")
    print("=" * 94)

    configs = [
        ("Bare JR-BitNet MLP", "JR-BitNet", "raw", False),
        ("Homo-Step Column", "Trinary In, Perceptron (step)", "native", True),
        ("Homo-BitNet Column (raw)", "JR-BitNet", "raw", True),
        ("Homo-TrinaryIO Column", "TrinaryIO", "native", True),
        ("Specialist Col (BitNet+BinL23)", "JR-BitNet", "bin", True),
        ("Specialist Col (BitNet+NormL23)", "JR-BitNet", "norm", True),
        ("Specialist Col (b1.58+NormL23)", "JR-BitNet-b1.58", "norm", True),
    ]

    results = {}
    best_sys = None
    for name, l4_set, l23_mode, use_col in configs:
        sys_col = StackedColumnSystem(name, l4_set, l23_mode=l23_mode, use_column=use_col)
        va_acc, sec = sys_col.fit(X_tr, y_tr, X_va, y_va, seed=0)
        kb = sys_col.weight_kb()
        ood = sys_col.evaluate_ood(X_te, ood_sets)
        heal = sys_col.evaluate_healing(X_va, y_va, X_te, y_te)
        hwy = sys_col.evaluate_highway(X_va, y_va, X_te, y_te, ood_sets)
        cont = sys_col.evaluate_continual(X_tr, y_tr, X_te, y_te, X_aj_tr, y_aj_tr, X_aj_te, y_aj_te)

        key_ood = "Full L1 (C1+C2 all)" if use_col else "L1 (Softmax MSP)"
        res = {
            "setting": l4_set,
            "l23_mode": l23_mode,
            "fit_s": sec,
            "memory": kb,
            "clean_acc": heal["clean"],
            "ood": ood,
            "ood_headline": ood["summary"][key_ood],
            "healing": heal,
            "highway": hwy,
            "continual": cont,
        }
        results[name] = res
        if name == "Specialist Col (b1.58+NormL23)":
            best_sys = sys_col

        print(
            f"\n  [{name}] ({sec:.1f}s | {kb['total_kb']:.1f} kB = {kb['base_kb']:.1f} base + {kb['column_extra_kb']:.1f} col)"
        )
        print(
            f"    Clean 0-9: {100*heal['clean']:5.2f}% (L1-safe: {100*heal['clean_l1_gated']:5.2f}%)  |  "
            f"OOD Mean AUROC: {100*res['ood_headline']['auroc']:5.2f}% (FPR@95: {100*res['ood_headline']['fpr95']:5.2f}%)"
        )
        if use_col:
            s = ood["summary"]
            print(
                f"    OOD Ablation -> MSP {100*s['Softmax MSP']['auroc']:5.2f}% | "
                f"L2/3 only {100*s['L2/3 only (C1+C2)']['auroc']:5.2f}% | "
                f"L6 replay only {100*s['L6 only (C1+C2)']['auroc']:5.2f}% | "
                f"Col1 only {100*s['Col1 only (L23+L6)']['auroc']:5.2f}% | "
                f"Full L1 (C1+C2) {100*s['Full L1 (C1+C2 all)']['auroc']:5.2f}% "
                f"(FPR@95 {100*s['Full L1 (C1+C2 all)']['fpr95']:4.1f}%)"
            )
            print(
                f"    OOD per set  -> "
                + " | ".join(f"{k.split()[0]} {100*ood['per_ood'][k][key_ood]['auroc']:5.2f}%" for k in ood_sets)
            )
        print(
            f"    Healing      -> Bot50: {100*heal['bottom_50']['raw']:4.1f} -> {100*heal['bottom_50']['l23_only']:4.1f} (L23) -> {100*heal['bottom_50']['l23_plus_l6']:4.1f}% (L23+L6) | "
            f"Ctr12: {100*heal['center_12']['raw']:4.1f} -> {100*heal['center_12']['l23_only']:4.1f} -> {100*heal['center_12']['l23_plus_l6']:4.1f}% | "
            f"Drop60: {100*heal['drop_60']['raw']:4.1f} -> {100*heal['drop_60']['l23_only']:4.1f} -> {100*heal['drop_60']['l23_plus_l6']:4.1f}% | "
            f"Les40: {100*heal['lesion_40']['raw']:4.1f} -> {100*heal['lesion_40']['l23_only']:4.1f}%"
        )
        print(
            f"    Highway L5   -> Acc {100*hwy['acc']:5.2f}% ({100*hwy['frac_skip_col2']:4.1f}% skip Col2; "
            f"OOD blocked: conf-only {100*hwy['ood_blocked_conf_only']:4.1f}% -> L1-gated {100*hwy['ood_blocked_l1_gated']:4.1f}%)"
        )
        print(
            f"    Continual A-J-> New A-J {100*cont['new_aj_pair']:5.1f}% (0% forget) | "
            f"Zero-replay Joint 20-cls {100*cont['zero_replay_joint_20']:5.1f}% (L1 gate AUROC {100*cont['l1_gate_auroc']:5.1f}%)"
        )

    return results, best_sys


# =============================================================================
# Visual Diagnostic Report (including real L6 Top-Down Replays!)
# =============================================================================

def make_plot(p1_res, p2_res, best_sys, X_te, y_te, ood_sets):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=140)
    fig.suptitle(
        "Demo 14: Trained Trinary (-1/0/+1) Pair-Monitors & Standardized Specialist Stack Columns",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Part 1 - Closing the Trinary Gap (AUROC & FPR@95 on JR-BitNet L2-Norm)
    ax = axes[0, 0]
    s1 = p1_res["JR-BitNet"]["L2-Norm (h/||h||)"]["summary"]
    ms = ["Softmax MSP", "PostHoc Tri(glob)", "PostHoc Tri(row)", "Trained Tri(glob)", "Trained Tri(row)", "Float Precision"]
    lbls = ["Softmax\nMSP", "PostHoc\nTri(glob)", "PostHoc\nTri(row)", "Trained\nTri(glob)", "Trained\nTri(row)", "Float\nUpper"]
    x = np.arange(len(ms))
    aucs = [100 * s1[m]["mean_auroc"] for m in ms]
    cols = ["#888888", "#dd6655", "#ee9955", "#5588cc", "#22aa77", "#334466"]
    bars = ax.bar(x, aucs, color=cols)
    for b, v in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("Mean OOD AUROC (%)")
    ax.set_ylim(70, 99)
    ax.set_title("1. Closing the Trinary (-1/0/+1) Gap (JR-BitNet)")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Part 2 - Column Architecture Scoreboard (Clean vs OOD AUROC vs Joint 20-Class)
    ax = axes[0, 1]
    names = [
        ("Bare JR-BitNet MLP", "Bare\nMLP"),
        ("Homo-Step Column", "Homo\nStep"),
        ("Homo-BitNet Column (raw)", "Homo\nBitNet(raw)"),
        ("Homo-TrinaryIO Column", "Homo\nTriIO"),
        ("Specialist Col (BitNet+BinL23)", "Spec.\nBitNet+Bin"),
        ("Specialist Col (BitNet+NormL23)", "Spec.\nBitNet+Norm"),
        ("Specialist Col (b1.58+NormL23)", "Spec.\nb1.58+Norm"),
    ]
    x = np.arange(len(names))
    w = 0.26
    c_acc = [100 * p2_res[k]["clean_acc"] for k, _ in names]
    o_auc = [100 * p2_res[k]["ood_headline"]["auroc"] for k, _ in names]
    j_acc = [100 * p2_res[k]["continual"]["zero_replay_joint_20"] for k, _ in names]
    ax.bar(x - w, c_acc, w, label="Clean 0-9 Acc", color="#4477bb")
    ax.bar(x, o_auc, w, label="OOD Mean AUROC", color="#22aa77")
    ax.bar(x + w, j_acc, w, label="0-Replay Joint 20-cls", color="#dd8833")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in names], fontsize=7.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(60, 102)
    ax.set_title("2. Homogeneous vs Specialist Stack Columns")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: OOD Layer Ablation inside Winning Specialist Column (b1.58+NormL23)
    ax = axes[0, 2]
    ab = p2_res["Specialist Col (b1.58+NormL23)"]["ood"]["summary"]
    ab_keys = [
        ("Softmax MSP", "Softmax\nMSP", "#888888"),
        ("Col1 L2/3 (pairs)", "Col1\nL2/3", "#6699cc"),
        ("Col2 L2/3 (pairs)", "Col2\nL2/3", "#4477aa"),
        ("L2/3 only (C1+C2)", "L2/3\n(C1+C2)", "#3366aa"),
        ("L6 only (C1+C2)", "L6 Replay\n(C1+C2)", "#cc7744"),
        ("Full L1 (C1+C2 all)", "Full L1\n(L23+L6)", "#22aa77"),
    ]
    x = np.arange(len(ab_keys))
    aucs = [100 * ab[k]["auroc"] for k, _, _ in ab_keys]
    fprs = [100 * ab[k]["fpr95"] for k, _, _ in ab_keys]
    bars = ax.bar(x, aucs, color=[c for _, _, c in ab_keys])
    for b, a, f in zip(bars, aucs, fprs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.4, f"{a:.1f}%\n(FPR {f:.0f})", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in ab_keys], fontsize=8)
    ax.set_ylabel("Mean OOD AUROC (%)")
    ax.set_ylim(75, 104)
    ax.set_title("3. Specialist Column Layer Ablation (All Trinary)")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Top-Down L6 Replay Healing on Occlusions (Winning Specialist Column)
    ax = axes[1, 0]
    h = p2_res["Specialist Col (b1.58+NormL23)"]["healing"]
    scens = [("bottom_50", "Bottom 50%"), ("center_12", "Center 12x12"), ("drop_60", "60% Drop"), ("lesion_40", "40% Lesion")]
    x = np.arange(len(scens))
    w = 0.25
    ax.bar(x - w, [100 * h[k]["raw"] for k, _ in scens], w, label="Raw base", color="#888888")
    ax.bar(x, [100 * h[k]["l23_only"] for k, _ in scens], w, label="L2/3 lateral only", color="#5588cc")
    ax.bar(x + w, [100 * h[k]["l23_plus_l6"] for k, _ in scens], w, label="L2/3 + L6 replay", color="#22aa77")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in scens], fontsize=8.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("4. Zero-Shot Healing: L2/3 Lateral vs L6 Replay")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 5: Real L6 Trinary Top-Down Replays (Clean, Bottom-50% Occluded, Fashion, EMNIST Letter, Shuffled)
    ax = axes[1, 1]
    idx_dig = int((y_te == 8).nonzero(as_tuple=True)[0][1])
    x_clean = X_te[idx_dig : idx_dig + 1]
    x_bot = PM.occlude_bottom_half(x_clean)
    x_fash = ood_sets["Fashion-MNIST"][0:1]
    x_let = ood_sets["EMNIST Letters (A-Z)"][3:4]
    x_shuf = ood_sets["Pixel-Shuffled MNIST"][idx_dig : idx_dig + 1]
    samples = [("Clean '8'", x_clean), ("Bot50 '8'", x_bot), ("Fashion", x_fash), ("Letter", x_let), ("Shuffled", x_shuf)]
    top_row, bot_row = [], []
    with torch.no_grad():
        for _, xs in samples:
            z1 = best_sys.col1.encode(xs)
            xr = best_sys.col1.replay(z1)
            top_row.append(xs.view(28, 28).numpy())
            bot_row.append(xr.view(28, 28).numpy())
    sep_v = np.ones((28, 2)) * 0.4
    r1 = np.concatenate([im for pair in zip(top_row, [sep_v] * 5) for im in pair][:-1], axis=1)
    r2 = np.concatenate([im for pair in zip(bot_row, [sep_v] * 5) for im in pair][:-1], axis=1)
    grid = np.concatenate([r1, np.ones((2, r1.shape[1])) * 0.4, r2], axis=0)
    ax.imshow(grid, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks([14 + 30 * i for i in range(5)])
    ax.set_xticklabels([s[0] for s in samples], fontsize=8)
    ax.set_yticks([14, 44])
    ax.set_yticklabels(["Input x", "L6 Replay"], fontsize=8.5)
    ax.set_title("5. Real Trinary L6 Replays (Input vs Prediction)")

    # Panel 6: OOD-Safety of L5 Early-Exit Highway (Conf-Only vs L1-Surprise-Gated)
    ax = axes[1, 2]
    h_names = [
        ("Homo-Step Column", "Homo\nStep"),
        ("Homo-BitNet Column (raw)", "Homo\nBitNet(raw)"),
        ("Homo-TrinaryIO Column", "Homo\nTriIO"),
        ("Specialist Col (BitNet+BinL23)", "Spec.\nBinL23"),
        ("Specialist Col (BitNet+NormL23)", "Spec.\nNormL23"),
        ("Specialist Col (b1.58+NormL23)", "Spec.\nb1.58"),
    ]
    x = np.arange(len(h_names))
    w = 0.26
    skip_id = [100 * p2_res[k]["highway"]["frac_skip_col2"] for k, _ in h_names]
    blk_c = [100 * p2_res[k]["highway"]["ood_blocked_conf_only"] for k, _ in h_names]
    blk_g = [100 * p2_res[k]["highway"]["ood_blocked_l1_gated"] for k, _ in h_names]
    ax.bar(x - w, skip_id, w, label="Clean digits skip Col2", color="#5588cc")
    ax.bar(x, blk_c, w, label="OOD blocked (conf only)", color="#dd6655")
    ax.bar(x + w, blk_g, w, label="OOD blocked (L1 gated)", color="#22aa77")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in h_names], fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_title("6. L5 Fast Highway: Speed vs OOD Safety")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = HERE / "specialist_column_report.png"
    plt.savefig(out_png)
    plt.close(fig)
    print(f"\nSaved diagnostic chart -> {out_png}")


def main():
    t0 = time.time()
    mnist_data = PM.mnist_splits()
    (_, _), (_, _), (X_te, y_te) = mnist_data
    X_fashion = PM.load_fashion_test()
    emnist_data = PM.load_emnist_letters()
    _, (Xe_te, _) = emnist_data
    ood_sets = PM.make_ood_sets(X_te, y_te, X_fashion, Xe_te)

    p1 = run_part1(mnist_data, ood_sets)
    p2, best_sys = run_part2(mnist_data, ood_sets, emnist_data)
    make_plot(p1, p2, best_sys, X_te, y_te, ood_sets)

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps({"part1_trinary_gap": p1, "part2_specialist_columns": p2}, indent=2))
    print(f"Saved full results -> {out_json}  (total time: {time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
