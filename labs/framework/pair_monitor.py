"""
UNIVERSAL PERCEPTRON MODULE DEMO 13 - CO-FIRING PAIR MONITOR ON A 0-9 DIGIT NETWORK

Tests the five claimed benefits of attaching a secondary "pair-monitor" network that observes
SIMULTANEOUS FIRING PAIRS across a frozen basic Universal Perceptron 0-9 network (MNIST):

    Base network:  784 pixels -> 128 Universal Perceptron -> 64 Universal Perceptron -> 10 digits
                   (-1 / 0 / +1 trinary weights via demos/demo_0_logic_neuron/universal_neuron.py)
                   Tested in BOTH:
                     - "Trinary In, Perceptron (step)" : exact 0 / 1 firing (literal pair coincidence z_i & z_j)
                     - "JR-BitNet"                     : ReLU firing rate (project standard)

    Pair monitor:  watches ONLY the frozen base network's hidden firing vectors h = [h1, h2] (192 neurons)
                   on the 54,000 UNLABELED training digits, accumulating pairwise co-firing statistics:
                     - raw co-firing P(i=1, j=1)
                     - centered Hebbian correlation R_ij (co-firing above chance)
                     - precision / partial-correlation graph Theta = (Sigma + lam I)^-1 (direct pairs)
                     - trinary -1 / 0 / +1 quantized pair-monitor weights

Five honest, baseline-compared tests (official MNIST 54k train / 6k val / 10k test; all knobs tuned on val only):
    Test 1  Concept & composition discovery without labels (pair communities + single vs pair purity synergy)
    Test 2  Zero-shot occlusion & lesion healing without retraining base (vs raw, scalar gain, 1st-order mean)
    Test 3  Anomaly, contradiction & OOD detection on 5 OOD sets (vs Softmax MSP, Logit Energy, 1st-order monitor)
    Test 4  Multi-hop 1-hop shortcuts h1 -> out & highway pruning (vs full net, backprop probe, adaptive early exit)
    Test 5  Continual learning with frozen base:
              5A: frozen 0-9 -> learn 10 unseen EMNIST letters (A-J), 1/5/20/full shots + joint 20-class eval
              5B: frozen 0-4 -> learn unseen digits 5-9, 1/5/20/full shots + joint 10-class eval
              (vs naive fine-tuning, 1st-order single-neuron prototypes/heads, and 2nd-order pair-monitor slots)

    python3 "Universal Perceptron/Module Demos/demo_13_pair_monitor/pair_monitor.py"
"""
import copy
import gzip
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
]
import universal_neuron as U  # noqa: E402
from ladder_v1_mlp import splits as mnist_splits  # noqa: E402

DATA = ROOT / "artifacts" / "datasets"
torch.set_num_threads(8)


# =============================================================================
# Data helpers (official MNIST, Fashion-MNIST, EMNIST Letters, synthetic OOD)
# =============================================================================

def load_fashion_test():
    p = DATA / "fashion_mnist" / "t10k-images-idx3-ubyte.gz"
    X = np.frombuffer(gzip.open(p).read(), np.uint8, offset=16).reshape(-1, 784)
    return torch.tensor(X, dtype=torch.float32) / 255.0


def load_emnist_letters():
    def _load(split):
        p = DATA / "emnist" / "gzip" / f"emnist-letters-{split}-"
        X = (
            np.frombuffer(gzip.open(f"{p}images-idx3-ubyte.gz").read(), np.uint8, offset=16)
            .reshape(-1, 28, 28)
            .transpose(0, 2, 1)
            .reshape(-1, 784)
        )
        y = np.frombuffer(gzip.open(f"{p}labels-idx1-ubyte.gz").read(), np.uint8, offset=8).astype(np.int64) - 1
        return torch.tensor(X.copy(), dtype=torch.float32) / 255.0, torch.tensor(y)

    return _load("train"), _load("test")


def make_ood_sets(X_te, y_te, X_fashion, X_emnist_te):
    g = torch.Generator().manual_seed(42)
    N = len(X_te)
    # 1. Pixel-shuffled MNIST: exact same ink histogram per image, destroyed spatial pairs
    X_shuf = torch.empty_like(X_te)
    for i in range(N):
        X_shuf[i] = X_te[i, torch.randperm(784, generator=g)]
    # 2. Fashion-MNIST (10,000)
    # 3. EMNIST Letters A-Z (10,000 random subset of 20,800 test letters)
    perm_e = torch.randperm(len(X_emnist_te), generator=g)[:N]
    X_let = X_emnist_te[perm_e]
    # 4. Upside-down MNIST (180 deg rotated; same strokes, wrong spatial composition)
    X_rot = X_te.view(-1, 28, 28).flip(1, 2).reshape(-1, 784)
    # 5. Chimera digits (left half of digit A + right half of a DIFFERENT digit B)
    partner = torch.randperm(N, generator=g)
    same = y_te[partner] == y_te
    partner[same] = (partner[same] + 1) % N
    a = X_te.view(-1, 28, 28)
    b = X_te[partner].view(-1, 28, 28)
    X_chim = torch.cat([a[:, :, :14], b[:, :, 14:]], dim=2).reshape(-1, 784)
    return {
        "Pixel-Shuffled MNIST": X_shuf,
        "Fashion-MNIST": X_fashion,
        "EMNIST Letters (A-Z)": X_let,
        "Upside-Down MNIST": X_rot,
        "Chimera Digits (L/R mix)": X_chim,
    }


def occlude_bottom_half(X):
    img = X.view(-1, 28, 28).clone()
    img[:, 14:, :] = 0.0
    return img.reshape(-1, 784)


def occlude_center_box(X, size=12):
    img = X.view(-1, 28, 28).clone()
    s = (28 - size) // 2
    img[:, s : s + size, s : s + size] = 0.0
    return img.reshape(-1, 784)


def occlude_pixel_drop(X, drop=0.60, seed=7):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(X.shape, generator=g) >= drop).float()
    return X * mask


# =============================================================================
# Base Universal Perceptron 0-9 Network (frozen after training)
# =============================================================================

class BaseUniversalNet(nn.Module):
    """784 -> 128 (Universal) -> 64 (Universal) -> n_out (Linear)."""

    def __init__(self, setting, n_out=10, h1=128, h2=64):
        super().__init__()
        self.setting = setting
        cfg = U.CONFIGS[setting]
        self.l1 = U.Universal(784, h1, **cfg)
        self.l2 = U.Universal(h1, h2, **cfg)
        self.out = nn.Linear(h2, n_out)

    def forward_all(self, x):
        z1, _ = self.l1(x, None)
        z2, _ = self.l2(z1, None)
        logits = self.out(z2)
        return z1, z2, logits

    def forward(self, x):
        return self.forward_all(x)[2]

    def from_h1(self, h1):
        z2, _ = self.l2(h1, None)
        return z2, self.out(z2)


def train_base(setting, X_tr, y_tr, X_va, y_va, n_out=10, epochs=10, seed=0):
    torch.manual_seed(seed)
    net = BaseUniversalNet(setting, n_out=n_out)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    best_va, best_state = -1.0, None
    t0 = time.time()
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y_tr)).split(128):
            loss = F.cross_entropy(net(X_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            va = float((net(X_va).argmax(1) == y_va).float().mean())
        if va > best_va:
            best_va, best_state = va, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, best_va, time.time() - t0


@torch.no_grad()
def extract(net, X, bs=2000):
    h1s, h2s, logs = [], [], []
    for i in range(0, len(X), bs):
        z1, z2, lg = net.forward_all(X[i : i + bs])
        h1s.append(z1)
        h2s.append(z2)
        logs.append(lg)
    return torch.cat(h1s), torch.cat(h2s), torch.cat(logs)


# =============================================================================
# The Secondary Co-Firing Pair Monitor Network (Purely Unsupervised)
# =============================================================================

def trinarize_zero_diag(W):
    """BitNet absmean trinary quantization (-1 / 0 / +1 with one scale), zero diagonal."""
    W = W.clone()
    W.fill_diagonal_(0.0)
    nz = W.abs().mean().clamp(min=1e-6)
    Wt = (W / nz).round().clamp(-1, 1) * nz
    Wt.fill_diagonal_(0.0)
    return Wt


class PairMonitor:
    """Observes simultaneous firing pairs of a frozen base network on unlabeled inputs."""

    def __init__(self, h1_tr, h2_tr, logits_tr):
        # All statistics accumulated in float64 for clean inversion & precision
        self.d1, self.d2 = h1_tr.shape[1], h2_tr.shape[1]
        self.d = self.d1 + self.d2
        H = torch.cat([h1_tr, h2_tr], dim=1).double()
        F_bin = (H > 0).double()

        self.mu = H.mean(0)
        self.std = H.std(0).clamp(min=1e-4)
        self.p_fire = F_bin.mean(0)
        self.P_co = (F_bin.T @ F_bin) / len(F_bin)  # raw simultaneous firing P(i=1, j=1)

        Hc = H - self.mu
        self.Sigma = (Hc.T @ Hc) / len(H)           # centered pair covariance
        # Normalized Hebbian correlation R_ij (zero diagonal)
        R = self.Sigma / (self.std[:, None] * self.std[None, :])
        R.fill_diagonal_(0.0)
        self.R = R.clamp(-1.0, 1.0)

        # Layer-specific blocks
        self.mu1, self.std1, self.Sigma1, self.R1 = (
            self.mu[: self.d1],
            self.std[: self.d1],
            self.Sigma[: self.d1, : self.d1],
            self.R[: self.d1, : self.d1],
        )
        self.mu2, self.std2, self.Sigma2, self.R2 = (
            self.mu[self.d1 :],
            self.std[self.d1 :],
            self.Sigma[self.d1 :, self.d1 :],
            self.R[self.d1 :, self.d1 :],
        )

        # Unsupervised cross-layer co-firing with base's OWN predictions (no ground-truth labels!)
        yhat = logits_tr.argmax(1)
        n_cls = logits_tr.shape[1]
        Y_oh = F.one_hot(yhat, n_cls).double()
        self.p_cls = Y_oh.mean(0)
        H1c = h1_tr.double() - self.mu1
        Yc = Y_oh - self.p_cls
        self.Sigma_1y = (H1c.T @ Yc) / len(H1c)
        self.R_1y = self.Sigma_1y / (self.std1[:, None] * Y_oh.std(0).clamp(min=1e-4)[None, :])
        # Also continuous logit co-activation (still purely base network internal signals!)
        Lg = logits_tr.double()
        self.mu_lg = Lg.mean(0)
        self.Sigma_1lg = (H1c.T @ (Lg - self.mu_lg)) / len(H1c)

        # Precompute precision / conditional pair predictors for a few ridge scales
        self._prec_cache = {}

        # Also track scale-invariant co-firing views:
        #   (a) pure binary firing f = (h > 0) (exact simultaneous firing, ignoring ReLU magnitude)
        #   (b) L2-normalized activation direction h / ||h|| (removes OOD norm shrinkage in ReLU)
        self.mu_bin = F_bin.mean(0)
        Fb_c = F_bin - self.mu_bin
        self.Sigma_bin = (Fb_c.T @ Fb_c) / len(F_bin)

        Hn = H / H.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.mu_norm = Hn.mean(0)
        Hn_c = Hn - self.mu_norm
        self.Sigma_norm = (Hn_c.T @ Hn_c) / len(Hn)

    def precision(self, Sigma, lam=1e-2):
        key = (id(Sigma), lam)
        if key not in self._prec_cache:
            d = Sigma.shape[0]
            diag_scale = Sigma.diagonal().mean().clamp(min=1e-6)
            S = Sigma + (lam * diag_scale) * torch.eye(d, dtype=torch.float64)
            Theta = torch.linalg.inv(S)
            # Conditional predictor: predict neuron j from all i != j
            W_pred = -Theta / Theta.diagonal()[:, None]
            W_pred.fill_diagonal_(0.0)
            self._prec_cache[key] = (Theta, W_pred)
        return self._prec_cache[key]


# =============================================================================
# Metric helpers (tie-exact AUROC, NMI, Purity)
# =============================================================================

def exact_auroc(id_scores, ood_scores):
    """Tie-exact AUROC (higher score = OOD) and FPR at 95% TPR."""
    id_s = id_scores.detach().cpu().double().numpy()
    ood_s = ood_scores.detach().cpu().double().numpy()
    scores = np.concatenate([id_s, ood_s])
    labels = np.concatenate([np.zeros(len(id_s), dtype=np.int64), np.ones(len(ood_s), dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    s_sorted, y_sorted = scores[order], labels[order]
    # Group identical scores so ties sit on one diagonal segment
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    ends = np.r_[distinct, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[ends]
    fps = (ends + 1) - tps
    tpr = np.r_[0.0, tps / max(len(ood_s), 1)]
    fpr = np.r_[0.0, fps / max(len(id_s), 1)]
    auc = float(np.trapezoid(tpr, fpr))
    # FPR at TPR >= 0.95
    idx = np.searchsorted(tpr, 0.95)
    fpr95 = float(fpr[min(idx, len(fpr) - 1)])
    return auc, fpr95


def cluster_metrics(pred, true):
    """Purity and Normalized Mutual Information (NMI) for unsupervised clustering."""
    pred = np.asarray(pred, dtype=np.int64)
    true = np.asarray(true, dtype=np.int64)
    n = len(true)
    K = int(pred.max()) + 1
    C = int(true.max()) + 1
    M = np.zeros((K, C), dtype=np.float64)
    np.add.at(M, (pred, true), 1.0)
    purity = float(M.max(axis=1).sum() / n)
    p_k = M.sum(axis=1) / n
    p_c = M.sum(axis=0) / n
    p_kc = M / n
    nz = p_kc > 0
    mi = float((p_kc[nz] * np.log(p_kc[nz] / (p_k[:, None] * p_c[None, :])[nz])).sum())
    hk = float(-(p_k[p_k > 0] * np.log(p_k[p_k > 0])).sum())
    hc = float(-(p_c[p_c > 0] * np.log(p_c[p_c > 0])).sum())
    nmi = 2.0 * mi / max(hk + hc, 1e-12)
    return purity, nmi, M


def kmeans(X, K=10, iters=30, seed=0):
    """Simple deterministic PyTorch K-Means++ on CPU."""
    g = torch.Generator().manual_seed(seed)
    X = X.double()
    N = len(X)
    # k-means++ init
    centers = torch.empty(K, X.shape[1], dtype=torch.float64)
    centers[0] = X[int(torch.randint(N, (1,), generator=g))]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for k in range(1, K):
        probs = d2 / d2.sum().clamp(min=1e-12)
        idx = int(torch.multinomial(probs, 1, generator=g))
        centers[k] = X[idx]
        d2 = torch.minimum(d2, ((X - centers[k]) ** 2).sum(1))
    for _ in range(iters):
        dist = torch.cdist(X, centers)
        assign = dist.argmin(1)
        new_c = centers.clone()
        for k in range(K):
            m = assign == k
            if m.any():
                new_c[k] = X[m].mean(0)
        if torch.allclose(new_c, centers, atol=1e-6):
            break
        centers = new_c
    return assign.numpy(), centers


# =============================================================================
# TEST 1: Automatic Concept & Composition Discovery (Zero Labels)
# =============================================================================

def test1_discovery(mon, h1_tr, h2_tr, y_tr, h1_te, h2_te, X_te, y_te):
    print("\n--- TEST 1: Automatic Concept & Composition Discovery (ZERO labels during discovery) ---")

    def spectral_neuron_communities(A, K=10):
        # Normalized symmetric Laplacian on positive affinity graph A (d x d)
        A = A.clone().double().clamp(min=0.0)
        A.fill_diagonal_(0.0)
        deg = A.sum(1).clamp(min=1e-6)
        inv_sqrt = deg.pow(-0.5)
        L_sym = torch.eye(len(A), dtype=torch.float64) - (inv_sqrt[:, None] * A * inv_sqrt[None, :])
        _, evecs = torch.linalg.eigh(L_sym)
        V = evecs[:, :K]
        V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-8)
        comm, _ = kmeans(V, K=K, seed=0)
        return comm

    def score_communities(comm, H_te, mu, std, K=10):
        # Assign each test digit to the neuron community with highest mean z-scored activity
        Z = (H_te.double() - mu) / std
        scores = torch.zeros(len(Z), K, dtype=torch.float64)
        for k in range(K):
            idx = np.where(comm == k)[0]
            if len(idx) > 0:
                scores[:, k] = Z[:, idx].mean(1)
            else:
                scores[:, k] = -1e9
        pred = scores.argmax(1).numpy()
        return cluster_metrics(pred, y_te.numpy())

    # 1A. Compare unsupervised clustering on held-out test digits
    # (i) Raw pixel K-Means baseline
    pix_pred, _ = kmeans(X_te, K=10, seed=0)
    pix_pur, pix_nmi, _ = cluster_metrics(pix_pred, y_te.numpy())

    # (ii) Single-neuron activation K-Means on h2 (fits centers on unlabeled train h2)
    _, h2_centers = kmeans((h2_tr.double() - mon.mu2) / mon.std2, K=10, seed=0)
    h2_km_pred = torch.cdist((h2_te.double() - mon.mu2) / mon.std2, h2_centers).argmin(1).numpy()
    h2_km_pur, h2_km_nmi, _ = cluster_metrics(h2_km_pred, y_te.numpy())

    # (iii) Raw co-firing graph P(i, j) communities on h2
    P_co_2 = mon.P_co[mon.d1 :, mon.d1 :]
    raw_comm = spectral_neuron_communities(P_co_2, K=10)
    raw_pur, raw_nmi, _ = score_communities(raw_comm, h2_te, mon.mu2, mon.std2, K=10)

    # (iv) Centered Hebbian correlation R_ij communities on h2 (zero labels!)
    hebb_comm = spectral_neuron_communities(mon.R2, K=10)
    hebb_pur, hebb_nmi, hebb_M = score_communities(hebb_comm, h2_te, mon.mu2, mon.std2, K=10)

    # (v) Full 192-neuron cross-layer Hebbian graph [h1, h2] communities
    full_comm = spectral_neuron_communities(mon.R, K=10)
    full_pur, full_nmi, _ = score_communities(
        full_comm, torch.cat([h1_te, h2_te], dim=1), mon.mu, mon.std, K=10
    )

    print(f"  Unsupervised 10-way clustering of 10,000 test digits (ZERO labels used):")
    print(f"    K-Means on raw pixels (784)          purity {100*pix_pur:5.1f}%   NMI {pix_nmi:.3f}")
    print(f"    K-Means on h2 activations (64)       purity {100*h2_km_pur:5.1f}%   NMI {h2_km_nmi:.3f}")
    print(f"    Raw co-firing graph P(i,j) on h2     purity {100*raw_pur:5.1f}%   NMI {raw_nmi:.3f}  <- hub-dominated!")
    print(f"    Hebbian pair graph R_ij on h2        purity {100*hebb_pur:5.1f}%   NMI {hebb_nmi:.3f}")
    print(f"    Hebbian pair graph R_ij on [h1, h2]  purity {100*full_pur:5.1f}%   NMI {full_nmi:.3f}")

    # Show discovered neuron assemblies in h2
    assemblies = []
    for k in range(10):
        n_neurons = int((hebb_comm == k).sum())
        row = hebb_M[k]
        total = int(row.sum())
        dom = int(row.argmax()) if total > 0 else -1
        p = float(row.max() / max(total, 1))
        assemblies.append({"community": k, "neurons": n_neurons, "dominant_digit": dom, "purity": p, "images": total})
    dom_digits = sorted(set(a["dominant_digit"] for a in assemblies if a["images"] > 0))
    print(f"  Hebbian h2 assemblies discovered {len(dom_digits)}/10 distinct digits automatically: {dom_digits}")
    for a in sorted(assemblies, key=lambda d: -d["purity"])[:6]:
        print(
            f"    community {a['community']}: {a['neurons']:2d} neurons -> digit '{a['dominant_digit']}' "
            f"(purity {100*a['purity']:5.1f}%, {a['images']} test imgs)"
        )

    # 1B. Composition / Synergy check on Layer 1 (h1 = 128 stroke neurons):
    # Do simultaneously firing PAIRS (i, j) lock onto a single digit way sharper than EITHER neuron alone?
    f1_tr = (h1_tr > 0).double()
    f1_te = (h1_te > 0).double()
    Y_tr_oh = F.one_hot(y_tr, 10).double()
    Y_te_oh = F.one_hot(y_te, 10).double()

    # Single-neuron digit specificity on train (to select pairs without peeking at test!) & test (scored!)
    single_cnt_tr = f1_tr.sum(0).clamp(min=1)
    single_cls_tr = f1_tr.T @ Y_tr_oh  # (128, 10)
    single_pur_tr = (single_cls_tr / single_cnt_tr[:, None]).max(1).values

    single_cnt_te = f1_te.sum(0).clamp(min=1)
    single_cls_te = f1_te.T @ Y_te_oh
    single_pur_te = (single_cls_te / single_cnt_te[:, None]).max(1).values

    # Pair co-firing per digit: (10, 128, 128)
    pair_cnt_tr = f1_tr.T @ f1_tr
    pair_cnt_te = f1_te.T @ f1_te
    pair_cls_tr = torch.stack([(f1_tr * Y_tr_oh[:, c : c + 1]).T @ f1_tr for c in range(10)])  # (10, 128, 128)
    pair_cls_te = torch.stack([(f1_te * Y_te_oh[:, c : c + 1]).T @ f1_te for c in range(10)])

    # Evaluate all active pairs (i < j) that fire together on >= 1% of training digits (~540+ times)
    iu, ju = torch.triu_indices(128, 128, offset=1)
    valid = (pair_cnt_tr[iu, ju] >= 500) & (pair_cnt_te[iu, ju] >= 50)
    iv, jv = iu[valid], ju[valid]
    # Purity on test for all valid pairs
    p_te_max, p_te_dig = (pair_cls_te[:, iv, jv] / pair_cnt_te[iv, jv].clamp(min=1)[None, :]).max(0)
    best_single_te = torch.maximum(single_pur_te[iv], single_pur_te[jv])
    synergy_te = p_te_max - best_single_te

    # Specifically inspect pairs the UNSUPERVISED monitor ranked as strongly correlated (R_ij > 0.25)
    # vs moderately correlated pairs (combinatorial composition: two DIFFERENT stroke neurons firing together!)
    strong_r = mon.R1[iv, jv] > 0.25
    mod_r = (mon.R1[iv, jv] > 0.05) & (mon.R1[iv, jv] <= 0.25)

    # Pick top synergistic pairs on TRAIN (no test cherry-picking!), then measure them on TEST
    p_tr_max, p_tr_dig = (pair_cls_tr[:, iv, jv] / pair_cnt_tr[iv, jv].clamp(min=1)[None, :]).max(0)
    best_single_tr = torch.maximum(single_pur_tr[iv], single_pur_tr[jv])
    synergy_tr = p_tr_max - best_single_tr
    top_idx = synergy_tr.argsort(descending=True)[:5]

    mean_single = float(single_pur_te[single_cnt_te >= 50].mean())
    mean_pair_all = float(p_te_max.mean())
    mean_pair_strong = float(p_te_max[strong_r].mean()) if strong_r.any() else 0.0
    mean_syn = float(synergy_te.mean())
    frac_pos_syn = float((synergy_te > 0.05).float().mean())

    print(f"  Layer-1 composition synergy across {int(valid.sum())} active neuron pairs (held-out test):")
    print(f"    Mean single h1 neuron digit purity : {100*mean_single:5.1f}%")
    print(f"    Mean active pair (i & j) purity    : {100*mean_pair_all:5.1f}%  (mean gain over sharper neuron: {100*mean_syn:+5.1f} pts)")
    print(f"    Strongly co-firing pairs (R>0.25)  : {100*mean_pair_strong:5.1f}%  ({int(strong_r.sum())} pairs)")
    print(f"    Pairs gaining >+5 pts over single  : {100*frac_pos_syn:5.1f}% of active pairs")
    top_examples = []
    for k in top_idx.tolist():
        i, j = int(iv[k]), int(jv[k])
        pi = float(single_pur_te[i])
        pj = float(single_pur_te[j])
        di = int(single_cls_te[i].argmax())
        dj = int(single_cls_te[j].argmax())
        pij = float(p_te_max[k])
        dij = int(p_te_dig[k])
        cnt = int(pair_cnt_te[i, j])
        r_val = float(mon.R1[i, j])
        top_examples.append(
            dict(i=i, j=j, pur_i=pi, dig_i=di, pur_j=pj, dig_j=dj, pur_ij=pij, dig_ij=dij, gain=pij - max(pi, pj), R_ij=r_val, test_cnt=cnt)
        )
        print(
            f"    pair ({i:3d}, {j:3d}) [R={r_val:+.2f}]:  n{i} -> '{di}' ({100*pi:4.1f}%), n{j} -> '{dj}' ({100*pj:4.1f}%)  "
            f"==>  BOTH -> '{dij}' ({100*pij:5.1f}%, {100*(pij-max(pi,pj)):+5.1f} pts, n={cnt})"
        )

    return {
        "clustering": {
            "raw_pixels_kmeans": {"purity": pix_pur, "nmi": pix_nmi},
            "h2_kmeans": {"purity": h2_km_pur, "nmi": h2_km_nmi},
            "raw_cofiring_graph": {"purity": raw_pur, "nmi": raw_nmi},
            "hebbian_pair_graph_h2": {"purity": hebb_pur, "nmi": hebb_nmi, "distinct_digits": len(dom_digits)},
            "hebbian_pair_graph_all": {"purity": full_pur, "nmi": full_nmi},
        },
        "assemblies": assemblies,
        "synergy": {
            "active_pairs": int(valid.sum()),
            "mean_single_purity": mean_single,
            "mean_pair_purity": mean_pair_all,
            "mean_strong_pair_purity": mean_pair_strong,
            "mean_gain_over_best_single": mean_syn,
            "frac_pairs_gain_gt_5pt": frac_pos_syn,
            "top_examples": top_examples,
        },
    }


# =============================================================================
# TEST 2: Zero-Shot Occlusion & Lesion Healing (Base Frozen, Zero Retraining)
# =============================================================================

def test2_healing(net, mon, X_va, y_va, X_te, y_te):
    print("\n--- TEST 2: Zero-Shot Occlusion & Hidden-Lesion Healing (base frozen, tuned on val ONLY) ---")
    is_step = net.setting == "Trinary In, Perceptron (step)"

    def apply_act(x):
        return (x > 0.5).float() if is_step else F.relu(x)

    # Precompute lateral pair-monitor operators on h1 (and joint [h1, h2])
    R1 = mon.R1.clone()
    R1_norm = R1 / R1.abs().sum(1, keepdim=True).clamp(min=1e-6)
    _, W_pred1 = mon.precision(mon.Sigma1, lam=0.05)
    W_tri1 = trinarize_zero_diag(W_pred1)

    # Joint [h1, h2] precision predictor (lets Layer 1 and Layer 2 cross-heal each other!)
    _, W_pred_all = mon.precision(mon.Sigma, lam=0.05)

    def eval_healing_scenario(name, corrupt_fn, mode="pixel"):
        # mode == "pixel": corrupt input image X
        # mode == "lesion": silence 40% of h1 neurons directly
        if mode == "pixel":
            Xva_c = corrupt_fn(X_va)
            Xte_c = corrupt_fn(X_te)
            h1_va, h2_va, lg_va = extract(net, Xva_c)
            h1_te, h2_te, lg_te = extract(net, Xte_c)
            mask_va = mask_te = None
        else:
            h1_va0, _, _ = extract(net, X_va)
            h1_te0, _, _ = extract(net, X_te)
            g1 = torch.Generator().manual_seed(11)
            g2 = torch.Generator().manual_seed(12)
            mask_va = (torch.rand(h1_va0.shape, generator=g1) >= 0.40).float()
            mask_te = (torch.rand(h1_te0.shape, generator=g2) >= 0.40).float()
            h1_va = h1_va0 * mask_va
            h1_te = h1_te0 * mask_te
            with torch.no_grad():
                h2_va, lg_va = net.from_h1(h1_va)
                h2_te, lg_te = net.from_h1(h1_te)

        acc_raw_va = float((lg_va.argmax(1) == y_va).float().mean())
        acc_raw_te = float((lg_te.argmax(1) == y_te).float().mean())

        def score_h1(h1_mod, y):
            with torch.no_grad():
                _, lg = net.from_h1(h1_mod.float())
            return float((lg.argmax(1) == y).float().mean())

        def score_h2(h2_mod, y):
            with torch.no_grad():
                lg = net.out(h2_mod.float())
            return float((lg.argmax(1) == y).float().mean())

        # Control 1: Dumb scalar gain on h1 (brightness compensation, no pairs)
        best_g, best_v = 1.0, acc_raw_va
        for g in (1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5):
            v = score_h1(h1_va * g, y_va)
            if v > best_v:
                best_v, best_g = v, g
        acc_scale_te = score_h1(h1_te * best_g, y_te)

        # Control 2: 1st-Order Single-Neuron Mean Shrinkage (uses mu1 ONLY, NO pairs!)
        mu1 = mon.mu1.float()
        best_a, best_v = 0.0, acc_raw_va
        for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
            cand = (1 - a) * h1_va + a * mu1
            v = score_h1(apply_act(cand) if is_step else cand, y_va)
            if v > best_v:
                best_v, best_a = v, a
        cand_te = (1 - best_a) * h1_te + best_a * mu1
        acc_mean_te = score_h1(apply_act(cand_te) if is_step else cand_te, y_te)

        # Helper to settle h1 with a pair matrix W (tune alpha & steps on VAL only)
        def run_pair_heal(W, allow_continuous=False):
            Wd = W.double()
            best_cfg, best_v = (0.0, 1, False), acc_raw_va
            for boost_only in (False, True):
                for steps in (1, 2, 3):
                    for a in (0.15, 0.3, 0.5, 0.7, 0.9, 1.0):
                        h = h1_va.double()
                        for _ in range(steps):
                            pred = mon.mu1 + (h - mon.mu1) @ Wd.T
                            pred = pred.clamp(min=0.0, max=1.0) if is_step else pred.clamp(min=0.0)
                            if boost_only:
                                # Keep active neurons, fill silent ones from co-firing partners
                                h = torch.where(h1_va.double() == 0, (1 - a) * h + a * pred, h)
                            else:
                                h = (1 - a) * h1_va.double() + a * pred
                        h_eval = h.float() if (allow_continuous or not is_step) else apply_act(h.float())
                        v = score_h1(h_eval, y_va)
                        if v > best_v:
                            best_v, best_cfg = v, (a, steps, boost_only)
            a, steps, boost_only = best_cfg
            h = h1_te.double()
            for _ in range(steps):
                pred = mon.mu1 + (h - mon.mu1) @ Wd.T
                pred = pred.clamp(min=0.0, max=1.0) if is_step else pred.clamp(min=0.0)
                if boost_only:
                    h = torch.where(h1_te.double() == 0, (1 - a) * h + a * pred, h)
                else:
                    h = (1 - a) * h1_te.double() + a * pred
            h_eval = h.float() if (allow_continuous or not is_step) else apply_act(h.float())
            return score_h1(h_eval, y_te), best_cfg

        acc_hebb_te, cfg_hebb = run_pair_heal(R1_norm)
        acc_prec_te, cfg_prec = run_pair_heal(W_pred1)
        acc_tri_te, cfg_tri = run_pair_heal(W_tri1)

        # Also test joint cross-layer healing on [h1, h2] -> refined h2 -> out
        best_ja, best_jv = 0.0, acc_raw_va
        Hall_va = torch.cat([h1_va, h2_va], dim=1).double()
        Hall_te = torch.cat([h1_te, h2_te], dim=1).double()
        pred_all_va = mon.mu + (Hall_va - mon.mu) @ W_pred_all.T
        pred_all_te = mon.mu + (Hall_te - mon.mu) @ W_pred_all.T
        p_h2_va = pred_all_va[:, mon.d1 :].clamp(min=0.0)
        p_h2_te = pred_all_te[:, mon.d1 :].clamp(min=0.0)
        for a in (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0):
            v = score_h2((1 - a) * h2_va + a * p_h2_va.float(), y_va)
            if v > best_jv:
                best_jv, best_ja = v, a
        acc_joint_te = score_h2((1 - best_ja) * h2_te + best_ja * p_h2_te.float(), y_te)

        # For known-lesion mode, ALSO compute exact masked conditional reconstruction using surviving neurons
        acc_masked_te = None
        if mode == "lesion":
            # Replace ONLY the silenced neurons (mask == 0) using iterative pair settling from surviving ones
            h = h1_te.double()
            keep = mask_te.bool()
            for _ in range(5):
                pred = (mon.mu1 + (h - mon.mu1) @ W_pred1.T).clamp(min=0.0)
                if is_step:
                    pred = pred.clamp(max=1.0)
                h = torch.where(keep, h1_te.double(), pred)
            acc_masked_te = score_h1(apply_act(h.float()) if is_step else h.float(), y_te)

        res = {
            "raw_base": acc_raw_te,
            "scalar_gain": acc_scale_te,
            "single_mean": acc_mean_te,
            "pair_hebbian_R": acc_hebb_te,
            "pair_precision": acc_prec_te,
            "pair_trinary": acc_tri_te,
            "pair_joint_h1h2": acc_joint_te,
        }
        if acc_masked_te is not None:
            res["pair_masked_lesion"] = acc_masked_te

        best_ctrl = max(acc_raw_te, acc_scale_te, acc_mean_te)
        best_pair = max(acc_hebb_te, acc_prec_te, acc_joint_te, acc_masked_te or 0.0)
        print(
            f"  {name:24s} raw {100*acc_raw_te:5.2f}% | gain {100*acc_scale_te:5.2f}% | mean {100*acc_mean_te:5.2f}% "
            f"| pair-R {100*acc_hebb_te:5.2f}% | pair-Prec {100*acc_prec_te:5.2f}% | pair-Tri {100*acc_tri_te:5.2f}% "
            f"| joint {100*acc_joint_te:5.2f}%"
            + (f" | masked {100*acc_masked_te:5.2f}%" if acc_masked_te is not None else "")
            + f"  (net vs best ctrl: {100*(best_pair - best_ctrl):+5.2f} pts)"
        )
        return res

    clean_te = float((extract(net, X_te)[2].argmax(1) == y_te).float().mean())
    print(f"  Clean test accuracy (reference): {100*clean_te:.2f}%")
    out = {
        "clean_reference": clean_te,
        "bottom_half_50pct": eval_healing_scenario("Bottom half occluded", occlude_bottom_half, "pixel"),
        "center_box_12x12": eval_healing_scenario("Center 12x12 occluded", occlude_center_box, "pixel"),
        "pixel_dropout_60pct": eval_healing_scenario("60% pixel dropout", occlude_pixel_drop, "pixel"),
        "hidden_lesion_40pct": eval_healing_scenario("40% h1 neurons lesioned", None, "lesion"),
    }
    return out


# =============================================================================
# TEST 3: Instant Anomaly, Contradiction & Out-of-Distribution (OOD) Detection
# =============================================================================

def ood_scores_all(net, mon, X, lam=0.05):
    h1, h2, lg = extract(net, X)
    H = torch.cat([h1, h2], dim=1).double()
    F_bin = (H > 0).double()
    Z = (H - mon.mu) / mon.std
    Hc = H - mon.mu

    # Baselines (no pair monitor)
    msp = 1.0 - lg.softmax(1).max(1).values.double()
    energy = -torch.logsumexp(lg.double(), dim=1)
    single_dev = (Z ** 2).sum(1)  # 1st-order diagonal-only ablation (one-sided)
    # Fairer 1st-order baseline: Bernoulli NLL of independent single neurons (no pairs!)
    p_c = mon.p_fire.clamp(1e-4, 1.0 - 1e-4)
    single_nll = -(F_bin * torch.log(p_c) + (1.0 - F_bin) * torch.log(1.0 - p_c)).sum(1)

    # Pair-Monitor scores (strictly from pairwise co-firing structure of frozen [h1, h2])
    R_neg = (-mon.R).clamp(min=0.0)
    # Contradiction spike: active pairs that were anti-correlated in training
    n_act = F_bin.sum(1).clamp(min=2.0)
    contra_pairs = ((F_bin @ R_neg) * F_bin).sum(1) / (n_act * (n_act - 1.0))

    # Hebbian Hopfield Energy: -(z^T R z)
    hopfield_E = -((Z @ mon.R) * Z).sum(1)

    # Pair-Monitor Prediction Surprise: ||h - h_pred||^2 using precision predictor W_pred
    Theta, W_pred = mon.precision(mon.Sigma, lam=lam)
    h_pred = mon.mu + Hc @ W_pred.T
    pair_surprise = ((H - h_pred) ** 2).sum(1)

    # Scale-invariant Pair-Monitor: pure binary co-firing f = (h > 0) (eliminates ReLU norm shrinkage!)
    _, W_bin = mon.precision(mon.Sigma_bin, lam=lam)
    pair_bin_surprise = ((F_bin - (mon.mu_bin + (F_bin - mon.mu_bin) @ W_bin.T)) ** 2).sum(1)

    # Scale-invariant Pair-Monitor: L2-normalized h / ||h||
    Hn = H / H.norm(dim=1, keepdim=True).clamp(min=1e-6)
    _, W_norm = mon.precision(mon.Sigma_norm, lam=lam)
    pair_norm_surprise = ((Hn - (mon.mu_norm + (Hn - mon.mu_norm) @ W_norm.T)) ** 2).sum(1)

    # Trinary -1/0/+1 Pair-Monitor Prediction Surprise (on binary firing f = (h > 0))
    W_tri = trinarize_zero_diag(W_bin)
    pair_tri_surprise = ((F_bin - (mon.mu_bin + (F_bin - mon.mu_bin) @ W_tri.T)) ** 2).sum(1)

    return {
        "Softmax MSP": msp,
        "Logit Energy": energy,
        "1st-Order NLL": single_nll,
        "Contradictory Pairs": contra_pairs,
        "Hopfield Pair Energy": hopfield_E,
        "Pair Raw Surprise": pair_surprise,
        "Pair BinFire Surprise": pair_bin_surprise,
        "Pair Norm Surprise": pair_norm_surprise,
        "Pair Trinary (Bin)": pair_tri_surprise,
    }


def test3_ood(net, mon, X_te, ood_sets):
    print("\n--- TEST 3: Anomaly, Contradiction & OOD Detection (AUROC % / FPR@95%TPR %) ---")
    id_sc = ood_scores_all(net, mon, X_te)
    methods = list(id_sc.keys())
    header = "  " + f"{'OOD Dataset':25s}" + "".join(f"{m[:13]:>14s}" for m in methods)
    print(header)

    results = {}
    avg_auc = {m: [] for m in methods}
    avg_fpr = {m: [] for m in methods}
    for name, X_ood in ood_sets.items():
        ood_sc = ood_scores_all(net, mon, X_ood)
        results[name] = {}
        row = f"  {name:25s}"
        for m in methods:
            auc, fpr95 = exact_auroc(id_sc[m], ood_sc[m])
            results[name][m] = {"auroc": auc, "fpr95": fpr95}
            avg_auc[m].append(auc)
            avg_fpr[m].append(fpr95)
            row += f"{100*auc:13.2f}%"
        print(row)

    mean_row = f"  {'MEAN AUROC':25s}" + "".join(f"{100*np.mean(avg_auc[m]):13.2f}%" for m in methods)
    fpr_row = f"  {'MEAN FPR@95 (lower=good)':25s}" + "".join(f"{100*np.mean(avg_fpr[m]):13.2f}%" for m in methods)
    print(mean_row)
    print(fpr_row)
    results["MEAN"] = {m: {"auroc": float(np.mean(avg_auc[m])), "fpr95": float(np.mean(avg_fpr[m]))} for m in methods}
    return results


# =============================================================================
# TEST 4: Multi-Hop Shortcuts & Faster Inference ("Highway" Pruning)
# =============================================================================

def test4_shortcuts(net, mon, h1_tr, y_tr, h1_va, y_va, h1_te, lg_te, y_te):
    print("\n--- TEST 4: Multi-Hop 1-Hop Shortcuts (h1 -> out, skipping Layer 2) & Highway Pruning ---")
    full_acc = float((lg_te.argmax(1) == y_te).float().mean())
    ops_l1 = 784 * 128
    ops_post = 128 * 64 + 64 * 10  # 8,832
    ops_total = ops_l1 + ops_post  # 109,184

    H1_va = h1_va.double() - mon.mu1
    H1_te = h1_te.double() - mon.mu1

    # 1. Pure Hebbian Correlation Shortcut (h1 x y_hat only; ZERO backprop, ZERO ground-truth labels!)
    W_hebb = mon.R_1y / mon.std1[:, None]
    s_hebb_te = H1_te @ W_hebb
    acc_hebb = float((s_hebb_te.argmax(1) == y_te).float().mean())

    # 2. Full Pair-Monitor Highway (uses h1 x h1 AND h1 x logits/y_hat covariance; ZERO backprop, ZERO true labels!)
    best_lam, best_v = 0.05, -1.0
    for lam in (1e-3, 1e-2, 5e-2, 0.1, 0.5):
        Theta1, _ = mon.precision(mon.Sigma1, lam=lam)
        W_cand = Theta1 @ mon.Sigma_1lg
        b_cand = mon.mu_lg
        v = float(((H1_va @ W_cand + b_cand).argmax(1) == y_va).float().mean())
        if v > best_v:
            best_v, best_lam = v, lam
    Theta1, _ = mon.precision(mon.Sigma1, lam=best_lam)
    W_pair = Theta1 @ mon.Sigma_1lg
    b_pair = mon.mu_lg
    s_pair_va = H1_va @ W_pair + b_pair
    s_pair_te = H1_te @ W_pair + b_pair
    acc_pair = float((s_pair_te.argmax(1) == y_te).float().mean())

    # Also test purely discrete (h1 x one-hot y_hat) without reading continuous logits
    W_pair_oh = Theta1 @ mon.Sigma_1y
    b_pair_oh = mon.p_cls
    acc_pair_oh = float(((H1_te @ W_pair_oh + b_pair_oh).argmax(1) == y_te).float().mean())

    # 3. Highway Pruning (keep top k% of pair edges by magnitude, decay rest to 0.0)
    pruned = {}
    for keep in (0.50, 0.25, 0.10):
        thr = torch.quantile(W_pair.abs().flatten(), 1.0 - keep)
        Wp = torch.where(W_pair.abs() >= thr, W_pair, torch.zeros_like(W_pair))
        acc_p = float(((H1_te @ Wp + b_pair).argmax(1) == y_te).float().mean())
        nz = int((Wp != 0).sum())
        pruned[f"top_{int(100*keep)}pct"] = {"acc": acc_p, "edges": nz, "post_l1_ratio": nz / ops_post}

    # 4. Trinary -1/0/+1 Highway (zero multiplications!)
    sc = W_pair.abs().mean().clamp(min=1e-6)
    W_tri = (W_pair / sc).round().clamp(-1, 1) * sc
    acc_tri = float(((H1_te @ W_tri + b_pair).argmax(1) == y_te).float().mean())
    tri_nz = int((W_tri != 0).sum())

    # 5. Adaptive Confidence-Gated Highway (exit early via 1-hop shortcut if confident; else run Layer 2)
    top2_va = s_pair_va.topk(2, dim=1).values
    margin_va = top2_va[:, 0] - top2_va[:, 1]
    top2_te = s_pair_te.topk(2, dim=1).values
    margin_te = top2_te[:, 0] - top2_te[:, 1]
    _, lg_va = net.from_h1(h1_va)
    full_va = float((lg_va.argmax(1) == y_va).float().mean())

    # Pick lowest margin threshold on VAL that keeps val accuracy within 0.25 pts of full network
    best_tau = float("inf")
    for q in np.linspace(0.05, 0.95, 37):
        tau = float(torch.quantile(margin_va, float(q)))
        fast = margin_va >= tau
        pred = torch.where(fast, s_pair_va.argmax(1), lg_va.argmax(1))
        if float((pred == y_va).float().mean()) >= full_va - 0.0025:
            best_tau = tau
            break
    fast_te = margin_te >= best_tau
    pred_adapt = torch.where(fast_te, s_pair_te.argmax(1), lg_te.argmax(1))
    acc_adapt = float((pred_adapt == y_te).float().mean())
    frac_fast = float(fast_te.float().mean())
    avg_post_ops = 1280 + (1.0 - frac_fast) * ops_post

    # 6. Ceiling baseline: supervised linear probe h1 -> out (uses ground-truth labels y_tr!)
    Y_tr_oh = F.one_hot(y_tr, 10).double()
    Sigma_1y_true = ((h1_tr.double() - mon.mu1).T @ (Y_tr_oh - Y_tr_oh.mean(0))) / len(y_tr)
    W_sup = Theta1 @ Sigma_1y_true
    b_sup = Y_tr_oh.mean(0)
    acc_sup = float(((H1_te @ W_sup + b_sup).argmax(1) == y_te).float().mean())

    print(f"  Full base network (h1->h2->out)        : {100*full_acc:5.2f}%  (post-L1 ops: {ops_post:,} | total ops: {ops_total:,})")
    print(f"  Supervised linear ceiling (uses labels): {100*acc_sup:5.2f}%  (h1 -> out ceiling with ground-truth y_tr)")
    print(f"  Hebbian corr shortcut (h1 x y_hat)     : {100*acc_hebb:5.2f}%  (0 backprop, 0 labels; post-L1 ops: 1,280 = {ops_post/1280:.1f}x less)")
    print(f"  Pair-Monitor shortcut (h1 x y_hat, cov): {100*acc_pair_oh:5.2f}%  (0 backprop, 0 labels, discrete predictions)")
    print(f"  Pair-Monitor shortcut (h1 x logits)    : {100*acc_pair:5.2f}%  (0 backprop, 0 labels; gap vs full: {100*(acc_pair-full_acc):+5.2f} pts)")
    print(f"  Trinary -1/0/+1 Highway                : {100*acc_tri:5.2f}%  ({tri_nz}/1,280 active edges, add-only)")
    for k, d in pruned.items():
        print(f"  Pruned Highway ({k:8s})              : {100*d['acc']:5.2f}%  ({d['edges']:4d} edges = {ops_post/max(d['edges'],1):4.1f}x fewer post-L1 ops)")
    print(
        f"  Adaptive Early-Exit Highway            : {100*acc_adapt:5.2f}%  ({100*frac_fast:4.1f}% skip Layer 2; "
        f"post-L1 ops: {avg_post_ops:,.0f} = {ops_post/avg_post_ops:.2f}x faster post-L1; "
        f"total ops: {ops_l1 + avg_post_ops:,.0f} = {ops_total/(ops_l1 + avg_post_ops):.2f}x total)"
    )

    return {
        "full_base_acc": full_acc,
        "supervised_h1_ceiling": acc_sup,
        "ops_l1": ops_l1,
        "ops_post_l1": ops_post,
        "ops_total": ops_total,
        "hebbian_corr_acc": acc_hebb,
        "pair_shortcut_discrete_acc": acc_pair_oh,
        "pair_shortcut_logits_acc": acc_pair,
        "trinary_highway_acc": acc_tri,
        "trinary_active_edges": tri_nz,
        "pruned": pruned,
        "adaptive_highway": {
            "acc": acc_adapt,
            "frac_skip_l2": frac_fast,
            "avg_post_l1_ops": avg_post_ops,
            "post_l1_speedup": ops_post / avg_post_ops,
            "total_speedup": ops_total / (ops_l1 + avg_post_ops),
        },
    }


# =============================================================================
# TEST 5: Continual Learning With Zero Catastrophic Forgetting
# =============================================================================

def build_pair_features(H, mu, std, pair_i, pair_j, R_base):
    """Explicit secondary pair-monitor neurons: centered simultaneous firing z_i * z_j - R_base_ij."""
    Z = ((H - mu.float()) / std.float()).float()
    P = Z[:, pair_i] * Z[:, pair_j] - R_base[pair_i, pair_j].float()
    return Z, P


def select_monitored_pairs(mon, max_h1_pairs=1024):
    """Pick an explicit bank of pair-monitor neurons WITHOUT labels:
    all 2,016 pairs of h2 + top 1,024 highest-variance pairs of h1 = 3,040 explicit pair neurons."""
    # h2 pairs: all (64*63)/2 = 2,016
    i2, j2 = torch.triu_indices(mon.d2, mon.d2, offset=1)
    i2, j2 = i2 + mon.d1, j2 + mon.d1
    # h1 pairs: pick active pairs with highest firing variance p_i(1-p_i)*p_j(1-p_j) (unsupervised!)
    i1, j1 = torch.triu_indices(mon.d1, mon.d1, offset=1)
    v1 = mon.p_fire[: mon.d1] * (1.0 - mon.p_fire[: mon.d1])
    score1 = v1[i1] * v1[j1]
    top1 = score1.argsort(descending=True)[:max_h1_pairs]
    return torch.cat([i2, i1[top1]]), torch.cat([j2, j1[top1]])


def fit_ridge_slot(X, y, n_cls, lam=10.0):
    """Closed-form Hebbian/ridge readout (fast float32 Gram matmul, float64 solve)."""
    N, D = X.shape
    Y = F.one_hot(y, n_cls).float()
    mu = X.mean(0, keepdim=True)
    y_mu = Y.mean(0, keepdim=True)
    Xc = X - mu
    Yc = Y - y_mu
    if N <= D:
        K = (Xc @ Xc.T).double() + lam * torch.eye(N, dtype=torch.float64)
        A = torch.linalg.solve(K, Yc.double())
        W = (Xc.T.double() @ A).float()
    else:
        S = (Xc.T @ Xc).double() + lam * torch.eye(D, dtype=torch.float64)
        RHS = (Xc.T @ Yc).double()
        W = torch.linalg.solve(S, RHS).float()
    b = (y_mu - mu @ W)[0]
    return W, b


def continual_eval(
    label,
    base_net,
    mon,
    X_old_tr,
    y_old_tr,
    X_old_te,
    y_old_te,
    X_new_tr,
    y_new_tr,
    X_new_te,
    y_new_te,
    n_old,
    n_new,
):
    print(f"\n--- TEST 5 ({label}): Frozen {n_old} old classes -> Learn {n_new} unseen classes ---")
    H_old_tr = torch.cat(extract(base_net, X_old_tr)[:2], dim=1)
    H_old_te = torch.cat(extract(base_net, X_old_te)[:2], dim=1)
    lg_old_te = extract(base_net, X_old_te)[2]
    H_new_tr = torch.cat(extract(base_net, X_new_tr)[:2], dim=1)
    H_new_te = torch.cat(extract(base_net, X_new_te)[:2], dim=1)

    old_base_acc = float((lg_old_te.argmax(1) == y_old_te).float().mean())

    # 1. Naive Fine-Tuning Baseline (unfreeze base, train 3 epochs on new classes only)
    ft_net = copy.deepcopy(base_net)
    for p in ft_net.parameters():
        p.requires_grad_(True)
    ft_head = nn.Linear(64, n_old + n_new)
    with torch.no_grad():
        ft_head.weight[:n_old].copy_(ft_net.out.weight)
        ft_head.bias[:n_old].copy_(ft_net.out.bias)
    ft_net.out = ft_head
    opt = torch.optim.Adam(ft_net.parameters(), lr=1e-3)
    ft_net.train()
    for _ in range(3):
        for idx in torch.randperm(len(y_new_tr)).split(128):
            loss = F.cross_entropy(ft_net(X_new_tr[idx]), y_new_tr[idx] + n_old)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ft_net.eval()
    with torch.no_grad():
        ft_old_lg = extract(ft_net, X_old_te)[2]
        ft_new_lg = extract(ft_net, X_new_te)[2]
        ft_old_task = float((ft_old_lg[:, :n_old].argmax(1) == y_old_te).float().mean())
        ft_old_joint = float((ft_old_lg.argmax(1) == y_old_te).float().mean())
        ft_new_task = float((ft_new_lg[:, n_old:].argmax(1) == y_new_te).float().mean())
        ft_joint_all = float(
            (torch.cat([ft_old_lg, ft_new_lg]).argmax(1) == torch.cat([y_old_te, y_new_te + n_old])).float().mean()
        )
    print(
        f"  Naive Fine-Tuning (unfrozen base)  : old-task {100*ft_old_task:5.1f}% (was {100*old_base_acc:5.1f}% -> "
        f"{100*(ft_old_task-old_base_acc):+5.1f} pts!), new-task {100*ft_new_task:5.1f}%, joint {100*ft_joint_all:5.1f}%"
    )

    # 2. Frozen Base: compare 1st-Order Single-Neuron Slots vs 2nd-Order Pair-Monitor Slots
    # Explicit bank of 3,040 pair-monitor neurons (selected unsupervised!)
    pi, pj = select_monitored_pairs(mon, max_h1_pairs=1024)
    Z_new_te, P_new_te = build_pair_features(H_new_te, mon.mu, mon.std, pi, pj, mon.R)
    Z_old_te, P_old_te = build_pair_features(H_old_te, mon.mu, mon.std, pi, pj, mon.R)
    Z_new_tr, P_new_tr = build_pair_features(H_new_tr, mon.mu, mon.std, pi, pj, mon.R)
    Z_old_tr, P_old_tr = build_pair_features(H_old_tr, mon.mu, mon.std, pi, pj, mon.R)

    # Normalize feature blocks so prototype cosine / ridge balances 1st & 2nd order cleanly
    def norm_rows(A):
        return A / A.norm(dim=1, keepdim=True).clamp(min=1e-8)

    Z_new_tr_n, Z_new_te_n = norm_rows(Z_new_tr), norm_rows(Z_new_te)
    P_new_tr_n, P_new_te_n = norm_rows(P_new_tr), norm_rows(P_new_te)
    ZP_new_tr = torch.cat([Z_new_tr_n, P_new_tr_n], dim=1)
    ZP_new_te = torch.cat([Z_new_te_n, P_new_te_n], dim=1)

    shots_results = {}
    for shots in (1, 5, 20, "full"):
        n_trials = 5 if shots != "full" else 1
        acc_single_proto, acc_pair_proto, acc_single_ridge, acc_pair_ridge = [], [], [], []
        for trial in range(n_trials):
            if shots == "full":
                sub = torch.arange(len(y_new_tr))
            else:
                g = torch.Generator().manual_seed(100 + trial)
                idxs = []
                for c in range(n_new):
                    c_idx = (y_new_tr == c).nonzero(as_tuple=True)[0]
                    idxs.append(c_idx[torch.randperm(len(c_idx), generator=g)[:shots]])
                sub = torch.cat(idxs)
            ys = y_new_tr[sub]

            # (a) 1st-Order Single-Neuron Hebbian Prototype (mean normalized z per class)
            proto_z = torch.stack([norm_rows(Z_new_tr_n[sub][ys == c].mean(0, keepdim=True))[0] for c in range(n_new)])
            acc_single_proto.append(float(((Z_new_te_n @ proto_z.T).argmax(1) == y_new_te).float().mean()))

            # (b) 2nd-Order Pair-Monitor Hebbian Prototype (mean base-surprising pair vector per class)
            proto_p = torch.stack([norm_rows(P_new_tr_n[sub][ys == c].mean(0, keepdim=True))[0] for c in range(n_new)])
            acc_pair_proto.append(float(((P_new_te_n @ proto_p.T).argmax(1) == y_new_te).float().mean()))

            # (c) 1st-Order Single-Neuron Ridge Slot (frozen base, 192 features)
            W_s, b_s = fit_ridge_slot(Z_new_tr_n[sub], ys, n_new, lam=1.0 if shots != "full" else 10.0)
            acc_single_ridge.append(float(((Z_new_te_n @ W_s + b_s).argmax(1) == y_new_te).float().mean()))

            # (d) 2nd-Order Pair-Monitor Ridge Slot (frozen base, 192 single + 4,064 explicit pair neurons)
            W_p, b_p = fit_ridge_slot(ZP_new_tr[sub], ys, n_new, lam=2.0 if shots != "full" else 50.0)
            acc_pair_ridge.append(float(((ZP_new_te @ W_p + b_p).argmax(1) == y_new_te).float().mean()))

        key = f"{shots}_shot" if shots != "full" else "full"
        shots_results[key] = {
            "old_retention_task": old_base_acc,
            "forgetting_task": 0.0,
            "single_proto": float(np.mean(acc_single_proto)),
            "pair_proto": float(np.mean(acc_pair_proto)),
            "single_ridge": float(np.mean(acc_single_ridge)),
            "pair_ridge": float(np.mean(acc_pair_ridge)),
        }
        r = shots_results[key]
        print(
            f"  Frozen Base ({key:7s}) [old={100*old_base_acc:5.1f}%, 0.0% forget] : "
            f"1st-proto {100*r['single_proto']:5.1f}% | 2nd-pair-proto {100*r['pair_proto']:5.1f}% | "
            f"1st-linear {100*r['single_ridge']:5.1f}% | 2nd-pair-monitor {100*r['pair_ridge']:5.1f}% "
            f"(pair gain: {100*(r['pair_ridge']-r['single_ridge']):+5.1f} pts)"
        )

    # 3. HONEST JOINT (CLASS-INCREMENTAL) EVALUATION: old + new TOGETHER with NO task oracle!
    # Fit joint 1st-order vs joint 2nd-order Pair-Monitor readout over (old + new) on frozen base
    # (note: uses frozen base's saved class pair/single summaries or replay of features — ZERO weight updates to base!)
    Z_old_tr_n, Z_old_te_n = norm_rows(Z_old_tr), norm_rows(Z_old_te)
    P_old_tr_n, P_old_te_n = norm_rows(P_old_tr), norm_rows(P_old_te)
    ZP_old_tr = torch.cat([Z_old_tr_n, P_old_tr_n], dim=1)
    ZP_old_te = torch.cat([Z_old_te_n, P_old_te_n], dim=1)

    # Joint 1: Prototype-only (zero old data replay needed — only 1 prototype vector stored per old class!)
    proto_old_z = torch.stack([norm_rows(Z_old_tr_n[y_old_tr == c].mean(0, keepdim=True))[0] for c in range(n_old)])
    proto_new_z = torch.stack([norm_rows(Z_new_tr_n[y_new_tr == c].mean(0, keepdim=True))[0] for c in range(n_new)])
    proto_all_z = torch.cat([proto_old_z, proto_new_z], dim=0)

    proto_old_zp = torch.stack([norm_rows(ZP_old_tr[y_old_tr == c].mean(0, keepdim=True))[0] for c in range(n_old)])
    proto_new_zp = torch.stack([norm_rows(ZP_new_tr[y_new_tr == c].mean(0, keepdim=True))[0] for c in range(n_new)])
    proto_all_zp = torch.cat([proto_old_zp, proto_new_zp], dim=0)

    y_joint_te = torch.cat([y_old_te, y_new_te + n_old])
    Z_joint_te = torch.cat([Z_old_te_n, Z_new_te_n], dim=0)
    ZP_joint_te = torch.cat([ZP_old_te, ZP_new_te], dim=0)

    j_proto_1 = float(((Z_joint_te @ proto_all_z.T).argmax(1) == y_joint_te).float().mean())
    j_proto_2 = float(((ZP_joint_te @ proto_all_zp.T).argmax(1) == y_joint_te).float().mean())

    # Joint 2: OOD-Gated Routing (ZERO old-class training replay! Base predicts 0-9, Pair-Monitor gates old vs new!)
    # Uses scale-invariant L2-normalized Pair Prediction Surprise (works equally well for step & ReLU)
    _, W_norm_gate = mon.precision(mon.Sigma_norm, lam=0.05)
    def gate_score(H):
        Hn = H.double() / H.double().norm(dim=1, keepdim=True).clamp(min=1e-6)
        return ((Hn - (mon.mu_norm + (Hn - mon.mu_norm) @ W_norm_gate.T)) ** 2).sum(1)
    m_old_tr = gate_score(H_old_tr[:5000])
    m_new_tr = gate_score(H_new_tr[:5000])
    m_old_te = gate_score(H_old_te)
    m_new_te = gate_score(H_new_te)
    # Pick gate threshold maximizing balanced routing accuracy on train sample
    cands = torch.quantile(torch.cat([m_old_tr, m_new_tr]), torch.linspace(0.1, 0.9, 41, dtype=torch.float64))
    best_th, best_r = float(cands[0]), -1.0
    for th in cands:
        r_acc = 0.5 * float((m_old_tr <= th).float().mean()) + 0.5 * float((m_new_tr > th).float().mean())
        if r_acc > best_r:
            best_r, best_th = r_acc, float(th)

    W_new_pair, b_new_pair = fit_ridge_slot(ZP_new_tr, y_new_tr, n_new, lam=50.0)
    lg_new_te = extract(base_net, X_new_te)[2]
    # Route: if Pair-Monitor says "known distribution" (m <= th) -> frozen base; else -> new Pair-Monitor slot!
    m_joint = torch.cat([m_old_te, m_new_te])
    pred_old_branch = torch.cat([lg_old_te.argmax(1), lg_new_te.argmax(1)])
    pred_new_branch = (ZP_joint_te @ W_new_pair + b_new_pair).argmax(1) + n_old
    pred_gated = torch.where(m_joint <= best_th, pred_old_branch, pred_new_branch)
    j_gated_all = float((pred_gated == y_joint_te).float().mean())
    j_gated_old = float((pred_gated[: len(y_old_te)] == y_old_te).float().mean())
    j_gated_new = float((pred_gated[len(y_old_te) :] == (y_new_te + n_old)).float().mean())
    gate_auc, _ = exact_auroc(m_old_te, m_new_te)

    # Joint 3: Full-feature ridge (upper bound if old-feature sufficient stats X^T X are retained — note:
    # ridge only needs the D x D Gram matrix & D x C class sums, NO raw old images stored!)
    X_all_1 = torch.cat([Z_old_tr_n, Z_new_tr_n], dim=0)
    X_all_2 = torch.cat([ZP_old_tr, ZP_new_tr], dim=0)
    y_all = torch.cat([y_old_tr, y_new_tr + n_old])
    Wj1, bj1 = fit_ridge_slot(X_all_1, y_all, n_old + n_new, lam=20.0)
    Wj2, bj2 = fit_ridge_slot(X_all_2, y_all, n_old + n_new, lam=50.0)
    p_j1 = (Z_joint_te @ Wj1 + bj1).argmax(1)
    p_j2 = (ZP_joint_te @ Wj2 + bj2).argmax(1)
    j_ridge_1 = float((p_j1 == y_joint_te).float().mean())
    j_ridge_2 = float((p_j2 == y_joint_te).float().mean())
    j_ridge_2_old = float((p_j2[: len(y_old_te)] == y_old_te).float().mean())
    j_ridge_2_new = float((p_j2[len(y_old_te) :] == (y_new_te + n_old)).float().mean())

    print(f"  Joint {n_old + n_new}-class (NO task oracle!):")
    print(f"    Naive fine-tuning                  : {100*ft_joint_all:5.1f}%  (old={100*ft_old_joint:4.1f}%, new={100*ft_new_task:4.1f}%)")
    print(f"    Prototypes only: 1st vs 2nd-pair   : {100*j_proto_1:5.1f}% vs {100*j_proto_2:5.1f}%")
    print(f"    Pair-OOD-Gated (0 old replay!)     : {100*j_gated_all:5.1f}%  (old={100*j_gated_old:4.1f}%, new={100*j_gated_new:4.1f}%, gate AUROC={100*gate_auc:.1f}%)")
    print(f"    Gram-stat Ridge: 1st vs 2nd-pair   : {100*j_ridge_1:5.1f}% vs {100*j_ridge_2:5.1f}%  (pair: old={100*j_ridge_2_old:4.1f}%, new={100*j_ridge_2_new:4.1f}%)")

    return {
        "old_base_acc": old_base_acc,
        "naive_finetune": {
            "old_task": ft_old_task,
            "old_joint": ft_old_joint,
            "new_task": ft_new_task,
            "joint_all": ft_joint_all,
        },
        "shots": shots_results,
        "joint_no_oracle": {
            "proto_1st": j_proto_1,
            "proto_2nd_pair": j_proto_2,
            "ood_gated_all": j_gated_all,
            "ood_gated_old": j_gated_old,
            "ood_gated_new": j_gated_new,
            "gate_auroc": gate_auc,
            "gram_ridge_1st": j_ridge_1,
            "gram_ridge_2nd_pair": j_ridge_2,
            "gram_ridge_2nd_old": j_ridge_2_old,
            "gram_ridge_2nd_new": j_ridge_2_new,
        },
    }


# =============================================================================
# Visual Diagnostic Figure
# =============================================================================

def make_plot(all_res, step_mon, step_net, X_te, y_te):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=140)
    fig.suptitle(
        "Co-Firing Pair Monitor on a Basic Universal Perceptron (784 -> 128 -> 64 -> 10, MNIST)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Sorted Pair-Correlation Matrix R2 (64x64) ordered by unsupervised spectral community
    ax = axes[0, 0]
    A = step_mon.R2.clone().clamp(min=0.0)
    A.fill_diagonal_(0.0)
    deg = A.sum(1).clamp(min=1e-6)
    L = torch.eye(64, dtype=torch.float64) - deg.pow(-0.5)[:, None] * A * deg.pow(-0.5)[None, :]
    _, ev = torch.linalg.eigh(L)
    V = ev[:, :10]
    V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-8)
    comm, _ = kmeans(V, K=10, seed=0)
    order = np.argsort(comm)
    R_ord = step_mon.R2.numpy()[np.ix_(order, order)]
    im = ax.imshow(R_ord, cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    ax.set_title("1. Discovered Pair Graph R (h2, 0 labels)")
    ax.set_xlabel("h2 neuron (grouped by community)")
    ax.set_ylabel("h2 neuron")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel 2: Test 1 - Composition synergy example (top synergistic pair receptive fields!)
    ax = axes[0, 1]
    ex = all_res["step"]["test1"]["synergy"]["top_examples"][0]
    h1_te, _, _ = extract(step_net, X_te)
    fi = (h1_te[:, ex["i"]] > 0)
    fj = (h1_te[:, ex["j"]] > 0)
    img_i = X_te[fi].mean(0).view(28, 28).numpy()
    img_j = X_te[fj].mean(0).view(28, 28).numpy()
    img_ij = X_te[fi & fj].mean(0).view(28, 28).numpy()
    strip = np.concatenate([img_i, np.ones((28, 2)) * 0.5, img_j, np.ones((28, 2)) * 0.5, img_ij], axis=1)
    ax.imshow(strip, cmap="magma")
    ax.set_xticks([14, 44, 74])
    ax.set_xticklabels(
        [
            f"n{ex['i']}\n'{ex['dig_i']}' {100*ex['pur_i']:.0f}%",
            f"n{ex['j']}\n'{ex['dig_j']}' {100*ex['pur_j']:.0f}%",
            f"BOTH\n'{ex['dig_ij']}' {100*ex['pur_ij']:.0f}%",
        ],
        fontsize=9,
    )
    ax.set_yticks([])
    ax.set_title(f"1B. Layer-1 Composition Pair (+{100*ex['gain']:.0f} pts)")

    # Panel 3: Test 2 - Occlusion & Lesion Healing (JR-BitNet vs Step)
    ax = axes[0, 2]
    r2 = all_res["JR-BitNet"]["test2"]
    scens = ["bottom_half_50pct", "center_box_12x12", "pixel_dropout_60pct", "hidden_lesion_40pct"]
    lbls = ["Bottom 50%", "Center 12x12", "60% Drop", "40% Lesion"]
    x = np.arange(len(scens))
    w = 0.22
    raw = [100 * r2[s]["raw_base"] for s in scens]
    ctrl = [100 * max(r2[s]["scalar_gain"], r2[s]["single_mean"]) for s in scens]
    p_prec = [100 * r2[s]["pair_precision"] for s in scens]
    p_jnt = [100 * r2[s]["pair_joint_h1h2"] for s in scens]
    ax.bar(x - 1.5 * w, raw, w, label="Raw base", color="#888888")
    ax.bar(x - 0.5 * w, ctrl, w, label="Best 1st-order ctrl", color="#ccaa55")
    ax.bar(x + 0.5 * w, p_prec, w, label="Pair-Prec (h1)", color="#3377cc")
    ax.bar(x + 1.5 * w, p_jnt, w, label="Pair-Joint (h1+h2)", color="#22aa77")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=9)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("2. Zero-Shot Healing (JR-BitNet, frozen)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Test 3 - OOD Detection AUROC across 5 OOD sets (showing ReLU raw vs scale-invariant pair fix!)
    ax = axes[1, 0]
    r3 = all_res["JR-BitNet"]["test3"]
    oods = ["Pixel-Shuffled MNIST", "Fashion-MNIST", "EMNIST Letters (A-Z)", "Upside-Down MNIST", "Chimera Digits (L/R mix)"]
    short = ["Shuffled", "Fashion", "Letters", "UpsideDn", "Chimera"]
    x = np.arange(len(oods))
    w = 0.16
    for idx, (m, col, lbl) in enumerate(
        [
            ("Softmax MSP", "#999999", "Softmax MSP"),
            ("1st-Order NLL", "#dd5555", "1st-Order (no pairs)"),
            ("Pair Raw Surprise", "#ccaa55", "Pair Raw (ReLU)"),
            ("Pair BinFire Surprise", "#5588cc", "Pair BinFire (h>0)"),
            ("Pair Norm Surprise", "#22aa77", "Pair Norm (h/||h||)"),
        ]
    ):
        vals = [100 * r3[o][m]["auroc"] for o in oods]
        ax.bar(x + (idx - 2.0) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("AUROC (%)")
    ax.set_ylim(40, 103)
    ax.set_title("3. OOD Detection (JR-BitNet: Raw vs Scale-Inv Pairs)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 5: Test 4 - Multi-Hop Shortcut & Highway Pruning
    ax = axes[1, 1]
    r4_s = all_res["step"]["test4"]
    r4_b = all_res["JR-BitNet"]["test4"]
    bars = [
        ("Full Net\n(8,832)", r4_s["full_base_acc"], r4_b["full_base_acc"]),
        ("Adaptive\nHighway", r4_s["adaptive_highway"]["acc"], r4_b["adaptive_highway"]["acc"]),
        ("1-Hop\n(1,280)", r4_s["pair_shortcut_logits_acc"], r4_b["pair_shortcut_logits_acc"]),
        ("Trinary\n1-Hop", r4_s["trinary_highway_acc"], r4_b["trinary_highway_acc"]),
        ("Top 25%\n(320)", r4_s["pruned"]["top_25pct"]["acc"], r4_b["pruned"]["top_25pct"]["acc"]),
        ("Top 10%\n(128)", r4_s["pruned"]["top_10pct"]["acc"], r4_b["pruned"]["top_10pct"]["acc"]),
    ]
    x = np.arange(len(bars))
    ax.bar(x - 0.18, [100 * b[1] for b in bars], 0.36, label="Step (0/1)", color="#5588cc")
    ax.bar(x + 0.18, [100 * b[2] for b in bars], 0.36, label="JR-BitNet (ReLU)", color="#22aa77")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(60, 100)
    ax.set_title("4. 1-Hop Pair Shortcuts (0 backprop)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 6: Test 5A - Continual Learning (Frozen 0-9 -> EMNIST A-J)
    ax = axes[1, 2]
    r5 = all_res["JR-BitNet"]["test5A_letters"]
    shots = ["1_shot", "5_shot", "20_shot", "full"]
    slbl = ["1-shot", "5-shot", "20-shot", "Full"]
    x = np.arange(len(shots))
    ax.plot(x, [100 * r5["shots"][s]["single_proto"] for s in shots], "o--", color="#cc8844", label="1st-order proto")
    ax.plot(x, [100 * r5["shots"][s]["pair_proto"] for s in shots], "s--", color="#cc5555", label="2nd-pair proto")
    ax.plot(x, [100 * r5["shots"][s]["single_ridge"] for s in shots], "o-", color="#5588cc", label="1st-order linear")
    ax.plot(x, [100 * r5["shots"][s]["pair_ridge"] for s in shots], "s-", color="#22aa77", lw=2.2, label="2nd-pair monitor")
    ax.set_xticks(x)
    ax.set_xticklabels(slbl, fontsize=9)
    ax.set_ylabel("Unseen A-J Test Accuracy (%)")
    ax.set_ylim(15, 95)
    ax.set_title("5A. Frozen 0-9 -> Unseen Letters A-J (0% forget)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = HERE / "pair_monitor_report.png"
    plt.savefig(out_png)
    plt.close(fig)
    print(f"\nSaved diagnostic chart -> {out_png}")


# =============================================================================
# Main runner
# =============================================================================

def run_for_setting(label, setting, mnist_data, ood_sets, emnist_data):
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = mnist_data
    (Xe_tr, ye_tr), (Xe_te, ye_te) = emnist_data
    # Subset EMNIST to first 10 letters A-J (classes 0..9)
    m_tr, m_te = ye_tr < 10, ye_te < 10
    X_aj_tr, y_aj_tr = Xe_tr[m_tr], ye_tr[m_tr]
    X_aj_te, y_aj_te = Xe_te[m_te], ye_te[m_te]

    print(f"\n{'=' * 88}")
    print(f"BASE NETWORK: {setting}  (784 -> 128 -> 64 -> 10, trinary -1/0/+1 weights)")
    print(f"{'=' * 88}")
    net, va_acc, tr_s = train_base(setting, X_tr, y_tr, X_va, y_va, n_out=10, epochs=10, seed=0)
    h1_tr, h2_tr, lg_tr = extract(net, X_tr)
    h1_va, h2_va, lg_va = extract(net, X_va)
    h1_te, h2_te, lg_te = extract(net, X_te)
    te_acc = float((lg_te.argmax(1) == y_te).float().mean())
    print(
        f"  Trained in {tr_s:.1f} s | val {100*va_acc:.2f}% | held-out test {100*te_acc:.2f}% | "
        f"mean firing rate: h1={100*float((h1_tr>0).float().mean()):.1f}%, h2={100*float((h2_tr>0).float().mean()):.1f}%"
    )

    t0 = time.time()
    mon = PairMonitor(h1_tr, h2_tr, lg_tr)
    print(f"  Pair-Monitor observed 54,000 unlabeled digits (192 neurons = 18,336 pairs) in {time.time()-t0:.2f} s")

    t1 = test1_discovery(mon, h1_tr, h2_tr, y_tr, h1_te, h2_te, X_te, y_te)
    t2 = test2_healing(net, mon, X_va, y_va, X_te, y_te)
    t3 = test3_ood(net, mon, X_te, ood_sets)
    t4 = test4_shortcuts(net, mon, h1_tr, y_tr, h1_va, y_va, h1_te, lg_te, y_te)
    t5a = continual_eval(
        "5A: 0-9 -> Letters A-J",
        net,
        mon,
        X_tr,
        y_tr,
        X_te,
        y_te,
        X_aj_tr,
        y_aj_tr,
        X_aj_te,
        y_aj_te,
        n_old=10,
        n_new=10,
    )

    # Test 5B: Split-MNIST (train a fresh base network ONLY on digits 0-4, freeze, learn 5-9)
    m04_tr, m04_va, m04_te = y_tr < 5, y_va < 5, y_te < 5
    m59_tr, m59_te = y_tr >= 5, y_te >= 5
    net04, _, _ = train_base(setting, X_tr[m04_tr], y_tr[m04_tr], X_va[m04_va], y_va[m04_va], n_out=5, epochs=10, seed=1)
    h1_04, h2_04, lg_04 = extract(net04, X_tr[m04_tr])
    mon04 = PairMonitor(h1_04, h2_04, lg_04)
    t5b = continual_eval(
        "5B: Split-MNIST 0-4 -> 5-9",
        net04,
        mon04,
        X_tr[m04_tr],
        y_tr[m04_tr],
        X_te[m04_te],
        y_te[m04_te],
        X_tr[m59_tr],
        y_tr[m59_tr] - 5,
        X_te[m59_te],
        y_te[m59_te] - 5,
        n_old=5,
        n_new=5,
    )

    res = {
        "setting": setting,
        "base": {"val_acc": va_acc, "test_acc": te_acc, "train_s": tr_s},
        "test1": t1,
        "test2": t2,
        "test3": t3,
        "test4": t4,
        "test5A_letters": t5a,
        "test5B_split_mnist": t5b,
    }
    return res, mon, net


def main():
    t_start = time.time()
    mnist_data = mnist_splits()
    (_, _), (_, _), (X_te, y_te) = mnist_data
    X_fashion = load_fashion_test()
    emnist_data = load_emnist_letters()
    _, (Xe_te, _) = emnist_data
    ood_sets = make_ood_sets(X_te, y_te, X_fashion, Xe_te)

    all_res = {}
    step_res, step_mon, step_net = run_for_setting("step", "Trinary In, Perceptron (step)", mnist_data, ood_sets, emnist_data)
    all_res["step"] = step_res
    bit_res, _, _ = run_for_setting("JR-BitNet", "JR-BitNet", mnist_data, ood_sets, emnist_data)
    all_res["JR-BitNet"] = bit_res

    make_plot(all_res, step_mon, step_net, X_te, y_te)
    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(all_res, indent=2))
    print(f"Saved full results -> {out_json}  (total time: {time.time() - t_start:.1f} s)")


if __name__ == "__main__":
    main()
