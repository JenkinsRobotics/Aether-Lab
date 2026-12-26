"""
JR-STANDARD BRAIN CONFIGURATION v3.0 — SCALABLE PURE UNIVERSAL PERCEPTRON EDITION (`StandardBrainV3`)
=====================================================================================================

Upgrades `StandardBrainV2` (`Demo 22`) by eliminating ALL `O(D^2)` hand-engineered `x_i * x_j` pair tables
and fixing `v2`'s remaining `T2` & `T5` tradeoffs while scaling linearly `O(K * D)` to raw high-dimensional
Pure-UP cortical embeddings (`48-D`–`128-D` visual/auditory matrices):

  1. **Zero `BioNeuron` (`body="bio"`) & Zero `.backward()` at Runtime (`assert verify_zero_bio()`)**:
     Every gate, working-memory latch, coincidence assembly, and neuromodulator controller is a 100% Pure
     Universal Perceptron (`JR-BitNet`, `Trinary In, Perceptron (step)`, `Universal(..., body="leaky")`).

  2. **Surprise-Recruited Pure-UP Coincidence Assemblies (`SurpriseRecruitedUPHidden`, `O(K * D)`)**:
     Replaces `v1/v2`'s explicit `O(D^2)` pairwise `x_i * x_j` expansion!
     - Feeds biological ON/OFF trinary channels `z_on_off = [z == +1, z == -1] in {0, 1}^{2D}` into a bank
       of `K = 16` Pure `JR-BitNet` Universal Perceptrons (`h_k = ReLU(w_k @ z_on_off - (||w_k||_1 - 0.5))`).
     - Starts `100%` dormant (`w_k = 0`) so low-shot linear physics (`T4`, `T6`) learn in 3 shots with zero dilution.
     - After linear maturity (`>= 20` experiences), residual prediction surprises (`|err| > 0.42`) recruit and
       refine competitive prototypes `m_k <- 0.84 * m_k + 0.16 * z_on_off`. Distractor bits (`50/50` -> `0.50`)
       automatically fall below `0.76` and prune to **exact `0`**, while shared causal conjunctions (`2`-way,
       `3`-way, or `k`-way!) lock to `+1`, forming exact multiplier-free Kleene `AND` assemblies!

  3. **Adaptive-Sparsity `TwoStageEpisodicBank` (`Fixes v2's T2 Drop`)**:
     `Demo 22` revealed `torch.quantile(..., 0.35)` zeroed out `0.7`-weighted `t-1 / t-2` temporal delay taps
     on compact keys (`T2`). `StandardBrainV3` uses `sparsity_q = 0.0` on already-trinary compact keys (`dim <= 48`)
     and `0.30` on high-D cortical embeddings (`dim > 48`), backed by `modules.rans_pack` lossless export.

  4. **Conflict-Checked `ActiveSequenceMemory` (`Fixes v2's -5.2 pt T2 Sequence Interference`)**:
     Tracks deterministic consistency per context trace: if the same sensory sequence prefix leads to two
     conflicting actions (as in non-deterministic streams like `T2`), that trace is marked `ambiguous` and never
     overrides the Macro-Latch Cortex, while deterministic multi-step branches (`T7`) still lock to `100%`!

  5. **L2/3 Cross-Group Peer Surprise Gate + Localized `NE` Neuromodulator (`Demo 22` Winner)**:
     Retains `OnlineGroupSurpriseMonitor` (`T8` broken-sensor muting) and localized `NE` learning-rate unlock
     (`use_ne_habit_release=False`, preventing collateral `W_neg` hazard amnesia on `T6`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "Universal Bio-Perceptron").exists()), Path(__file__).resolve().parents[2])
for p in (str(ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron"), str(ROOT / "Universal Bio-Perceptron")):
    if p not in sys.path:
        sys.path.insert(0, p)

import universal_neuron as U  # noqa: E402
import modules as M  # noqa: E402


@dataclass
class StandardBrainV3Config:
    n_sense: int
    n_actions: int
    n_drives: int = 1
    n_context_latches: int = 0
    temporal_taps: int = 3
    n_recruited_up_units: int = 16     # Scalable O(K * D) Pure-UP Coincidence Assemblies (0 hand-coded pairs!)
    n_sensory_groups: int = 1
    use_homeostasis: bool = True
    use_recruited_up_hidden: bool = True
    use_episodic: bool = True
    use_principles: bool = True
    use_modulator: bool = True
    use_l23_surprise_gate: bool = True
    use_sequence_memory: bool = True
    use_trigger_gate: bool = True
    elig_decay: float = 0.78
    episodic_exception_thr: float = 0.84
    episodic_familiar_thr: float = 0.76


def ternary_row_quantize(w: np.ndarray) -> np.ndarray:
    """Strict Universal Perceptron BitNet per-row quantization: `{-1, 0, +1} * row_scale`."""
    squeeze = w.ndim == 1
    if squeeze:
        w = w[None, :]
    ab = np.abs(w)
    mx = np.max(ab, axis=1, keepdims=True) + 1e-6
    thr = np.maximum(0.14, 0.34 * mx)
    tri = np.where(w > thr, 1.0, np.where(w < -thr, -1.0, 0.0))
    scales = np.zeros((w.shape[0], 1), dtype=np.float64)
    for r in range(w.shape[0]):
        nz = ab[r, tri[r] != 0]
        scales[r, 0] = float(np.mean(nz)) if len(nz) > 0 else 0.0
    out = tri * scales
    return out[0] if squeeze else out


class SurpriseRecruitedUPHidden:
    """Pure Universal Perceptron (`JR-BitNet`: `ReLU(W_tri @ z_on_off + b)`) Coincidence-Assembly Layer!
    Replaces `O(D^2)` manual pair features with `K` competitive trinary Universal Perceptrons that start
    dormant (`0` active weights) and recruit/refine via local Hebbian intersection on high-error states (`0` backprop!).
    """

    def __init__(self, n_sense: int, n_units: int = 16) -> None:
        self.in_dim = 2 * n_sense
        self.K = n_units
        # Authentic Pure Universal Perceptron (`JR-BitNet`, `self.bio == False`!)
        self.up_layer = U.Universal(self.in_dim, self.K, **U.CONFIGS["JR-BitNet"])
        assert not self.up_layer.bio, "SurpriseRecruitedUPHidden must have ZERO BioNeuron cells!"
        self.proto_ema = np.zeros((self.K, self.in_dim), dtype=np.float64)
        self.w_tri = np.zeros((self.K, self.in_dim), dtype=np.float64)
        self.bias = np.full(self.K, -10.0, dtype=np.float64)
        self.counts = np.zeros(self.K, dtype=np.int32)
        self.polarity = np.zeros(self.K, dtype=np.int32)  # +1 = positive surprise, -1 = negative surprise
        self._sync_to_universal()

    def _sync_to_universal(self) -> None:
        with torch.no_grad():
            M.unbake_trinary(self.up_layer)
            w_t = torch.from_numpy(self.w_tri.astype(np.float32))
            s = float(w_t.abs().mean().item())
            eff_s = s if s > 1e-6 else 1.0
            self.up_layer.win.parametrizations.weight.original.copy_(w_t)
            # Scale bias by `_Ternary`'s exact layer scale `eff_s` so `(eff_s * w_tri @ z + eff_s * bias) / eff_s == w_tri @ z + bias`!
            self.up_layer.win.bias.copy_(torch.from_numpy((self.bias * eff_s).astype(np.float32)))
            M.bake_trinary(self.up_layer)
            self._inv_scale = 1.0 / eff_s
            self._w_baked_np = self.up_layer.win.weight.detach().numpy().astype(np.float64)
            self._b_baked_np = self.up_layer.win.bias.detach().numpy().astype(np.float64)

    @staticmethod
    def make_on_off(x_clean: np.ndarray) -> np.ndarray:
        on = (x_clean > 0.28).astype(np.float64)
        off = (x_clean < -0.28).astype(np.float64)
        return np.concatenate([on, off])

    @torch.no_grad()
    def forward(self, x_clean: np.ndarray, enabled: bool = True) -> np.ndarray:
        if not enabled or self.K == 0 or int(np.max(self.counts)) < 3:
            return np.zeros(self.K, dtype=np.float64)
        z_oo = self.make_on_off(x_clean)
        # Uses exact baked weights of `self.up_layer` (`JR-BitNet` `ReLU(W_baked @ z_oo + b_baked) * inv_scale`)
        return np.maximum(0.0, self._w_baked_np @ z_oo + self._b_baked_np) * self._inv_scale

    def recruit_or_refine(self, x_clean: np.ndarray, signed_err: float) -> bool:
        """Local Hebbian intersection update (`0` `.backward()`): common causal features reinforce to `1.0`
        while `50/50` distractor channels average to `0.50 < 0.74` and prune automatically to `0`!"""
        if self.K == 0 or abs(signed_err) < 0.42:
            return False
        pol = 1 if signed_err > 0 else -1
        z_oo = self.make_on_off(x_clean)
        n_act = float(np.sum(z_oo))
        if n_act < 2.0:
            return False

        # Find best matching active unit of the same surprise polarity
        best_k, best_ov = -1, -1.0
        for k in range(self.K):
            if self.counts[k] > 0 and self.polarity[k] == pol:
                denom = max(1.0, float(np.linalg.norm(self.proto_ema[k]) * np.linalg.norm(z_oo)))
                ov = float(np.dot(self.proto_ema[k], z_oo)) / denom
                if ov > best_ov:
                    best_ov, best_k = ov, k

        changed = False
        if best_k >= 0 and best_ov >= 0.48:
            alpha = 0.24 if self.counts[best_k] < 8 else 0.12
            self.proto_ema[best_k] = (1.0 - alpha) * self.proto_ema[best_k] + alpha * z_oo
            self.counts[best_k] += 1
            target_k = best_k
            changed = True
        else:
            # Recruit an unused slot (or recycle lowest-count immature slot of matching polarity)
            empty = [k for k in range(self.K) if self.counts[k] == 0]
            if empty:
                target_k = empty[0]
                self.proto_ema[target_k] = z_oo.copy()
                self.counts[target_k] = 1
                self.polarity[target_k] = pol
                changed = True
            else:
                return False

        # Quantize `proto_ema[target_k]` into sparse trinary `{0, +1}` coincidence detector once `counts >= 3`
        if self.counts[target_k] >= 3:
            w_bin = (self.proto_ema[target_k] >= 0.74).astype(np.float64)
            deg = float(np.sum(w_bin))
            if 2.0 <= deg <= max(6.0, 0.65 * (self.in_dim // 2)):
                self.w_tri[target_k] = w_bin
                # Exact Kleene AND threshold: fires `+0.55` iff ALL `deg` causal channels are simultaneously active!
                self.bias[target_k] = -(deg - 0.55)
            else:
                self.w_tri[target_k].fill(0.0)
                self.bias[target_k] = -10.0
            self._sync_to_universal()
        return changed


class AdaptiveTwoStageEpisodic:
    """Fast NumPy-accelerated twin of `modules.TwoStageEpisodicBank` (`1-bit sign prefilter -> sparse trinary rerank`
    with adaptive sparsity `q = 0.0` for `dim <= 48` so temporal `0.7` delay taps are NEVER erased!) + `rans_pack` export.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.sparsity_q = 0.0 if dim <= 48 else 0.30
        self.keys_1bit = np.zeros((0, dim), dtype=np.int8)
        self.keys_tri = np.zeros((0, dim), dtype=np.int8)
        self.actions: List[int] = []
        self.outcomes: List[np.ndarray] = []
        self.is_exc: List[bool] = []

    def __len__(self) -> int:
        return len(self.outcomes)

    def _encode_one(self, vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b1 = np.where(vec >= 0.0, 1, -1).astype(np.int8)
        ab = np.abs(vec)
        thr = max(1e-5, float(np.quantile(ab, self.sparsity_q))) if self.sparsity_q > 0.0 else 1e-5
        tri = np.where(ab >= thr, np.sign(vec), 0).astype(np.int8)
        return b1, tri

    def query(self, key_np: np.ndarray, thr: float = 0.76) -> Tuple[float, Optional[int], Optional[np.ndarray], bool, int]:
        n = len(self.outcomes)
        if n == 0 or float(np.linalg.norm(key_np)) < 1e-5:
            return 0.0, None, None, False, -1
        b1_q, tri_q = self._encode_one(key_np)
        q_nrm = float(np.linalg.norm(tri_q))
        if q_nrm < 1e-5:
            return 0.0, None, None, False, -1

        # Stage 1: 1-bit sign prefilter (`top_k = 32`)
        s1 = self.keys_1bit.astype(np.int32) @ b1_q.astype(np.int32)
        if n > 32:
            cand = np.argpartition(-s1, 32)[:32]
        else:
            cand = np.arange(n)

        # Stage 2: Sparse trinary `{-1, 0, +1}` cosine rerank
        kt = self.keys_tri[cand].astype(np.float32)
        k_nrms = np.linalg.norm(kt, axis=1)
        sims = (kt @ tri_q.astype(np.float32)) / np.maximum(1e-6, k_nrms * q_nrm)
        best_loc = int(np.argmax(sims))
        best_idx = int(cand[best_loc])
        best_sim = float(sims[best_loc])
        return best_sim, self.actions[best_idx], self.outcomes[best_idx], self.is_exc[best_idx], best_idx

    def store_or_reconsolidate(
        self,
        key_np: np.ndarray,
        action: int,
        outcome: np.ndarray,
        is_exception: bool,
        match_idx: int = -1,
        match_sim: float = 0.0,
    ) -> None:
        b1, tri = self._encode_one(key_np)
        if match_idx >= 0 and match_sim >= 0.86 and self.actions[match_idx] == int(action):
            self.keys_1bit[match_idx] = b1
            self.keys_tri[match_idx] = tri
            self.outcomes[match_idx] = outcome.copy()
            self.is_exc[match_idx] = bool(self.is_exc[match_idx] or is_exception)
            return
        self.keys_1bit = np.vstack([self.keys_1bit, b1[None, :]]) if len(self.keys_1bit) else b1[None, :]
        self.keys_tri = np.vstack([self.keys_tri, tri[None, :]]) if len(self.keys_tri) else tri[None, :]
        self.actions.append(int(action))
        self.outcomes.append(outcome.copy())
        self.is_exc.append(bool(is_exception))

    def pack_rans_bytes(self) -> int:
        if len(self.outcomes) == 0:
            return 0
        p1 = M.rans_pack(torch.from_numpy(self.keys_1bit))
        p2 = M.rans_pack(torch.from_numpy(self.keys_tri))
        return len(p1["stream"]) + len(p2["stream"])


class OnlineGroupSurpriseMonitor:
    """Streaming `L2/3` cross-group peer surprise monitor (`Module Demos 13–22`): mutes broken/OOD sensory groups."""

    def __init__(self, n_groups: int, group_dim: int) -> None:
        self.G = n_groups
        self.D = group_dim
        self.energy_mean = np.ones(n_groups, dtype=np.float64)
        self.energy_var = np.full(n_groups, 0.25, dtype=np.float64)
        self.cross_corr = np.zeros((n_groups, n_groups, group_dim), dtype=np.float64)
        self.n_seen = 0

    def gate_and_update(self, x: np.ndarray, use_gate: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.G <= 1 or len(x) % self.G != 0:
            return x, np.ones(1, dtype=np.float64)
        xg = x.reshape(self.G, self.D).astype(np.float64)
        energies = np.linalg.norm(xg, axis=1)
        std_e = np.sqrt(self.energy_var) + 0.15
        z_energy = np.abs(energies - self.energy_mean) / std_e

        xg_norm = xg / (energies[:, None] + 1e-6)
        z_peer = np.zeros(self.G, dtype=np.float64)
        if self.n_seen >= 15:
            for g in range(self.G):
                pred_g = np.zeros(self.D, dtype=np.float64)
                for g_other in range(self.G):
                    if g_other != g:
                        w_lat = np.sign(self.cross_corr[g, g_other]) * (np.abs(self.cross_corr[g, g_other]) > 0.18)
                        pred_g += w_lat * xg_norm[g_other]
                p_nrm = np.linalg.norm(pred_g)
                if p_nrm > 1e-4:
                    cos_agree = float(np.dot(pred_g / p_nrm, xg_norm[g]))
                    z_peer[g] = max(0.0, 1.0 - cos_agree) * 2.2

        surprise_z = 0.65 * z_energy + 0.35 * z_peer
        for g in range(self.G):
            if self.n_seen < 12 or surprise_z[g] < 2.2:
                alpha = 0.12 if self.n_seen < 30 else 0.03
                diff = energies[g] - self.energy_mean[g]
                self.energy_mean[g] += alpha * diff
                self.energy_var[g] = (1.0 - alpha) * self.energy_var[g] + alpha * (diff ** 2)
                for g_other in range(self.G):
                    if g_other != g:
                        self.cross_corr[g, g_other] = (1.0 - alpha) * self.cross_corr[g, g_other] + alpha * (xg_norm[g] * xg_norm[g_other])
        self.n_seen += 1

        if not use_gate or self.n_seen < 12:
            return x, np.ones(self.G, dtype=np.float64)
        trust = np.where(surprise_z > 1.65, np.exp(-1.5 * (surprise_z - 1.65)), 1.0)
        return (xg * trust[:, None]).reshape(-1), trust


class StandardBrainV3:
    """Scalable 100% Pure Universal Perceptron Standard Brain (`0` BioNeuron cells, `0` hand-coded `x_i*x_j` pairs, `0` runtime `.backward()`)."""

    def __init__(self, cfg: StandardBrainV3Config, seed: int = 0) -> None:
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed + 3026)
        self.autograd_calls = 0
        self.tick = 0
        self.experience_count = 0
        self.episode_idx = 0

        # --- ROLE 1: Homeostasis, L2/3 Peer Surprise Gate, Delay Ring & Surprise-Recruited UP Hidden ---
        self.ambient_dc = np.zeros(cfg.n_sense, dtype=np.float64)
        self.delay_ring = [np.zeros(cfg.n_sense, dtype=np.float64) for _ in range(cfg.temporal_taps)]
        g_dim = cfg.n_sense // max(1, cfg.n_sensory_groups)
        self.group_monitor = OnlineGroupSurpriseMonitor(cfg.n_sensory_groups, g_dim)
        self.up_hidden = SurpriseRecruitedUPHidden(cfg.n_sense, cfg.n_recruited_up_units if cfg.use_recruited_up_hidden else 0)

        n_temp = cfg.n_sense * max(0, cfg.temporal_taps - 1)
        n_ctx_cross = cfg.n_context_latches * (cfg.n_sense + max(1, n_temp))
        self.basis_dim = cfg.n_sense * 2 + n_temp + self.up_hidden.K + n_ctx_cross + 1

        # --- ROLE 2: Pure UP Macro Working-Memory Latch & Step Trigger Gate (`0` BioNeuron!) ---
        self.macro_latch_state = np.zeros(max(1, cfg.n_context_latches), dtype=np.float64)
        if cfg.n_context_latches > 0:
            self.latch_cell = U.Universal(
                cfg.n_context_latches,
                cfg.n_context_latches,
                out="steady band",
                taus=(0,),
                memory=True,
                rec=True,
                adapt=False,
                body="leaky",
            )
            with torch.no_grad():
                eye = torch.eye(cfg.n_context_latches)
                rec = 2.0 * eye - (1.0 - eye)
                self.latch_cell.win.parametrizations.weight.original.copy_(eye * 7.2)
                self.latch_cell.wrec.parametrizations.weight.original.copy_(rec * 1.4)
                self.latch_cell.win.bias.fill_(-0.15)
                self.latch_cell.alpha.fill_(U.N._logit(0.25))
                self.latch_cell.theta.fill_(U.N._inv_softplus(0.45))
            self.latch_st = self.latch_cell.init(1)

        self.trigger_gate = U.Universal(4, 1, **U.CONFIGS["Trinary In, Perceptron (step)"])
        with torch.no_grad():
            self.trigger_gate.win.parametrizations.weight.original.copy_(torch.tensor([[1.2, 1.4, 1.5, -1.0]]))
            self.trigger_gate.win.bias.fill_(-0.45)

        # --- ROLE 3: Adaptive `TwoStageEpisodicBank` + Conflict-Checked `ActiveSequenceMemory` ---
        ep_dim = cfg.n_sense * max(1, cfg.temporal_taps) + cfg.n_context_latches
        self.episodic = AdaptiveTwoStageEpisodic(dim=max(4, ep_dim))
        self.sequences = M.ActiveSequenceMemory(gamma=0.78, salience_lock=2.2, repeat_lock=2)
        self.seq_prefix_actions: Dict[Tuple[str, ...], Set[int]] = {}
        self.token_trace: List[str] = []

        # --- ROLE 4: Opponent Pure-UP Principle Cortex (`W_pos - W_neg` -> `{-1, 0, +1} * scale`) ---
        self.W_pos = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_neg = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_net_tri = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_pos = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_neg = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_tri = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)

        self.elig_phi = np.zeros((cfg.n_actions, self.basis_dim), dtype=np.float64)
        self.replay_ring: List[Tuple[np.ndarray, int, np.ndarray]] = []

        # --- ROLE 5: Pure UP Neuromodulator Controller (`JR-BitNet`, Localized `NE` Unlock!) ---
        self.mod_cell = U.Universal(4, 2, **U.CONFIGS["JR-BitNet"])
        with torch.no_grad():
            self.mod_cell.win.parametrizations.weight.original.copy_(
                torch.tensor([[2.5, 1.2, 0.5, 0.0], [1.5, 2.5, 1.8, -0.5]])
            )
            self.mod_cell.win.bias.fill_(0.10)

        M.bake_trinary(self.trigger_gate)
        M.bake_trinary(self.mod_cell)
        assert self.verify_zero_bio(), "StandardBrainV3 must contain ZERO BioNeuron cells!"
        # Cache exact baked trinary tensors of `mod_cell` (`MaxDiff = 0.0` vs `mod_cell(x, None)`, avoids Python `nn.Module` overhead)
        self._mod_w_np = self.mod_cell.win.weight.detach().numpy().astype(np.float64)
        self._mod_b_np = self.mod_cell.win.bias.detach().numpy().astype(np.float64)
        with torch.no_grad():
            _xt = torch.tensor([[1.0, 0.5, 0.4, 0.0]], dtype=torch.float32)
            _yt, _ = self.mod_cell(_xt, None)
            _yn = np.maximum(0.0, self._mod_w_np @ _xt[0].numpy().astype(np.float64) + self._mod_b_np)
            assert np.allclose(_yt[0].numpy(), _yn, atol=1e-5), "Baked mod_cell equivalence check failed!"

        self.chan_err_ema = np.full(cfg.n_drives, 0.65, dtype=np.float64)
        self.ne_reset_boost = np.zeros(cfg.n_drives, dtype=np.float64)
        self.surprise_streak = np.zeros(cfg.n_drives, dtype=np.int32)
        self.principle_conf = 0.0
        self.recent_acc: List[float] = []
        self.ne_bursts = 0

    def verify_zero_bio(self) -> bool:
        for mod in (self.trigger_gate, self.mod_cell, getattr(self, "latch_cell", None), self.up_hidden.up_layer):
            if mod is not None and getattr(mod, "bio", False):
                return False
        return True

    def reset_episode_traces(self) -> None:
        self.episode_idx += 1
        if self.cfg.use_sequence_memory and self.episode_idx % 12 == 0:
            self.sequences.prune_fleeting()
        self.token_trace = []
        self.delay_ring = [np.zeros(self.cfg.n_sense, dtype=np.float64) for _ in range(self.cfg.temporal_taps)]
        self.elig_phi.fill(0.0)
        if self.cfg.n_context_latches > 0:
            self.latch_st = self.latch_cell.init(1)
            self.macro_latch_state.fill(0.0)

    @torch.no_grad()
    def encode_sensory_basis(
        self,
        x_raw: np.ndarray,
        context_cue: Optional[np.ndarray] = None,
        advance_clock: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        x = x_raw.astype(np.float64)

        if self.cfg.use_homeostasis and len(x) >= 3:
            common_mode = float(np.median(x))
            glare_est = max(0.0, common_mode) if common_mode > 0.22 else 0.0
            if advance_clock:
                self.ambient_dc = 0.78 * self.ambient_dc + 0.22 * glare_est
            x_clean = x - self.ambient_dc
        else:
            x_clean = x.copy()

        if self.cfg.n_sensory_groups > 1:
            x_clean, _ = self.group_monitor.gate_and_update(
                x_clean, use_gate=self.cfg.use_l23_surprise_gate and advance_clock
            )

        if self.cfg.n_context_latches > 0:
            c_in = np.zeros(self.cfg.n_context_latches, dtype=np.float32) if context_cue is None else context_cue.astype(np.float32)
            if advance_clock:
                l_out, self.latch_st = self.latch_cell(torch.from_numpy(c_in).view(1, -1), self.latch_st)
                self.macro_latch_state = np.maximum(0.0, l_out[0].numpy().astype(np.float64))

        z_now = np.where(x_clean > 0.32, 1.0, np.where(x_clean < -0.32, -1.0, 0.0))
        prev_taps = self.delay_ring[:-1] if self.cfg.temporal_taps > 1 else []
        temp_feats: List[float] = []
        for tap_k in prev_taps:
            temp_feats.extend(list(z_now * tap_k))
        if advance_clock and self.cfg.temporal_taps > 0:
            self.delay_ring = [z_now] + self.delay_ring[:-1]
            if self.cfg.use_sequence_memory and self.episode_idx >= 1 and self.cfg.temporal_taps > 1:
                tok_s = "".join("+" if v > 0 else ("-" if v < 0 else "0") for v in z_now)
                if self.cfg.n_context_latches > 0:
                    tok_s += "|" + "".join("1" if cv > 0.25 else "0" for cv in self.macro_latch_state)
                self.token_trace.append(tok_s)
                if len(self.token_trace) > 8:
                    self.token_trace = self.token_trace[-8:]

        pos_ind = (x_clean > 0.28).astype(np.float64)
        up_hid_feats = self.up_hidden.forward(x_clean, enabled=self.cfg.use_recruited_up_hidden)

        ctx_feats: List[float] = []
        if self.cfg.n_context_latches > 0:
            t_arr = np.array(temp_feats, dtype=np.float64) if temp_feats else np.zeros(1, dtype=np.float64)
            for c_val in self.macro_latch_state:
                if c_val > 0.1:
                    ctx_feats.extend(list(c_val * x_clean))
                    ctx_feats.extend(list(c_val * t_arr))
                else:
                    ctx_feats.extend([0.0] * (len(x_clean) + len(t_arr)))

        phi = np.concatenate(
            [
                np.clip(x_clean, -2.0, 2.0),
                pos_ind,
                np.array(temp_feats, dtype=np.float64),
                up_hid_feats,
                np.array(ctx_feats, dtype=np.float64),
                [1.0],
            ]
        )
        return x_clean, phi

    def _make_ep_key(self, x_clean: np.ndarray) -> np.ndarray:
        z = np.where(x_clean > 0.22, 1.0, np.where(x_clean < -0.22, -1.0, 0.0)).astype(np.float32)
        parts = [z]
        if self.cfg.temporal_taps > 1:
            for tap in self.delay_ring[1:]:
                parts.append(tap.astype(np.float32) * 0.7)
        if self.cfg.n_context_latches > 0:
            parts.append(self.macro_latch_state.astype(np.float32) * 0.8)
        vec = np.concatenate(parts)
        nrm = float(np.linalg.norm(vec))
        return vec / nrm if nrm > 1e-6 else vec

    @torch.no_grad()
    def _modulator_signals(self, drive_levels: Optional[np.ndarray], pain: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nd = self.cfg.n_drives
        if drive_levels is None or not self.cfg.use_modulator:
            g_mod = np.ones(nd, dtype=np.float64)
            b_mod = np.zeros(nd, dtype=np.float64)
        else:
            defs = np.clip((100.0 - drive_levels) / 100.0, 0.0, 1.0) ** 1.8
            urg_idx = int(np.argmin(drive_levels))
            g_mod = np.zeros(nd, dtype=np.float64)
            b_mod = np.zeros(nd, dtype=np.float64)
            for d in range(nd):
                x_m = np.array([float(defs[d]) * 2.5, pain, float(self.chan_err_ema[d]), 0.0], dtype=np.float64)
                m0 = float(max(0.0, np.dot(self._mod_w_np[0], x_m) + self._mod_b_np[0]))
                sated_mult = 0.05 if drive_levels[d] > 84.0 else (2.6 if d == urg_idx else 0.68)
                g_mod[d] = max(0.05, (0.35 + m0 * 1.8) * sated_mult)
                b_mod[d] = 0.22 * (float(defs[d]) - 0.20)

        row_mat = np.max(np.abs(self.W_pos - self.W_neg), axis=(0, 2))
        if not self.cfg.use_modulator:
            eta = np.full(nd, 0.30, dtype=np.float64)
        else:
            eff_err = np.where(row_mat < 0.22, 1.0, np.maximum(self.chan_err_ema, self.ne_reset_boost))
            eta = np.clip(0.025 + 0.60 * eff_err, 0.025, 0.72)
        return g_mod, b_mod, eta

    def _predict_locked_sequence_action(self) -> Tuple[Optional[int], float]:
        """Queries conflict-free locked `ActiveSequenceMemory` traces using self-derived trinary sensory tokens."""
        if not self.cfg.use_sequence_memory or len(self.token_trace) < 3 or not self.sequences.traces:
            return None, 0.0
        # Conflict guard: if this exact prefix previously produced >1 distinct outcome actions, defer to PrincipleCortex!
        pfx_key = tuple(self.token_trace)
        if len(self.seq_prefix_actions.get(pfx_key, ())) > 1:
            return None, 0.0
        if any(t not in self.sequences.vocab for t in self.token_trace):
            return None, 0.0
        dim = len(self.sequences.id_to_tok)
        ids = [self.sequences.vocab[t] for t in self.token_trace]
        q = self.sequences._trace_vec(ids, dim)
        best_score, best_act = -1e9, None
        for tr in self.sequences.traces:
            if not tr["locked"]:
                continue
            nxt_tok = self.sequences.id_to_tok[tr["nxt"]]
            if not nxt_tok.startswith("ACT_"):
                continue
            tv = torch.tensor(tr["ctx"], dtype=torch.float32)
            if len(tv) < dim:
                tv = torch.nn.functional.pad(tv, (0, dim - len(tv)))
            thr = tv.abs().max() * 0.25
            tq = torch.where(tv.abs() >= thr, torch.sign(tv), torch.zeros_like(tv))
            sim = float((tq @ q) / (tq.norm().clamp(min=1e-6)))
            if sim > best_score:
                best_score, best_act = sim, int(nxt_tok[4:])
        return best_act, best_score

    @torch.no_grad()
    def decide(
        self,
        x_raw: np.ndarray,
        drive_levels: Optional[np.ndarray] = None,
        context_cue: Optional[np.ndarray] = None,
        valid_actions: Optional[List[int]] = None,
        abstain_action: Optional[int] = None,
        candidate_cues: Optional[np.ndarray] = None,
    ) -> Tuple[int, Dict[str, object]]:
        self.tick += 1
        self.ne_reset_boost *= 0.80
        acts = list(range(self.cfg.n_actions)) if valid_actions is None else valid_actions
        g_mod, b_mod, _ = self._modulator_signals(drive_levels, pain=0.0)

        # CASE A: Multi-candidate spatial/action offers (`candidate_cues`: `(K_slots, n_sense)`)
        if candidate_cues is not None:
            k_slots = candidate_cues.shape[0]
            modes_per_slot = (
                max(1, self.cfg.n_actions // k_slots)
                if (abstain_action is None and self.cfg.n_actions >= k_slots and self.cfg.n_actions % k_slots == 0)
                else 1
            )
            phis, keys, xcs = [], [], []
            for s in range(k_slots):
                xc, ph = self.encode_sensory_basis(candidate_cues[s], context_cue, advance_clock=(s == 0))
                xcs.append(xc)
                phis.append(ph)
                keys.append(self._make_ep_key(xc))

            urg_d = int(np.argmin(drive_levels)) if drive_levels is not None else 0
            min_lvl = float(np.min(drive_levels)) if drive_levels is not None else 50.0

            all_slot_affs = [
                (self.W_aff_tri @ phis[s] if modes_per_slot > 1 else self.W_net_tri[0] @ phis[s])
                for s in range(k_slots)
            ]
            aff_stack = np.stack(all_slot_affs, axis=0)
            known_urg_avail = float(np.max(aff_stack[:, urg_d])) > 0.22

            if modes_per_slot > 1 and self.cfg.use_principles and len(self.replay_ring) < modes_per_slot * 3:
                m_cnts = [sum(1 for _, rm, _ in self.replay_ring if rm == mm) for mm in range(modes_per_slot)]
                if min(m_cnts) < 3:
                    um = int(np.argmin(m_cnts))
                    active_cs = [s for s in range(k_slots) if float(np.sum(candidate_cues[s] > 0.0)) >= 1.5]
                    cs = int(self.rng.choice(active_cs if active_cs else list(range(k_slots))))
                    a_exp = cs * modes_per_slot + um
                    return a_exp, {"phi": phis[cs], "key": keys[cs], "xc": xcs[cs], "mode": um, "multi_mode": True, "cand": True}

            best_a, best_q = acts[0], -1e9
            best_phi, best_key, best_xc = phis[0], keys[0], xcs[0]

            for a in acts:
                if abstain_action is not None and a == abstain_action:
                    continue
                slot_i = min(k_slots - 1, a // modes_per_slot)
                mode_i = a % modes_per_slot if modes_per_slot > 1 else 0
                ph, ky, xc = phis[slot_i], keys[slot_i], xcs[slot_i]

                if not self.cfg.use_principles:
                    preds = np.zeros(self.cfg.n_drives)
                elif modes_per_slot > 1:
                    sh_aff = np.maximum(0.0, self.W_aff_tri @ ph)
                    mode_hazard = float(np.max(ternary_row_quantize(self.W_neg[mode_i]) @ ph))
                    pass_prob = float(np.clip(1.0 - mode_hazard, 0.0, 1.0))
                    preds = pass_prob * sh_aff - np.full(self.cfg.n_drives, 1.35 * mode_hazard)
                else:
                    preds = self.W_net_tri[mode_i] @ ph

                ep_sim, ep_a, ep_v, ep_exc, _ = self.episodic.query(ky, thr=self.cfg.episodic_familiar_thr)
                if self.cfg.use_episodic and ep_v is not None:
                    if (not self.cfg.use_principles and ep_sim >= self.cfg.episodic_familiar_thr) or (
                        ep_exc and ep_sim >= 0.88 and (modes_per_slot == 1 or ep_a == mode_i)
                    ):
                        preds = ep_v.copy()

                q = 0.0
                for d in range(self.cfg.n_drives):
                    vd = preds[d]
                    if vd > 0.06:
                        q += g_mod[d] * (vd + max(0.0, b_mod[d]))
                    elif vd < -0.06:
                        q += max(1.25, g_mod[d]) * 1.45 * vd

                fam = float(np.sum(np.abs(preds))) + (ep_sim if ep_sim > 0.72 else 0.0)
                cur_amp = 0.48 if (self.cfg.use_modulator and min_lvl < 70.0 and not known_urg_avail) else 0.05
                q += cur_amp * np.exp(-3.0 * fam) - 0.035 * mode_i + 0.008 * self.rng.rand()

                if q > best_q:
                    best_q, best_a, best_phi, best_key, best_xc = q, a, ph, ky, xc

            if abstain_action is not None and best_q < -0.15 and abstain_action in acts:
                best_a = abstain_action

            chosen_mode = (best_a % modes_per_slot) if (modes_per_slot > 1 and best_a != abstain_action) else 0
            return best_a, {"phi": best_phi, "key": best_key, "xc": best_xc, "mode": chosen_mode, "multi_mode": modes_per_slot > 1, "cand": True}

        # CASE B: Standard Single-Stream Observation `x_raw`
        x_clean, phi = self.encode_sensory_basis(x_raw, context_cue, advance_clock=True)
        sig_energy = float(np.linalg.norm(x_clean))

        if self.cfg.use_trigger_gate and sig_energy < 0.42 and abstain_action is not None and abstain_action in acts:
            self.elig_phi *= self.cfg.elig_decay
            return abstain_action, {"phi": phi, "key": np.zeros(self.episodic.dim, dtype=np.float32), "xc": x_clean, "mode": abstain_action, "sig_e": sig_energy}

        key = self._make_ep_key(x_clean)

        seq_act, seq_sim = self._predict_locked_sequence_action()
        if seq_act is not None and seq_sim >= 0.91 and seq_act in acts and seq_act != abstain_action:
            self._record_elig(seq_act, phi, sig_energy, abstain_action)
            return seq_act, {"phi": phi, "key": key, "xc": x_clean, "mode": seq_act, "sig_e": sig_energy, "seq_hit": True}

        ep_sim, ep_act, ep_val, ep_exc, _ = self.episodic.query(key, thr=self.cfg.episodic_familiar_thr)

        q_vals = np.full(self.cfg.n_actions, -1e9, dtype=np.float64)
        non_abstain = [a for a in acts if a != abstain_action]
        for a in acts:
            if abstain_action is not None and a == abstain_action:
                q_vals[a] = 0.0
                continue
            pr_a = (self.W_net_tri[a] @ phi) if self.cfg.use_principles else np.zeros(self.cfg.n_drives)
            q_vals[a] = float(np.dot(g_mod, pr_a + b_mod * (pr_a > 0.1)))

        if len(non_abstain) == 2 and float(np.max(np.abs(self.W_net_tri[non_abstain[1]]))) < 1e-6:
            q_vals[non_abstain[1]] = 0.0

        use_ep_override = (
            self.cfg.use_episodic
            and ep_val is not None
            and ep_act is not None
            and (
                (ep_exc and ep_sim >= 0.93)
                or ((not self.cfg.use_principles or self.principle_conf < 0.72) and ep_sim >= 0.90)
            )
        )
        if use_ep_override:
            sc_ep = float(np.dot(g_mod, ep_val))
            if sc_ep > 0.05 and ep_act in non_abstain:
                self._record_elig(ep_act, phi, sig_energy, abstain_action)
                return ep_act, {"phi": phi, "key": key, "xc": x_clean, "mode": ep_act, "sig_e": sig_energy}
            elif sc_ep < -0.05:
                rej = [a for a in non_abstain if a != ep_act]
                chosen = rej[0] if rej else (abstain_action if abstain_action is not None else acts[0])
                self._record_elig(chosen, phi, sig_energy, abstain_action)
                return chosen, {"phi": phi, "key": key, "xc": x_clean, "mode": chosen, "sig_e": sig_energy}

        max_pr_conf = float(np.max([abs(q_vals[a]) for a in non_abstain])) if non_abstain else 0.0
        if abstain_action is not None and abstain_action in acts:
            episodic_knows = self.cfg.use_episodic and (ep_sim >= self.cfg.episodic_familiar_thr) and (not self.cfg.use_principles or self.principle_conf < 0.72 or ep_exc)
            principle_knows = self.cfg.use_principles and (self.principle_conf >= 0.68) and (max_pr_conf >= 0.28)
            if not episodic_knows and not principle_knows and sig_energy > 0.45:
                return abstain_action, {"phi": phi, "key": key, "xc": x_clean, "mode": abstain_action, "sig_e": sig_energy}
            if episodic_knows and not principle_knows and ep_val is not None and ep_act is not None:
                sc_ep = float(np.dot(g_mod, ep_val))
                chosen = ep_act if sc_ep > 0 else ([a for a in non_abstain if a != ep_act] or [abstain_action])[0]
                self._record_elig(chosen, phi, sig_energy, abstain_action)
                return chosen, {"phi": phi, "key": key, "xc": x_clean, "mode": chosen, "sig_e": sig_energy}

        if max_pr_conf < 0.08 and (not self.cfg.use_episodic or ep_sim < 0.65):
            chosen = int(self.rng.choice(non_abstain if non_abstain else acts))
        else:
            noisy_q = q_vals.copy()
            for a in acts:
                if a != abstain_action:
                    noisy_q[a] += (0.045 if max_pr_conf < 0.22 else 0.005) * self.rng.randn()
                else:
                    noisy_q[a] = -0.05
            chosen = int(max(acts, key=lambda a: noisy_q[a]))

        self._record_elig(chosen, phi, sig_energy, abstain_action)
        return chosen, {"phi": phi, "key": key, "xc": x_clean, "mode": chosen, "sig_e": sig_energy}

    def _record_elig(self, action: int, phi: np.ndarray, sig_energy: float, abstain_action: Optional[int]) -> None:
        self.elig_phi *= self.cfg.elig_decay
        if action != abstain_action and 0 <= action < self.cfg.n_actions and sig_energy > 0.35:
            self.elig_phi[action] = np.clip(self.elig_phi[action] + 0.70 * phi, -3.5, 3.5)

    def learn_online(
        self,
        outcome_vec: np.ndarray,
        action_taken: int,
        info: Dict[str, object],
        drive_levels: Optional[np.ndarray] = None,
        reward_occurred: bool = True,
        store_engram_action: Optional[int] = None,
    ) -> None:
        if not reward_occurred:
            self.W_neg *= 0.9994
            return

        self.experience_count += 1
        out = outcome_vec.astype(np.float64)
        phi_now: np.ndarray = info["phi"]
        key_now: np.ndarray = info["key"]
        xc_now: Optional[np.ndarray] = info.get("xc")
        mode_row = int(store_engram_action) if store_engram_action is not None else int(info.get("mode", action_taken))
        is_cand = bool(info.get("cand", False))
        is_multi_mode = bool(info.get("multi_mode", False))

        # Conflict-checked multi-step `ActiveSequenceMemory` recording
        if (
            self.cfg.use_sequence_memory
            and self.episode_idx >= 1
            and self.cfg.temporal_taps > 1
            and len(self.token_trace) >= 3
            and float(np.max(np.abs(out))) > 0.20
            and 0 <= mode_row < self.cfg.n_actions
        ):
            pfx_key = tuple(self.token_trace)
            if float(np.max(out)) > 0.20:
                eff_act = mode_row
                self.seq_prefix_actions.setdefault(pfx_key, set()).add(eff_act)
                if len(self.seq_prefix_actions[pfx_key]) == 1:
                    self.sequences.record(self.token_trace + [f"ACT_{eff_act}"], salience=float(np.max(out)))
            elif self.cfg.n_actions == 2 and float(np.min(out)) < -0.20:
                eff_act = 1 - mode_row
                self.seq_prefix_actions.setdefault(pfx_key, set()).add(eff_act)

        now_mag = float(np.linalg.norm(phi_now[:-1])) if len(phi_now) > 1 else 0.0
        if is_cand or now_mag > 0.55:
            e_trace = phi_now
        else:
            e_trace = self.elig_phi[mode_row] if 0 <= mode_row < self.cfg.n_actions else phi_now

        if self.cfg.use_principles and 0 <= mode_row < self.cfg.n_actions:
            pr_own = (self.W_pos[mode_row] - self.W_neg[mode_row]) @ e_trace
            pr_tri_now = self.W_net_tri[mode_row] @ e_trace
        else:
            pr_own = np.zeros(self.cfg.n_drives, dtype=np.float64)
            pr_tri_now = np.zeros(self.cfg.n_drives, dtype=np.float64)

        if self.cfg.use_principles and float(np.max(np.abs(out))) > 0.15:
            hit = 1.0 if (float(np.max(np.abs(pr_tri_now))) > 0.18 and float(np.dot(pr_tri_now, out)) > 0.0) else 0.0
            self.recent_acc.append(hit)
            if len(self.recent_acc) > 24:
                self.recent_acc.pop(0)
            self.principle_conf = float(np.mean(self.recent_acc)) if len(self.recent_acc) >= 6 else 0.0

        errs = out - pr_own
        abs_errs = np.abs(errs)
        pain = float(np.max(np.maximum(0.0, -out)))

        sign_violation = ((pr_tri_now > 0.25) & (out < -0.25)) | ((pr_tri_now < -0.25) & (out > 0.25))
        ep_sim, _, _, ep_exc_old, ep_idx = self.episodic.query(key_now, thr=self.cfg.episodic_familiar_thr)
        pos_to_neg_blight = (pr_tri_now > 0.35) & (out < -0.50)
        self.surprise_streak = np.where(sign_violation, self.surprise_streak + 1, 0)
        sustained_flip = (self.surprise_streak >= 2) | (pos_to_neg_blight & (not bool(ep_exc_old)))

        if np.any(sustained_flip) and self.cfg.use_modulator:
            self.ne_reset_boost = np.where(sustained_flip, 1.0, self.ne_reset_boost)
            self.chan_err_ema = np.where(sustained_flip, 0.95, self.chan_err_ema)
            self.ne_bursts += 1

        active_ev = (np.abs(out) > 0.08) | (np.abs(pr_tri_now) > 0.12)
        self.chan_err_ema = np.where(active_ev, 0.80 * self.chan_err_ema + 0.20 * abs_errs, self.chan_err_ema)
        _, _, eta = self._modulator_signals(drive_levels, pain=pain)

        is_principle_exception = (
            self.cfg.use_principles
            and self.principle_conf >= 0.68
            and np.any(sign_violation)
            and float(np.linalg.norm(key_now)) > 0.1
        )
        engram_act = action_taken if store_engram_action is None else store_engram_action
        if self.cfg.use_episodic and float(np.linalg.norm(key_now)) > 0.1 and engram_act >= 0:
            if ep_idx >= 0 and ep_sim >= 0.86:
                self.episodic.store_or_reconsolidate(key_now, engram_act, out, is_principle_exception, ep_idx, ep_sim)
            elif is_principle_exception or (
                (not self.cfg.use_principles or self.principle_conf < 0.72) and ep_sim < 0.80 and float(np.max(abs_errs)) > 0.25
            ):
                self.episodic.store_or_reconsolidate(key_now, engram_act, out, is_principle_exception)

        # --- SURPRISE-RECRUITED PURE-UP COINCIDENCE ASSEMBLY GROWTH (`O(K * D)`, `0` Backprop!) ---
        if (
            self.cfg.use_recruited_up_hidden
            and xc_now is not None
            and self.experience_count >= 20
            and not ep_exc_old
        ):
            dom_d = int(np.argmax(abs_errs))
            if abs_errs[dom_d] > 0.42:
                self.up_hidden.recruit_or_refine(xc_now, float(errs[dom_d]))
                # Refresh hidden slice inside `e_trace` if a unit just crystallized!
                h_new = self.up_hidden.forward(xc_now, enabled=True)
                h_off = self.cfg.n_sense * 2 + self.cfg.n_sense * max(0, self.cfg.temporal_taps - 1)
                e_trace = e_trace.copy()
                e_trace[h_off : h_off + self.up_hidden.K] = h_new

        # --- OPPONENT PURE-UP PRINCIPLE CORTEX UPDATE ---
        if self.cfg.use_principles and 0 <= mode_row < self.cfg.n_actions:
            e_norm = e_trace / (float(np.dot(e_trace, e_trace)) + 1.2)
            exc_damp = 0.12 if (self.cfg.use_episodic and is_principle_exception and not np.any(pos_to_neg_blight)) else 1.0

            if is_multi_mode:
                if float(np.max(out)) > 0.2:
                    aff_err = np.maximum(0.0, out) - np.maximum(0.0, self.W_aff_tri @ e_trace)
                    for d in range(self.cfg.n_drives):
                        ae = float(aff_err[d])
                        if ae >= 0.0:
                            self.W_aff_pos[d] = np.clip(self.W_aff_pos[d] + 0.55 * ae * e_norm, 0.0, 2.5)
                        else:
                            self.W_aff_neg[d] = np.clip(self.W_aff_neg[d] + 0.45 * (-ae) * e_norm, 0.0, 2.5)
                    self.W_aff_pos[:, :-1] = np.maximum(0.0, self.W_aff_pos[:, :-1] - 0.004)
                    self.W_aff_tri = ternary_row_quantize(self.W_aff_pos - self.W_aff_neg)
                    self.W_neg[mode_row] = np.clip(self.W_neg[mode_row] - 0.45 * e_norm[None, :], 0.0, 2.5)
                elif float(np.min(out)) < -0.3 and not is_principle_exception:
                    haz = float(-np.min(out))
                    hz_err = haz - float(np.max(self.W_neg[mode_row] @ e_trace))
                    if hz_err > 0:
                        self.W_neg[mode_row] = np.clip(self.W_neg[mode_row] + 0.65 * hz_err * e_norm[None, :], 0.0, 2.5)
                    self.W_neg[mode_row, :, :-1] = np.maximum(0.0, self.W_neg[mode_row, :, :-1] - 0.005)

            for d in range(self.cfg.n_drives):
                lr = float(eta[d]) * exc_damp * 1.40
                ed = float(errs[d])
                if ed >= 0.0:
                    self.W_pos[mode_row, d] = np.clip(self.W_pos[mode_row, d] + lr * ed * e_norm, 0.0, 2.5)
                    self.W_neg[mode_row, d] = np.clip(self.W_neg[mode_row, d] - 0.85 * lr * ed * e_norm, 0.0, 2.5)
                else:
                    self.W_neg[mode_row, d] = np.clip(self.W_neg[mode_row, d] + 1.15 * lr * (-ed) * e_norm, 0.0, 2.5)
                    self.W_pos[mode_row, d] = np.clip(self.W_pos[mode_row, d] - 0.90 * lr * (-ed) * e_norm, 0.0, 2.5)

            if exc_damp > 0.5 and float(np.max(np.abs(out))) > 0.08:
                self.replay_ring.append((e_trace.copy(), mode_row, out.copy()))
                if len(self.replay_ring) > 160:
                    self.replay_ring.pop(0)

            if len(self.replay_ring) >= 10 and (len(self.replay_ring) % 5 == 0):
                for _ in range(14):
                    r_phi, r_m, r_out = self.replay_ring[int(self.rng.randint(0, len(self.replay_ring)))]
                    r_pred = (self.W_pos[r_m] - self.W_neg[r_m]) @ r_phi
                    r_err = r_out - r_pred
                    rn = r_phi / (float(np.dot(r_phi, r_phi)) + 1.8)
                    for d in range(self.cfg.n_drives):
                        re = float(r_err[d])
                        if re >= 0.0:
                            self.W_pos[r_m, d] = np.clip(self.W_pos[r_m, d] + 0.22 * re * rn, 0.0, 2.5)
                            self.W_neg[r_m, d] = np.clip(self.W_neg[r_m, d] - 0.16 * re * rn, 0.0, 2.5)
                        else:
                            self.W_neg[r_m, d] = np.clip(self.W_neg[r_m, d] + 0.25 * (-re) * rn, 0.0, 2.5)
                            self.W_pos[r_m, d] = np.clip(self.W_pos[r_m, d] - 0.20 * (-re) * rn, 0.0, 2.5)
                    self.W_pos[r_m, :, :-1] = np.maximum(0.0, self.W_pos[r_m, :, :-1] - 0.004)
                    self.W_neg[r_m, :, :-1] = np.maximum(0.0, self.W_neg[r_m, :, :-1] - 0.004)

            for a in range(self.cfg.n_actions):
                self.W_net_tri[a] = ternary_row_quantize(self.W_pos[a] - self.W_neg[a])
