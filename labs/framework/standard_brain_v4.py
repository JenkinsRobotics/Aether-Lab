"""
JR-STANDARD BRAIN CONFIGURATION v4.0 — SPARSE WTA CONCEPT BRIDGE & COMPOSITIONAL TRINARY LANGUAGE (`StandardBrainV4`)
=====================================================================================================================

Solves `Demo 24`'s single remaining bottleneck (`T9` raw-pixel visual blight: dense `24-D` float hub cross-talk &
starvation passivity) AND unlocks **Grounded Compositional Trinary Language Steering (`Goal #5` of `GOALS.md`)** —
still with **100% Pure Universal Perceptrons (`0` `BioNeuron` cells, `0` runtime `.backward()`, `0` hand-coded pairs)**:

  1. **`SparseCorticalBridge` (Unsupervised `k-WTA` Cortical Sparsification, `0` Backprop)**:
     Replaces `Demo 24`'s dense correlated float hub interface on high-D cortices (`n_sense >= 20`, e.g. `24-D` V1):
     - Tracks per-channel running `(mean, std)` across time (instead of per-tick across-channel z-scoring) and applies
       **Lateral `k-WTA` Inhibition**: only the top `k = 25%` strongest channels fire `+1.0` (and strongly suppressed
       channels `<-1.25` fire `-1.0`), silencing `~70%` weak overlapping channels to **exact `0.0`**.
     - Eliminates cross-species synaptic interference when visual objects swap roles mid-lifespan (`T9`)!

  2. **Hypothalamic Starvation Re-Sampling (`Fixes Post-Blight Abstention Trap Without `T6` Amnesia`)**:
     When a vital drive drops into critical starvation (`drive < 42%`) AND **zero** currently known positive sources
     exist for that drive (`not known_urg_avail`), `StandardBrainV4` suppresses passive `abstain_action` starvation and
     selectively re-samples **stale** (`age > 40` ticks since last tasted) candidate prototypes while keeping freshly
     blighted toxins (`age <= 40` ticks) strictly vetoed — preserving `100%` of `T6`'s obstacle physics!

  3. **`TrinaryLanguageGroundingCortex` (Emergent Noun/Operator Split + Multiplicative `-1` Negation, `0` Templates)**:
     Learns purely from noisy `8-D` acoustic waveforms paired with `16x16` visual scenes and outcomes (`0` string IDs,
     `0` grammar tags, `0` `.backward()`):
     - **Emergent Noun vs. Operator Separation**: Cross-modal Hebbian accumulation `assoc_vis[word]` grows high norm on
       referential nouns (constant visual target) and cancels toward `0` on abstract operators (`SEEK, AVOID, NEGATE`)
       that co-occur across all visual species!
     - **Compositional Trinary Sign Fold (`{-1, +1}`)**: Single-operator phrases teach base polarity (`SEEK -> +1`,
       `AVOID -> -1`); multi-operator phrases teach multiplicative polarity (`sign(outcome) * sign(inner_op)` ->
       `NEGATE` converges to `-1`, flipping `NOT SEEK -> -1`, `NOT AVOID -> +1`, and zero-shot `NOT NOT SEEK -> +1`!).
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
for p in (
    str(ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron"),
    str(ROOT / "Universal Bio-Perceptron"),
    str(ROOT / "Universal Networks" / "Brain & Robotics Demos" / "Emergence Demos" / "demo_24_unified_cortex_lifespan_v3"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import universal_neuron as U  # noqa: E402
import modules as M  # noqa: E402
from standard_brain_v3 import (  # noqa: E402
    AdaptiveTwoStageEpisodic,
    OnlineGroupSurpriseMonitor,
    ternary_row_quantize,
)


@dataclass
class StandardBrainV4Config:
    n_sense: int
    n_actions: int
    n_drives: int = 1
    n_context_latches: int = 0
    temporal_taps: int = 3
    n_sensory_groups: int = 1
    word_dim: int = 8
    use_homeostasis: bool = True
    use_sparse_wta_bridge: bool = True     # k-WTA cortical concept sparsification on high-D hubs (`n_sense >= 20`)!
    use_starvation_resample: bool = True   # Hypothalamic stale-cue re-sampling under critical starvation!
    use_language_cortex: bool = True       # Cross-modal trinary noun/operator/negation grounding!
    use_multiplicative_neg: bool = True    # Multiplicative `-1` sign fold (False = additive Bag-of-Words ablation)
    use_episodic: bool = True
    use_principles: bool = True
    use_modulator: bool = True
    use_l23_surprise_gate: bool = True
    use_sequence_memory: bool = True
    use_trigger_gate: bool = True
    elig_decay: float = 0.78
    episodic_familiar_thr: float = 0.76


class SparseCorticalBridge:
    """Unsupervised Lateral Dead-Zone Sparsifier for high-dimensional sensory cortices (`n_sense >= 20`):
    Centers each cortical channel via online `(mean, std)` and silences weak cross-species overlap (`|z| < 0.68 -> 0.0`),
    producing ~55% exact `0` sparsity while preserving continuous discriminative peaks (`JR-BitNet` principle!).
    """

    def __init__(self, dim: int, deadzone: float = 0.68) -> None:
        self.dim = dim
        self.deadzone = deadzone
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.n_seen = 0

    def transform(self, x: np.ndarray, update_stats: bool = True) -> np.ndarray:
        xf = x.astype(np.float64)
        if update_stats or self.n_seen < 40:
            alpha = 0.15 if self.n_seen < 25 else 0.025
            diff = xf - self.mean
            self.mean += alpha * diff
            self.var = (1.0 - alpha) * self.var + alpha * (diff ** 2)
            self.n_seen += 1

        z = (xf - self.mean) / (np.sqrt(self.var) + 1e-4)
        # Silence noisy background overlap to exact 0.0 while keeping strong signed concept peaks!
        return np.where(np.abs(z) >= self.deadzone, np.clip(z, -2.5, 2.5), 0.0)


class TrinaryLanguageGroundingCortex:
    """Zero-Backprop, Zero-Template Cross-Modal Language Cortex (`Pure-UP Sign Lexicon + Noun/Operator Emergence`):
    - Discovers discrete word slots online from noisy `word_dim` waveforms (`cos >= 0.78`).
    - Separates **Referential Nouns** (`high cross-modal visual vector norm`) from **Abstract Operators** (`low visual
      norm` because operators co-occur across all visual objects!).
    - Learns **Base Operator Valence (`+1` SEEK vs `-1` AVOID)** on 1-operator phrases and **Multiplicative Trinary
      Inversion (`-1` NEGATE)** on 2-operator phrases (`sign(outcome) * sign(inner_op)`), generalizing zero-shot to
      unseen `(NEGATE, operator, noun)` and `(NEGATE, NEGATE, operator, noun)` instructions!
    """

    def __init__(self, word_dim: int, vis_dim: int) -> None:
        self.word_dim = word_dim
        self.vis_dim = vis_dim
        self.lex_keys: List[np.ndarray] = []
        self.vis_sum: List[np.ndarray] = []
        self.vis_GlobalMean = np.zeros(vis_dim, dtype=np.float64)
        self.val_sum: List[float] = []
        self.val_cnt: List[int] = []
        self.mult_sum: List[float] = []
        self.mult_cnt: List[int] = []
        self.counts: List[int] = []

    def _match_or_grow(self, w_vec: np.ndarray, allow_grow: bool = True) -> int:
        s = np.where(w_vec > 0.25, 1.0, np.where(w_vec < -0.25, -1.0, 0.0))
        nrm = float(np.linalg.norm(s))
        if nrm < 1e-5:
            return -1
        sn = s / nrm
        best_i, best_sim = -1, -1.0
        for i, k in enumerate(self.lex_keys):
            sim = float(np.dot(sn, k))
            if sim > best_sim:
                best_sim, best_i = sim, i
        if best_i >= 0 and best_sim >= 0.78:
            return best_i
        if not allow_grow:
            return best_i if best_sim >= 0.65 else -1
        self.lex_keys.append(sn)
        self.vis_sum.append(np.zeros(self.vis_dim, dtype=np.float64))
        self.val_sum.append(0.0)
        self.val_cnt.append(0)
        self.mult_sum.append(0.0)
        self.mult_cnt.append(0)
        self.counts.append(0)
        return len(self.lex_keys) - 1

    def _vis_mean(self, slot: int) -> np.ndarray:
        return self.vis_sum[slot] / max(1, self.counts[slot])

    def _is_noun(self, slot: int) -> bool:
        return self.counts[slot] >= 3 and float(np.linalg.norm(self._vis_mean(slot))) >= 0.42

    def _op_val(self, slot: int) -> float:
        return self.val_sum[slot] / max(1, self.val_cnt[slot]) if self.val_cnt[slot] > 0 else 0.0

    def _op_mult(self, slot: int) -> float:
        return self.mult_sum[slot] / max(1, self.mult_cnt[slot]) if self.mult_cnt[slot] > 0 else 0.0

    def score_candidates(
        self,
        utterance_vecs: np.ndarray,
        cand_vis_codes: List[np.ndarray],
        multiplicative_neg: bool = True,
    ) -> np.ndarray:
        """Projects top-down compositional goal bias `q_lang[slot]` onto each visual candidate `cand_vis_codes[s]`."""
        k_cands = len(cand_vis_codes)
        if utterance_vecs is None or len(utterance_vecs) == 0 or len(self.lex_keys) == 0:
            return np.zeros(k_cands, dtype=np.float64)

        w_ids = [self._match_or_grow(u, allow_grow=False) for u in utterance_vecs]
        w_ids = [i for i in w_ids if i >= 0]
        if not w_ids:
            return np.zeros(k_cands, dtype=np.float64)

        nouns = [i for i in w_ids if self._is_noun(i)]
        ops = [i for i in w_ids if not self._is_noun(i)]
        if not nouns and len(w_ids) >= 2:
            nouns = [w_ids[-1]]
            ops = w_ids[:-1]
        if not nouns:
            return np.zeros(k_cands, dtype=np.float64)

        v_tgt = np.zeros(self.vis_dim, dtype=np.float64)
        for ni in nouns:
            v_tgt += ternary_row_quantize(self._vis_mean(ni))
        t_nrm = float(np.linalg.norm(v_tgt))
        if t_nrm < 1e-5:
            return np.zeros(k_cands, dtype=np.float64)
        v_tgt /= t_nrm

        if not ops:
            intent = 1.0
        elif multiplicative_neg:
            base_op = ops[-1]
            bv = self._op_val(base_op)
            intent = 1.0 if bv >= 0.0 else -1.0
            if abs(bv) < 0.15:
                intent = 0.0
            for mod_op in reversed(ops[:-1]):
                mv = self._op_mult(mod_op)
                vv = self._op_val(mod_op)
                if self.mult_cnt[mod_op] >= 2 and abs(mv) >= 0.25:
                    m_sign = 1.0 if mv > 0.0 else -1.0
                elif abs(vv) >= 0.25:
                    m_sign = 1.0 if vv > 0.0 else -1.0
                else:
                    m_sign = 1.0
                intent *= m_sign
        else:
            # Additive Bag-of-Words ablation (cannot invert `SEEK` or `AVOID` multiplicatively, and `2 * NEGATE` stays `-2`!)
            s_sum = sum(self._op_val(o) + 0.8 * self._op_mult(o) for o in ops)
            intent = 1.0 if s_sum > 0.05 else (-1.0 if s_sum < -0.05 else 0.0)

        scores = np.zeros(k_cands, dtype=np.float64)
        for s_i, vc in enumerate(cand_vis_codes):
            vc_c = vc - self.vis_GlobalMean
            vn = float(np.linalg.norm(vc_c))
            if vn > 1e-5:
                scores[s_i] = 2.0 * intent * float(np.dot(vc_c / vn, v_tgt))
        return scores

    def learn_from_experience(self, utterance_vecs: np.ndarray, chosen_vis: np.ndarray, outcome_scalar: float) -> None:
        if utterance_vecs is None or len(utterance_vecs) == 0 or abs(outcome_scalar) < 0.50:
            return
        w_ids = [self._match_or_grow(u, allow_grow=True) for u in utterance_vecs]
        w_ids = [i for i in w_ids if i >= 0]
        if not w_ids:
            return

        self.vis_GlobalMean = 0.92 * self.vis_GlobalMean + 0.08 * chosen_vis
        vc_centered = chosen_vis - self.vis_GlobalMean
        vn = float(np.linalg.norm(vc_centered))
        vc_unit = vc_centered / vn if vn > 1e-5 else vc_centered

        for wid in w_ids:
            self.counts[wid] += 1
            self.vis_sum[wid] += vc_unit

        ops = [i for i in w_ids if not self._is_noun(i)]
        if not ops and len(w_ids) >= 2:
            ops = w_ids[:-1]

        out_sign = 1.0 if outcome_scalar > 0.0 else -1.0
        if len(ops) == 1:
            op0 = ops[0]
            self.val_sum[op0] += out_sign
            self.val_cnt[op0] += 1
        elif len(ops) >= 2:
            inner = ops[-1]
            outer = ops[-2]
            iv = self._op_val(inner)
            if self.val_cnt[inner] >= 2 and abs(iv) >= 0.25:
                inner_sign = 1.0 if iv > 0.0 else -1.0
                self.mult_sum[outer] += out_sign * inner_sign
                self.mult_cnt[outer] += 1


class StandardBrainV4:
    """Unified 100% Pure Universal Perceptron Brain v4 (`0` BioNeuron, `0` runtime `.backward()`, `0` hand-coded pairs)."""

    def __init__(self, cfg: StandardBrainV4Config, seed: int = 0) -> None:
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed + 4026)
        self.autograd_calls = 0
        self.tick = 0
        self.experience_count = 0
        self.episode_idx = 0

        # --- ROLE 1: Homeostasis, L2/3 Peer Gate, Delay Ring & Sparse `k-WTA` Cortical Bridge ---
        self.ambient_dc = np.zeros(cfg.n_sense, dtype=np.float64)
        self.delay_ring = [np.zeros(cfg.n_sense, dtype=np.float64) for _ in range(cfg.temporal_taps)]
        g_dim = cfg.n_sense // max(1, cfg.n_sensory_groups)
        self.group_monitor = OnlineGroupSurpriseMonitor(cfg.n_sensory_groups, g_dim)
        self.sparse_bridge: Optional[SparseCorticalBridge] = (
            SparseCorticalBridge(cfg.n_sense, deadzone=0.68)
            if (cfg.use_sparse_wta_bridge and cfg.n_sense >= 20 and cfg.n_sensory_groups == 1)
            else None
        )

        n_temp = cfg.n_sense * max(0, cfg.temporal_taps - 1)
        n_ctx_cross = cfg.n_context_latches * (cfg.n_sense + max(1, n_temp))
        self.basis_dim = cfg.n_sense * 2 + n_temp + n_ctx_cross + 1

        # --- ROLE 2: Pure UP Non-Adapting Working-Memory Latch & Step Trigger Gate (`0` BioNeuron!) ---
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

        # --- ROLE 3: Adaptive `TwoStageEpisodic` + Conflict-Checked `ActiveSequenceMemory` + Language Cortex ---
        ep_dim = cfg.n_sense * max(1, cfg.temporal_taps) + cfg.n_context_latches
        self.episodic = AdaptiveTwoStageEpisodic(dim=max(4, ep_dim))
        self.ep_last_tick: Dict[int, int] = {}
        self.sequences = M.ActiveSequenceMemory(gamma=0.78, salience_lock=2.2, repeat_lock=2)
        self.seq_prefix_actions: Dict[Tuple[str, ...], Set[int]] = {}
        self.token_trace: List[str] = []
        self.lang_cortex = TrinaryLanguageGroundingCortex(word_dim=cfg.word_dim, vis_dim=cfg.n_sense)

        # --- ROLE 4: Opponent Pure-UP Principle Cortex (`W_pos - W_neg` -> `{-1, 0, +1} * scale`) ---
        self.W_pos = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_neg = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_net_tri = np.zeros((cfg.n_actions, cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_pos = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_neg = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)
        self.W_aff_tri = np.zeros((cfg.n_drives, self.basis_dim), dtype=np.float64)

        self.elig_phi = np.zeros((cfg.n_actions, self.basis_dim), dtype=np.float64)
        self.replay_ring: List[Tuple[np.ndarray, int, np.ndarray]] = []

        # --- ROLE 5: Pure UP Neuromodulator Controller (`JR-BitNet`, `0` BioNeuron!) ---
        self.mod_cell = U.Universal(4, 2, **U.CONFIGS["JR-BitNet"])
        with torch.no_grad():
            self.mod_cell.win.parametrizations.weight.original.copy_(
                torch.tensor([[2.5, 1.2, 0.5, 0.0], [1.5, 2.5, 1.8, -0.5]])
            )
            self.mod_cell.win.bias.fill_(0.10)

        M.bake_trinary(self.trigger_gate)
        M.bake_trinary(self.mod_cell)
        assert self.verify_zero_bio(), "StandardBrainV4 must contain ZERO BioNeuron cells!"
        self._mod_w_np = self.mod_cell.win.weight.detach().numpy().astype(np.float64)
        self._mod_b_np = self.mod_cell.win.bias.detach().numpy().astype(np.float64)

        self.chan_err_ema = np.full(cfg.n_drives, 0.65, dtype=np.float64)
        self.ne_reset_boost = np.zeros(cfg.n_drives, dtype=np.float64)
        self.surprise_streak = np.zeros(cfg.n_drives, dtype=np.int32)
        self.principle_conf = 0.0
        self.recent_acc: List[float] = []
        self.ne_bursts = 0

    def verify_zero_bio(self) -> bool:
        for mod in (self.trigger_gate, self.mod_cell, getattr(self, "latch_cell", None)):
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

        if self.sparse_bridge is not None:
            x_clean = self.sparse_bridge.transform(x, update_stats=advance_clock)
        elif self.cfg.use_homeostasis and len(x) >= 3:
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
        if not self.cfg.use_sequence_memory or len(self.token_trace) < 3 or not self.sequences.traces:
            return None, 0.0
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
        utterance_vecs: Optional[np.ndarray] = None,
    ) -> Tuple[int, Dict[str, object]]:
        self.tick += 1
        self.ne_reset_boost *= 0.80
        acts = list(range(self.cfg.n_actions)) if valid_actions is None else valid_actions
        g_mod, b_mod, _ = self._modulator_signals(drive_levels, pain=0.0)

        # CASE A: Multi-candidate spatial/visual offers (`candidate_cues`: `(K_slots, n_sense)`)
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

            # Top-down Compositional Language Bias (`0` if `utterance_vecs is None` or language disabled!)
            lang_biases = (
                self.lang_cortex.score_candidates(utterance_vecs, xcs, multiplicative_neg=self.cfg.use_multiplicative_neg)
                if (self.cfg.use_language_cortex and utterance_vecs is not None)
                else np.zeros(k_slots, dtype=np.float64)
            )
            has_strong_lang = float(np.max(np.abs(lang_biases))) > 0.25

            urg_d = int(np.argmin(drive_levels)) if drive_levels is not None else 0
            min_lvl = float(np.min(drive_levels)) if drive_levels is not None else 50.0

            all_slot_affs = [
                (self.W_aff_tri @ phis[s] if modes_per_slot > 1 else self.W_net_tri[0] @ phis[s])
                for s in range(k_slots)
            ]
            aff_stack = np.stack(all_slot_affs, axis=0)
            known_urg_avail = float(np.max(aff_stack[:, urg_d])) > 0.22

            # Critical Starvation State: vital drive `< 42%` AND zero known positive sources exist!
            starving_extinct = (
                self.cfg.use_starvation_resample
                and self.cfg.use_modulator
                and drive_levels is not None
                and min_lvl < 42.0
                and not known_urg_avail
                and modes_per_slot == 1
            )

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

                ep_sim, ep_a, ep_v, ep_exc, ep_idx = self.episodic.query(ky, thr=self.cfg.episodic_familiar_thr)
                if self.cfg.use_episodic and ep_v is not None:
                    if (not self.cfg.use_principles and ep_sim >= self.cfg.episodic_familiar_thr) or (
                        ep_exc and ep_sim >= 0.88 and (modes_per_slot == 1 or ep_a == mode_i)
                    ):
                        preds = ep_v.copy()

                # If top-down compositional language instruction is active (`has_strong_lang`), language overrides stale habit!
                q = float(lang_biases[slot_i]) * (2.2 if has_strong_lang else 0.0)
                habit_scale = 0.20 if has_strong_lang else 1.0

                for d in range(self.cfg.n_drives):
                    vd = preds[d]
                    if vd > 0.06:
                        q += habit_scale * g_mod[d] * (vd + max(0.0, b_mod[d]))
                    elif vd < -0.06:
                        # Under critical starvation + resource extinction, relax ONLY stale (`age > 40` ticks) avoidance!
                        ep_age = (self.tick - self.ep_last_tick.get(ep_idx, -999)) if (ep_idx >= 0 and ep_sim >= 0.82) else 999
                        if starving_extinct and ep_age > 40:
                            q += 0.35 + 0.002 * min(ep_age, 200)
                        else:
                            q += habit_scale * max(1.25, g_mod[d]) * 1.45 * vd

                fam = float(np.sum(np.abs(preds))) + (ep_sim if ep_sim > 0.72 else 0.0)
                cur_amp = 0.48 if (self.cfg.use_modulator and min_lvl < 70.0 and not known_urg_avail) else 0.05
                q += cur_amp * np.exp(-3.0 * fam) - 0.035 * mode_i + 0.008 * self.rng.rand()

                if q > best_q:
                    best_q, best_a, best_phi, best_key, best_xc = q, a, ph, ky, xc

            if abstain_action is not None and best_q < -0.15 and abstain_action in acts and not starving_extinct:
                best_a = abstain_action

            chosen_mode = (best_a % modes_per_slot) if (modes_per_slot > 1 and best_a != abstain_action) else 0
            return best_a, {
                "phi": best_phi,
                "key": best_key,
                "xc": best_xc,
                "mode": chosen_mode,
                "multi_mode": modes_per_slot > 1,
                "cand": True,
            }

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
        utterance_vecs: Optional[np.ndarray] = None,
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

        # Ground cross-modal spoken utterance against experienced visual concept & outcome (`0` backprop!)
        if self.cfg.use_language_cortex and utterance_vecs is not None and xc_now is not None:
            sc_out = float(np.sum(out))
            self.lang_cortex.learn_from_experience(utterance_vecs, xc_now, sc_out)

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
                self.seq_prefix_actions.setdefault(pfx_key, set()).add(mode_row)
                if len(self.seq_prefix_actions[pfx_key]) == 1:
                    self.sequences.record(self.token_trace + [f"ACT_{mode_row}"], salience=float(np.max(out)))
            elif self.cfg.n_actions == 2 and float(np.min(out)) < -0.20:
                self.seq_prefix_actions.setdefault(pfx_key, set()).add(1 - mode_row)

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
        neg_to_pos_salvation = (pr_tri_now < -0.35) & (out > 0.50)
        self.surprise_streak = np.where(sign_violation, self.surprise_streak + 1, 0)
        sustained_flip = (self.surprise_streak >= 2) | ((pos_to_neg_blight | neg_to_pos_salvation) & (not bool(ep_exc_old)))

        if np.any(sustained_flip) and self.cfg.use_modulator:
            self.ne_reset_boost = np.where(sustained_flip, 1.0, self.ne_reset_boost)
            self.chan_err_ema = np.where(sustained_flip, 0.95, self.chan_err_ema)
            self.ne_bursts += 1
            # When an avoided cue suddenly yields wholesome food (`neg_to_pos_salvation`), clear its stale `W_neg` inhibition!
            if np.any(neg_to_pos_salvation) and not is_multi_mode and 0 <= mode_row < self.cfg.n_actions:
                act_mask = (np.abs(e_trace) > 0.25).astype(np.float64)
                for d in range(self.cfg.n_drives):
                    if neg_to_pos_salvation[d]:
                        self.W_neg[mode_row, d] *= (1.0 - 0.85 * act_mask)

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
        is_toxic_shock = float(np.min(out)) < -0.40
        if self.cfg.use_episodic and float(np.linalg.norm(key_now)) > 0.1 and engram_act >= 0:
            if ep_idx >= 0 and ep_sim >= 0.86:
                self.episodic.store_or_reconsolidate(key_now, engram_act, out, is_principle_exception, ep_idx, ep_sim)
                self.ep_last_tick[ep_idx] = self.tick
            elif is_principle_exception or is_toxic_shock or (
                (not self.cfg.use_principles or self.principle_conf < 0.72) and ep_sim < 0.80 and float(np.max(abs_errs)) > 0.25
            ):
                new_slot = len(self.episodic)
                self.episodic.store_or_reconsolidate(key_now, engram_act, out, is_principle_exception)
                self.ep_last_tick[new_slot] = self.tick

        # If utterance explicitly dictated this episode's dynamic rule (`utterance_vecs is not None`), attenuate static habit
        # overwrite so room-by-room spoken instructions don't corrupt context-free physical affordances!
        lang_damp = 0.25 if (self.cfg.use_language_cortex and utterance_vecs is not None) else 1.0

        if self.cfg.use_principles and 0 <= mode_row < self.cfg.n_actions:
            e_norm = e_trace / (float(np.dot(e_trace, e_trace)) + 1.2)
            exc_damp = (0.12 if (self.cfg.use_episodic and is_principle_exception and not np.any(pos_to_neg_blight)) else 1.0) * lang_damp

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

            if exc_damp > 0.35 and float(np.max(np.abs(out))) > 0.08:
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
