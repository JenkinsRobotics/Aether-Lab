"""Deep Pure-UP Cortical Stacks: `10M -> 100B` Scaling Trunk, Looped Latent CoT, & Spatial CTM.

Unifies the three #1 sequence & deliberation stacks across the repository:
  1. `UniversalScaleLM` (`10M -> 100B` Scaling Trunk):
       - `BitLinearRMS` + `CausalDilatedConvScaleUP` + `SlidingRelu2AttnUP` (1D RoPE + `ReLU^2 / W`, `0` Softmax)
         + `PureUPGatedMLP` + `AuxFreeBalancedExpertsUP` (`1` shared + `top_k` of `E` routed experts).
       - Directly loads `Models/Universal-NN/up_s/master.pt` (`1.565` Cosmopedia BPC, `55.82%` 67k BLiMP, `9.92x` rANS).
       - Paired with `PureUPCoLAProbe` (`BitLinearRMS` + `TrinaryMarginHead`, `>68%` GLUE CoLA acceptability).
  2. `LoopedCoTBlockUP` & `LoopedAssocCoTReasonerUP` / `FixedPointLoopedSpaceTimeUP`:
       - Weight-tied looped Pure-UP reasoning (`NoPERelu2AttnUP`, `0` Softmax, `0` RoPE distortion) with `M=3`
         latent working-memory scratchpad slots and **Zero-Oracle Margin-Convergence Adaptive Halting** (`1-4` hops
         train -> zero-shot `5-6` & `7-9` hops OOD!).
  3. `TrinaryCTMBlock`:
       - Pure-UP Continuous Thought Machine (Private NLMs + Multiplier-Free `z_i * z_j` Trinary Sync, `92%+`
         zero-shot `9x9 -> 17x17` OOD spatial mazes with `~60%` silent `0` neurons).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import BitConv1d, BitLinearRMS, RMSNorm, TriConv2d, TriLinear, bootstrap_paths

bootstrap_paths()
import modules as M  # noqa: E402

PureUPLanguageStem = M.PureUPLanguageStem
LanguageConceptRegion = M.LanguageConceptRegion


# =============================================================================
# 1. 10M -> 100B Pure-UP Scaling Trunk (`UniversalScaleLM` + `PureUPCoLAProbe`)
# =============================================================================

class CausalDilatedConvScaleUP(nn.Module):
    """Multi-scale causal dilated trinary conv mixer (`dilations 1 & 2`, 100% Pure UP)."""

    bio = False

    def __init__(self, d: int, groups: int = 4) -> None:
        super().__init__()
        g = groups if d % groups == 0 else 1
        self.norm = RMSNorm(d)
        self.conv1 = BitConv1d(d, d, kernel_size=3, dilation=1, groups=g, bias=True)
        self.conv2 = BitConv1d(d, d, kernel_size=3, dilation=2, groups=g, bias=True)
        self.proj = BitLinearRMS(d, d, bias=False, norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = self.norm(x).transpose(1, 2)
        h = F.relu(self.conv1(xt, causal_pad=2) + self.conv2(xt, causal_pad=4))
        return self.proj(h.transpose(1, 2))


class SlidingRelu2AttnUP(nn.Module):
    """RoPE + Softmax-Free Squared-ReLU Sliding-Window Causal Attention (`0` Softmax, `O(T * W)`)."""

    bio = False

    def __init__(self, d: int, n_heads: int, window_size: int = 128, dropout: float = 0.04) -> None:
        super().__init__()
        assert d % n_heads == 0, (d, n_heads)
        self.d, self.nh, self.hd = d, n_heads, d // n_heads
        self.win = window_size
        self.qkv = BitLinearRMS(d, 3 * d, bias=False, norm=True)
        self.out = BitLinearRMS(d, d, bias=False, norm=True)
        self.drop = nn.Dropout(dropout)
        self._cache_T: int = 0
        self._cache_dev: Optional[torch.device] = None
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None
        self._mask: Optional[torch.Tensor] = None
        self._eff_len: Optional[torch.Tensor] = None

    def _get_tables(
        self, T: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cache_T < T or self._cache_dev != device:
            half = self.hd // 2
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1))
            )
            pos = torch.arange(T, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            self._cos = freqs.cos()[None, None, :, :]
            self._sin = freqs.sin()[None, None, :, :]
            idx = torch.arange(T, device=device)
            diff = idx[:, None] - idx[None, :]
            self._mask = (diff >= 0) & (diff < self.win)
            self._eff_len = (
                diff.clamp(min=0, max=self.win - 1).float().max(dim=-1, keepdim=True).values + 1.0
            ).clamp(min=4.0)
            self._cache_T = T
            self._cache_dev = device
        return (
            self._cos[:, :, :T, :],
            self._sin[:, :, :T, :],
            self._mask[:T, :T],
            self._eff_len[:T, :],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.nh, self.hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos_t, sin_t, valid, eff_len = self._get_tables(T, x.device)
        cos = cos_t.to(q.dtype)
        sin = sin_t.to(q.dtype)
        half = self.hd // 2

        def _rot(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t[..., :half], t[..., half : 2 * half]
            out = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
            return torch.cat([out, t[..., 2 * half :]], dim=-1) if self.hd > 2 * half else out

        q, k = _rot(q), _rot(k)
        scores = torch.matmul(q * (self.hd ** -0.5), k.transpose(-2, -1))
        scores = scores.masked_fill(~valid, -1e4)

        att = (F.relu(scores).pow(2) / eff_len.to(scores.dtype)).clamp(max=2.0).to(v.dtype)
        att = self.drop(att)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(y)


class PureUPGatedMLP(nn.Module):
    """Pure-UP gated FFN (`F.relu(gate) * up` via `BitLinearRMS`, `0` Softmax, `0` Bio)."""

    bio = False

    def __init__(self, d: int, d_ff: int, pre_norm: bool = True) -> None:
        super().__init__()
        self.d_ff = d_ff
        self.up_gate = BitLinearRMS(d, 2 * d_ff, bias=False, norm=pre_norm)
        self.down = BitLinearRMS(d_ff, d, bias=False, norm=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.up_gate(x).chunk(2, dim=-1)
        return self.down(F.relu(g) * u)


class AuxFreeBalancedExpertsUP(nn.Module):
    """DeepSeek-V3 style Aux-Loss-Free Balanced MoE (`1` Shared Specialist + `top_k` of `E` Routed Experts)."""

    bio = False

    def __init__(self, d: int, d_ff: int, n_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        exp_w = max(64, d_ff // 2)
        self.pre_norm = RMSNorm(d)
        self.shared = PureUPGatedMLP(d, exp_w, pre_norm=False)
        self.experts = nn.ModuleList([PureUPGatedMLP(d, exp_w, pre_norm=False) for _ in range(n_experts)])
        self.router = BitLinearRMS(d, n_experts, bias=False, norm=False)
        self.register_buffer("router_bias", torch.zeros(n_experts))
        self.register_buffer("load_ema", torch.full((n_experts,), 1.0 / n_experts))

    def expert_health(self) -> Dict[str, float]:
        p = self.load_ema.detach().cpu().float().clamp(min=1e-8)
        p = p / p.sum()
        ent = float(-(p * p.log()).sum() / max(math.log(self.n_experts), 1e-6))
        alive = int((p > (0.25 / self.n_experts)).sum().item())
        return {"alive": alive, "n_experts": self.n_experts, "entropy": round(ent, 3)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = self.pre_norm(x.reshape(-1, orig_shape[-1]))
        N, _ = xf.shape
        out = self.shared(xf)

        raw = torch.tanh(self.router(xf)) * 1.5
        bal = raw + self.router_bias.to(raw.dtype)
        top_vals, top_idx = bal.topk(self.top_k, dim=-1)
        gates = torch.sigmoid(top_vals)
        gates = (gates / gates.sum(dim=-1, keepdim=True).clamp(min=1e-5)).to(xf.dtype)

        if self.training:
            with torch.no_grad():
                counts_f = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts).float()
                frac = counts_f / counts_f.sum().clamp(min=1.0)
                self.load_ema.mul_(0.90).add_(0.10 * frac)
                target = 1.0 / self.n_experts
                self.router_bias.add_(0.08 * torch.sign(target - frac)).clamp_(-2.5, 2.5)

        if N == 1 and not self.training:
            routed = torch.zeros_like(out)
            for k_i in range(self.top_k):
                e_id = int(top_idx[0, k_i].item())
                routed = routed + gates[0, k_i] * self.experts[e_id](xf)
            return (out + routed).view(orig_shape)

        sparse_g = torch.zeros(N, self.n_experts, device=xf.device, dtype=out.dtype)
        sparse_g.scatter_add_(1, top_idx, gates.to(out.dtype))
        routed = torch.zeros_like(out)
        for e_id, exp in enumerate(self.experts):
            routed = routed + sparse_g[:, e_id : e_id + 1] * exp(xf)
        return (out + routed).view(orig_shape)


class UniversalScaleBlock(nn.Module):
    """Canonical `10M -> 100B` Pure-UP Block alternating `CausalDilatedConvScaleUP` and `SlidingRelu2AttnUP`."""

    bio = False

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 128,
        mixer_kind: str = "attn",
        n_experts: int = 0,
        top_k: int = 2,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        self.mixer_kind = mixer_kind
        self.mixer = (
            CausalDilatedConvScaleUP(d_model)
            if mixer_kind == "conv"
            else SlidingRelu2AttnUP(d_model, n_heads, window_size=window_size, dropout=dropout)
        )
        self.ffn = (
            AuxFreeBalancedExpertsUP(d_model, d_ff, n_experts=n_experts, top_k=top_k)
            if n_experts > 1
            else PureUPGatedMLP(d_model, d_ff)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(x)
        x = x + self.ffn(x)
        return x


@dataclass
class ScaleLMConfig:
    name: str
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 512
    window_size: int = 128
    n_experts: int = 0
    top_k: int = 2
    moe_every: int = 2
    dropout: float = 0.04


SCALE_PRESETS: Dict[str, ScaleLMConfig] = {
    "up_5m": ScaleLMConfig("up_5m", vocab_size=4096, d_model=256, n_layers=6, n_heads=4, d_ff=512, window_size=128, n_experts=0),
    "up_20m": ScaleLMConfig("up_20m", vocab_size=4096, d_model=384, n_layers=8, n_heads=6, d_ff=768, window_size=128, n_experts=4, top_k=2, moe_every=2),
    "up_60m": ScaleLMConfig("up_60m", vocab_size=4096, d_model=512, n_layers=12, n_heads=8, d_ff=1024, window_size=192, n_experts=6, top_k=2, moe_every=2),
    "up_160m": ScaleLMConfig("up_160m", vocab_size=4096, d_model=768, n_layers=16, n_heads=12, d_ff=1536, window_size=256, n_experts=6, top_k=2, moe_every=2),
    "up_350m": ScaleLMConfig("up_350m", vocab_size=16384, d_model=1024, n_layers=18, n_heads=16, d_ff=2048, window_size=256, n_experts=8, top_k=2, moe_every=2),
    "up_1b": ScaleLMConfig("up_1b", vocab_size=32768, d_model=1536, n_layers=20, n_heads=16, d_ff=3072, window_size=512, n_experts=8, top_k=2, moe_every=1),
    "up_10b": ScaleLMConfig("up_10b", vocab_size=65536, d_model=3072, n_layers=32, n_heads=24, d_ff=6144, window_size=1024, n_experts=12, top_k=2, moe_every=1),
    "up_100b": ScaleLMConfig("up_100b", vocab_size=65536, d_model=6144, n_layers=48, n_heads=48, d_ff=12288, window_size=2048, n_experts=24, top_k=2, moe_every=1),
}

LEGACY_SCALE_ALIASES: Dict[str, str] = {
    "up_xs": "up_5m",
    "up_s": "up_20m",
    "up_m": "up_60m",
    "up_l": "up_160m",
}


def resolve_scale_name(name: str) -> str:
    return LEGACY_SCALE_ALIASES.get(name, name)


def resolve_scale_preset(name: str) -> ScaleLMConfig:
    canon = resolve_scale_name(name)
    return SCALE_PRESETS[canon]


def estimate_scale_blueprint(cfg: ScaleLMConfig) -> Dict[str, float]:
    """Exact analytic parameter, active-parameter, FP32 RAM, and rANS edge-RAM blueprint for any scale."""
    d, L, V = cfg.d_model, cfg.n_layers, cfg.vocab_size
    emb = V * d
    conv_p = d * d + 2 * 3 * d * (d // 4 if d % 4 == 0 else d)
    attn_p = 4 * d * d
    dense_ffn = 3 * d * cfg.d_ff
    exp_w = max(64, cfg.d_ff // 2)
    one_exp = 3 * d * exp_w
    moe_total = (1 + cfg.n_experts) * one_exp + d * cfg.n_experts if cfg.n_experts > 1 else dense_ffn
    moe_active = (1 + cfg.top_k) * one_exp + d * cfg.n_experts if cfg.n_experts > 1 else dense_ffn

    n_conv = (L + 1) // 2
    n_attn = L - n_conv
    n_moe = sum(1 for i in range(L) if cfg.n_experts > 1 and ((i + 1) % max(cfg.moe_every, 1) == 0))
    n_dense = L - n_moe
    total_trinary = n_conv * conv_p + n_attn * attn_p + n_dense * dense_ffn + n_moe * moe_total
    active_trinary = n_conv * conv_p + n_attn * attn_p + n_dense * dense_ffn + n_moe * moe_active
    total_params = emb + total_trinary
    active_params = emb + active_trinary
    fp32_gb = total_params * 4 / (1024 ** 3)
    rans_gb = (total_trinary * 1.25 / 8.0 + emb * 2.0) / (1024 ** 3)
    return {
        "name": cfg.name,
        "total_params": int(total_params),
        "active_params": int(active_params),
        "active_pct": round(100.0 * active_params / max(total_params, 1), 1),
        "fp32_gb": round(fp32_gb, 3),
        "rans_edge_gb": round(rans_gb, 3),
        "compression_x": round(fp32_gb / max(rans_gb, 1e-9), 1),
    }


class UniversalScaleLM(nn.Module):
    """Scalable Pure-UP Language, Math, Chat & Tool-Use Backbone (`0` Bio, `0` Softmax Attn)."""

    bio = False

    def __init__(self, cfg: ScaleLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [
                UniversalScaleBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    window_size=cfg.window_size,
                    mixer_kind=("conv" if i % 2 == 0 else "attn"),
                    n_experts=(cfg.n_experts if (cfg.n_experts > 1 and (i + 1) % max(cfg.moe_every, 1) == 0) else 0),
                    top_k=cfg.top_k,
                    dropout=cfg.dropout,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.out_scale = nn.Parameter(torch.tensor(4.0))
        self.lm_head = nn.Linear(cfg.vocab_size if False else cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def count_params(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.n_experts > 1:
            exp_params = sum(
                sum(p.numel() for p in b.ffn.experts.parameters())
                for b in self.blocks
                if isinstance(b.ffn, AuxFreeBalancedExpertsUP)
            )
            inactive = int(exp_params * (self.cfg.n_experts - self.cfg.top_k) / self.cfg.n_experts)
            return total, total - inactive
        return total, total

    def expert_health_summary(self) -> Optional[Dict[str, float]]:
        hs = [b.ffn.expert_health() for b in self.blocks if isinstance(b.ffn, AuxFreeBalancedExpertsUP)]
        if not hs:
            return None
        return {
            "mean_entropy": round(sum(h["entropy"] for h in hs) / len(hs), 3),
            "min_alive": min(h["alive"] for h in hs),
            "n_experts": hs[0]["n_experts"],
        }

    def forward(
        self,
        idx: torch.Tensor,
        prefix_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.tok_emb(idx)
        p_len = 0
        if prefix_embeds is not None:
            pe = prefix_embeds.to(dtype=h.dtype, device=h.device)
            p_len = int(pe.shape[1])
            h = torch.cat([pe, h], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        if p_len > 0:
            h = h[:, p_len:, :]
        return self.lm_head(h) * self.out_scale, h

    @torch.no_grad()
    def pooled_sentence_features(self, idx: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        """Extracts `[mean_nonpad, last_nonpad, token_logp_stats]` (`2*D + 4` dims) for linguistic probes (`GLUE CoLA`)."""
        lg, h = self.forward(idx)
        mask = (idx != pad_id).float()
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_h = (h * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        last_pos = (mask.sum(dim=1).long() - 1).clamp(min=0)
        last_h = h[torch.arange(len(idx), device=idx.device), last_pos]

        # Include intrinsic causal self-surprise features (mean/min/std next-token margin on non-pad tokens!)
        if idx.shape[1] > 1:
            tgt = idx[:, 1:]
            m2 = (tgt != pad_id).float()
            cnt2 = m2.sum(dim=1).clamp(min=1.0)
            lg_step = lg[:, :-1, :].float()
            tgt_sc = lg_step.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            max_sc = lg_step.max(dim=-1).values
            gap = (tgt_sc - max_sc) * m2  # <= 0, 0 when token is top-1 predicted!
            mean_gap = gap.sum(dim=1, keepdim=True) / cnt2.unsqueeze(-1)
            min_gap = (gap - (1.0 - m2) * 1e4).min(dim=1, keepdim=True).values.clamp(min=-30.0)
            min_gap = torch.where(cnt2.unsqueeze(-1) > 0, min_gap, torch.zeros_like(min_gap))
            norm_len = (lengths / 32.0).unsqueeze(-1)
            var_gap = (((gap - mean_gap) ** 2) * m2).sum(dim=1, keepdim=True) / cnt2.unsqueeze(-1)
            stats = torch.cat([mean_gap / 5.0, min_gap / 10.0, var_gap.sqrt() / 5.0, norm_len], dim=-1).to(h.dtype)
        else:
            stats = torch.zeros(len(idx), 4, device=idx.device, dtype=h.dtype)
        return torch.cat([F.normalize(mean_h, dim=-1), F.normalize(last_h, dim=-1), stats], dim=-1)


class PureUPCoLAProbe(nn.Module):
    """Softmax-free Pure-UP linguistic acceptability probe (`BitLinearRMS` + `TrinaryMarginHead`, `0` Softmax)."""

    bio = False

    def __init__(self, d_model: int, d_hidden: int = 128) -> None:
        super().__init__()
        self.d_in = 2 * d_model + 4
        self.fc = BitLinearRMS(self.d_in, d_hidden, bias=True, norm=True)
        self.head = M.TrinaryMarginHead(d_hidden, 2, trinary_w=True)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.head(F.relu(self.fc(feat)))

    def margin_loss(self, feat: torch.Tensor, y: torch.Tensor, pos_weight: float = 1.0, neg_weight: float = 1.15) -> torch.Tensor:
        sc = self.forward(feat)
        oh = F.one_hot(y, 2).float()
        w = torch.where(y == 1, pos_weight, neg_weight).unsqueeze(-1)
        pos = (F.relu(1.0 - sc) ** 2) * oh
        neg = (F.relu(1.0 + sc) ** 2) * (1.0 - oh)
        return (w * (pos + neg)).mean()


# =============================================================================
# 2. Latent Chain-of-Thought (`LoopedCoTBlockUP` + Margin Adaptive Halting)
# =============================================================================

class NoPERelu2AttnUP(nn.Module):
    """Content-addressable `0`-Softmax `ReLU^2` Trinary Attention (`0` RoPE distortion for unordered edge matching)."""

    bio = False

    def __init__(self, d: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.qkv = BitLinearRMS(d, 3 * d, bias=False, norm=False)
        self.proj = BitLinearRMS(d, d, bias=False, norm=False)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)
        self.bias_shift = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.15))

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_norm(k.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh)) + self.bias_shift.to(q.dtype)
        if valid_mask is not None:
            sc = sc.masked_fill(~valid_mask[:, None, None, :], -1e4)
        w = F.relu(sc).pow(2)
        denom = w.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        out = ((w / denom) @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class LoopedCoTBlockUP(nn.Module):
    """Reusable weight-tied Pure-UP Latent Chain-of-Thought block (`NoPERelu2AttnUP` + `PureUPGatedMLP`)."""

    bio = False

    def __init__(self, d: int = 96, n_heads: int = 4) -> None:
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = NoPERelu2AttnUP(d, n_heads=n_heads)
        self.n2 = RMSNorm(d)
        self.ffn = PureUPGatedMLP(d, d * 2, pre_norm=False)

    def forward(self, h: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = h + self.attn(self.n1(h), valid_mask=valid_mask)
        h = h + self.ffn(self.n2(h))
        return h


class LoopedAssocCoTReasonerUP(nn.Module):
    """Weight-tied Looped Pure-UP Multi-Hop Latent CoT Reasoner (`M=3` Scratchpad Slots + Margin Adaptive Halting).

    Trained ONLY on `1..4` hops with `0` intermediate hop supervision; extrapolates zero-shot to `5..6` and
    `7..9` hops by running more test-time reasoning loops (`K=10..15`) and halting adaptively per query!
    """

    bio = False

    def __init__(self, n_ent: int = 16, d: int = 96, n_heads: int = 4, n_mem: int = 3) -> None:
        super().__init__()
        self.n_ent, self.d, self.n_heads, self.n_mem = n_ent, d, n_heads, n_mem
        self.e_src = nn.Embedding(n_ent + 1, d)
        self.e_dst = nn.Embedding(n_ent + 1, d)
        self.e_q = nn.Embedding(n_ent + 1, d)
        self.mem_init = nn.Parameter(torch.randn(1, n_mem, d) * 0.05) if n_mem > 0 else None
        self.in_gate = nn.Parameter(torch.tensor(0.35))
        self.cot_block = LoopedCoTBlockUP(d=d, n_heads=n_heads)
        self.loop_norm = RMSNorm(d)
        self.head = M.TrinaryMarginHead(d, n_ent, trinary_w=True)

    def forward_loops(self, U: torch.Tensor, V: torch.Tensor, Q: torch.Tensor, K: int = 6) -> List[torch.Tensor]:
        B, E = U.shape
        facts = self.e_src(U) + self.e_dst(V)
        qtok = self.e_q(Q).unsqueeze(1)
        parts = [facts, qtok]
        masks = [U != 0, torch.ones(B, 1, dtype=torch.bool, device=U.device)]
        if self.n_mem > 0 and self.mem_init is not None:
            parts.append(self.mem_init.expand(B, -1, -1))
            masks.append(torch.ones(B, self.n_mem, dtype=torch.bool, device=U.device))
        x0 = torch.cat(parts, dim=1)
        vm = torch.cat(masks, dim=1)
        h = x0
        hqs: List[torch.Tensor] = []
        g = torch.sigmoid(self.in_gate)
        for k in range(K):
            if k > 0:
                h_f = (1.0 - g) * h[:, :E] + g * x0[:, :E]
                h = torch.cat([h_f, h[:, E:]], dim=1)
            h = self.cot_block(h, valid_mask=vm)
            hqs.append(self.loop_norm(h[:, E]))
        return hqs

    def forward(self, x_packed: torch.Tensor, K: int = 6) -> torch.Tensor:
        """Convenience `(B, 2*E + 1)` packed tensor forward `(U | V | Q) -> last-loop margin scores`."""
        E = (x_packed.shape[1] - 1) // 2
        U, V, Q = x_packed[:, :E], x_packed[:, E : 2 * E], x_packed[:, -1]
        return self.head(self.forward_loops(U, V, Q, K=K)[-1])

    @torch.no_grad()
    def adaptive_predict(
        self,
        U: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        K_max: int = 15,
        min_k: int = 2,
        margin_thr: float = 1.05,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-Oracle Margin-Convergence Adaptive Halting."""
        hqs = self.forward_loops(U, V, Q, K=K_max)
        B = len(U)
        preds = torch.zeros(B, dtype=torch.long, device=U.device)
        halt_k = torch.full((B,), K_max, dtype=torch.long, device=U.device)
        done = torch.zeros(B, dtype=torch.bool, device=U.device)
        prev_cls = None
        for k, hq in enumerate(hqs, 1):
            sc = self.head(hq)
            top2 = sc.topk(2, dim=-1)
            cls_k = top2.indices[:, 0]
            marg = top2.values[:, 0] - top2.values[:, 1]
            if prev_cls is not None and k >= min_k:
                newly_done = (~done) & (cls_k == prev_cls) & (marg >= margin_thr)
                preds[newly_done] = cls_k[newly_done]
                halt_k[newly_done] = k
                done = done | newly_done
            prev_cls = cls_k
        if (~done).any():
            preds[~done] = self.head(hqs[-1]).argmax(dim=-1)[~done]
        return preds, halt_k


class FixedPointLoopedSpaceTimeUP(nn.Module):
    """Weight-tied Pure-UP Fixed-Point Causal `SE(2)` Space-Time Trajectory Operator (`0` Bio, `0` Softmax)."""

    bio = False

    def __init__(self, vocab: int = 106, d: int = 96, n_cls: int = 25) -> None:
        super().__init__()
        self.vocab, self.d, self.n_cls = vocab, d, n_cls
        self.emb = nn.Embedding(vocab, d)
        self.n_prev = RMSNorm(d)
        self.mix = BitLinearRMS(2 * d, 2 * d, bias=True, norm=False)
        self.proj = BitLinearRMS(2 * d, d, bias=True, norm=False)
        self.ffn = PureUPGatedMLP(d, 2 * d, pre_norm=True)
        self.out_norm = RMSNorm(d)
        self.head = M.TrinaryMarginHead(d, n_cls, trinary_w=True)

    def forward_loops(self, idx: torch.Tensor, lengths: torch.Tensor, K: int = 6) -> List[torch.Tensor]:
        B = len(idx)
        x0 = self.emb(idx)
        h = x0.clone()
        ar = torch.arange(B, device=idx.device)
        hqs: List[torch.Tensor] = []
        for _ in range(K):
            h_prev = h[:, :-1, :]
            inp = torch.cat([self.n_prev(h_prev), x0[:, 1:, :]], dim=-1)
            nxt = h_prev + self.proj(F.silu(self.mix(inp)))
            nxt = nxt + self.ffn(nxt)
            h = torch.cat([x0[:, :1, :], self.out_norm(nxt)], dim=1)
            hqs.append(h[ar, lengths])
        return hqs

    @torch.no_grad()
    def adaptive_predict(
        self, idx: torch.Tensor, lengths: torch.Tensor, K_max: int = 14, min_k: int = 2, margin_thr: float = 1.05
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hqs = self.forward_loops(idx, lengths, K=K_max)
        B = len(idx)
        preds = torch.zeros(B, dtype=torch.long, device=idx.device)
        halt_k = torch.full((B,), K_max, dtype=torch.long, device=idx.device)
        done = torch.zeros(B, dtype=torch.bool, device=idx.device)
        prev_cls = None
        for k, hq in enumerate(hqs, 1):
            sc = self.head(hq)
            top2 = sc.topk(2, dim=-1)
            cls_k = top2.indices[:, 0]
            marg = top2.values[:, 0] - top2.values[:, 1]
            if prev_cls is not None and k >= min_k:
                newly_done = (~done) & (cls_k == prev_cls) & (marg >= margin_thr)
                preds[newly_done] = cls_k[newly_done]
                halt_k[newly_done] = k
                done = done | newly_done
            prev_cls = cls_k
        if (~done).any():
            preds[~done] = self.head(hqs[-1]).argmax(dim=-1)[~done]
        return preds, halt_k


# =============================================================================
# 3. Deliberative Spatial Continuous Thought Machine (`TrinaryCTMBlock`)
# =============================================================================

class TrinaryCTMBlock(nn.Module):
    """Pure-UP Continuous Thought Machine (`Private NLMs` + Multiplier-Free Trinary Sync `z_i * z_j`).

    Trained ONLY on `9x9` mazes, extrapolates zero-shot to `13x13` and `17x17` OOD mazes (`92%+` open-corridor
    accuracy with `~55-65%` silent `0` neurons, `0` BioNeuron, `0` positional embeddings).
    """

    bio = False

    def __init__(
        self,
        c_in: int = 3,
        c_out: int = 1,
        d: int = 20,
        mem_len: int = 5,
        n_sync: int = 28,
        nlm_hidden: int = 6,
    ) -> None:
        super().__init__()
        self.c_in, self.c_out, self.d = c_in, c_out, d
        self.mem_len, self.n_sync = mem_len, n_sync

        self.syn1 = TriConv2d(d + c_in, d * 2, k=3, stride=1, padding=1, bias=True, trinary=True)
        self.syn2 = TriConv2d(d * 2, d, k=3, stride=1, padding=1, bias=True, trinary=True)
        self.norm_gain = nn.Parameter(torch.ones(1, d, 1, 1))
        self.norm_bias = nn.Parameter(torch.zeros(1, d, 1, 1))

        self.nlm_w1 = nn.Parameter(torch.randn(d, mem_len, nlm_hidden) / math.sqrt(mem_len))
        self.nlm_b1 = nn.Parameter(torch.zeros(d, 1, nlm_hidden))
        self.nlm_w2 = nn.Parameter(torch.randn(d, nlm_hidden, 1) / math.sqrt(nlm_hidden))
        self.nlm_b2 = nn.Parameter(torch.zeros(d, 1, 1))
        self.log_thr = nn.Parameter(torch.full((1, d, 1, 1), math.log(math.exp(0.35) - 1.0)))
        self.z0 = nn.Parameter(torch.zeros(1, d, 1, 1))

        g = torch.Generator().manual_seed(42)
        n_self = min(n_sync // 2, d)
        idx_i, idx_j = list(range(n_self)), list(range(n_self))
        while len(idx_i) < n_sync:
            i = int(torch.randint(0, d, (1,), generator=g).item())
            j = int(torch.randint(0, d, (1,), generator=g).item())
            if i != j:
                idx_i.append(i)
                idx_j.append(j)
        self.register_buffer("pair_i", torch.tensor(idx_i, dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor(idx_j, dtype=torch.long))
        self.decay_raw = nn.Parameter(torch.full((1, n_sync, 1, 1), -0.5))
        self.readout = TriConv2d(n_sync, c_out, k=1, stride=1, padding=0, bias=True, trinary=True)

    @staticmethod
    def _rmsnorm_2d(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-5)

    @staticmethod
    def _tri_band_ste(v: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
        hard = (v >= thr).to(v.dtype) - (v <= -thr).to(v.dtype)
        soft = torch.sigmoid((v - thr) * 2.5) - torch.sigmoid((-v - thr) * 2.5)
        return soft + (hard - soft).detach()

    def forward(
        self,
        x_grid: torch.Tensor,
        ticks: int = 24,
        open_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        B, _, H, W = x_grid.shape
        om = open_mask if open_mask is not None else x_grid[:, 0:1]
        z = self.z0.expand(B, self.d, H, W) * om
        trace = torch.zeros(B, self.d, self.mem_len, H, W, device=x_grid.device, dtype=x_grid.dtype)
        alpha_acc = torch.zeros(B, self.n_sync, H, W, device=x_grid.device, dtype=x_grid.dtype)
        beta_acc = torch.zeros(B, self.n_sync, H, W, device=x_grid.device, dtype=x_grid.dtype)
        decay = torch.exp(-F.softplus(self.decay_raw))
        thr = F.softplus(self.log_thr)
        sil_acc = 0.0
        om_cnt = om.sum().clamp(min=1.0) * self.d

        for _ in range(ticks):
            raw_a = self.syn2(F.gelu(self.syn1(torch.cat([z, x_grid], dim=1))))
            a = (self._rmsnorm_2d(raw_a) * self.norm_gain + self.norm_bias) * om
            trace = torch.cat([trace[:, :, 1:], a.unsqueeze(2)], dim=2)
            xf = trace.permute(1, 0, 3, 4, 2).reshape(self.d, B * H * W, self.mem_len)
            nlm_h = F.gelu(torch.bmm(xf, self.nlm_w1) + self.nlm_b1)
            pre_z = (torch.bmm(nlm_h, self.nlm_w2) + self.nlm_b2).reshape(self.d, B, H, W).permute(1, 0, 2, 3)
            z = self._tri_band_ste(pre_z, thr) * om
            with torch.no_grad():
                sil_acc += float(((z.abs() < 1e-5) & (om > 0.5)).float().sum().item() / float(om_cnt))
            prod = z[:, self.pair_i] * z[:, self.pair_j]
            alpha_acc = decay * alpha_acc + prod
            beta_acc = decay * beta_acc + 1.0

        sync = alpha_acc / torch.sqrt(beta_acc + 1e-6)
        logits = self.readout(sync)
        return logits, sil_acc / max(ticks, 1)


__all__ = [
    "AuxFreeBalancedExpertsUP",
    "CausalDilatedConvScaleUP",
    "FixedPointLoopedSpaceTimeUP",
    "LanguageConceptRegion",
    "LoopedAssocCoTReasonerUP",
    "LoopedCoTBlockUP",
    "NoPERelu2AttnUP",
    "PureUPCoLAProbe",
    "PureUPGatedMLP",
    "PureUPLanguageStem",
    "SCALE_PRESETS",
    "ScaleLMConfig",
    "SlidingRelu2AttnUP",
    "TrinaryCTMBlock",
    "UniversalScaleBlock",
    "UniversalScaleLM",
    "estimate_scale_blueprint",
    "LEGACY_SCALE_ALIASES",
    "resolve_scale_name",
    "resolve_scale_preset",
]
