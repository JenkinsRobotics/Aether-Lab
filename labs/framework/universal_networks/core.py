"""Core Pure Universal Perceptron primitives, BitLinearRMS scaling layers, lossless rANS packing, and guardrails.

Enforces the empirically proven Pareto-frontier rules across `Universal Networks`:
  1. 100% Pure Universal Perceptrons (`{-1, 0, +1}` weights, zero active Hodgkin-Huxley `BioNeuron` cells).
  2. Zero Softmax classification heads & zero Softmax self-attention (`TrinaryMarginHead` + `ReLU^2` attention).
  3. Per-output-channel / per-filter scaled trinary layers (`BitLinearRMS`, `BitConv1d`, `BitConv2d`) for 10M->100B depth.
  4. Bit-exact weight baking at eval (`bake_trinary`) and Standard #10 lossless rANS export (`pack_trinary_state`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _locate_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "Universal Bio-Perceptron").exists() or (parent / "mk9_100gb_corpus").exists():
            return parent
    return here.parents[2]


ROOT: Path = _locate_repo_root()
UNIV_NET_DIR: Path = Path(__file__).resolve().parents[1]

_SEARCH_PATHS = (
    UNIV_NET_DIR,
    ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron",
    ROOT / "demos" / "demo_0_logic_neuron",
    ROOT / "Universal Perceptron" / "Primitives",
    ROOT / "Universal Bio-Perceptron",
    UNIV_NET_DIR / "Brain & Robotics Demos" / "Emergence Demos" / "demo_18_embodied_organism_maze",
    UNIV_NET_DIR / "Brain & Robotics Demos" / "Emergence Demos" / "demo_24_unified_cortex_lifespan_v3",
    UNIV_NET_DIR / "Brain & Robotics Demos" / "Emergence Demos" / "demo_25_sparse_concept_language_brain_v4",
    ROOT / "Emergence Demos" / "demo_18_embodied_organism_maze",
    ROOT / "Emergence Demos" / "demo_24_unified_cortex_lifespan_v3",
    ROOT / "Emergence Demos" / "demo_25_sparse_concept_language_brain_v4",
)


def bootstrap_paths() -> Path:
    for p in _SEARCH_PATHS:
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)
    return ROOT


bootstrap_paths()

import universal_neuron as U  # noqa: E402
import modules as M  # noqa: E402

# The ONLY 4 canonical Universal Perceptron neuron settings kept on the Pareto frontier.
CANONICAL_UP_MODES: Dict[str, str] = {
    "relu": "JR-BitNet",                       # -1/0/+1 weights, ReLU/graded hidden (core backbone)
    "integer": "JR-BitNet-b1.58",              # -1/0/+1 weights, integer readout
    "band": "TrinaryIO",                       # -1/0/+1 weights, -1/0/+1 epistemic/latch/head band
    "step": "Trinary In, Perceptron (step)",   # -1/0/+1 weights, 0/1 logic trigger gate
}


def make_up(mode: str, n_in: int, n_out: int) -> nn.Module:
    """Create a canonical static Pure Universal Perceptron layer (0 BioNeuron, 0 spiking)."""
    if mode not in CANONICAL_UP_MODES:
        valid = ", ".join(sorted(CANONICAL_UP_MODES))
        raise ValueError(f"Unsupported UP mode {mode!r}; canonical frontier modes are: {valid}")
    cfg = U.CONFIGS[CANONICAL_UP_MODES[mode]]
    layer = U.Universal(n_in, n_out, **cfg)
    assert not layer.bio, "Canonical UP layer must never instantiate a BioNeuron body"
    return layer


class RMSNorm(nn.Module):
    """Fused C++/Metal RMSNorm matching input dtype under bf16/fp16/fp32 autocast."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (d,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class BitLinearRMS(nn.Module):
    """Per-output-channel trinary linear layer (`{-1, 0, +1} * row_scale`) with optional Pre-RMSNorm.

    100% state_dict compatible with `Models/Universal-NN/` (`up_xs`, `up_s`, `up_m`, `scaled_photo_cortex`,
    `duplex_audio`) and zero-retraining convertible to `MLXBitLinearRMS`.
    """

    trinary = True
    trinary_mode = "row"
    bio = False

    def __init__(self, d_in: int, d_out: int, bias: bool = False, norm: bool = True) -> None:
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.norm = RMSNorm(d_in) if norm else nn.Identity()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        self._baked_w: Optional[torch.Tensor] = None

    def _compute_w(self) -> torch.Tensor:
        w = self.weight
        s = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        return w + ((w / s).round().clamp(-1.0, 1.0) * s - w).detach()

    @torch.no_grad()
    def quantize_int8(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact `int8` `{-1, 0, +1}` matrix and per-row `float32` scale."""
        w = self.weight.detach()
        s = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
        q = (w / s).round().clamp(-1.0, 1.0).to(torch.int8)
        return q, s.squeeze(1).float()

    @torch.no_grad()
    def bake(self) -> "BitLinearRMS":
        self.eval()
        self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self) -> "BitLinearRMS":
        self._baked_w = None
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        if w.dtype != xn.dtype:
            w = w.to(xn.dtype)
        b = self.bias.to(xn.dtype) if (self.bias is not None and self.bias.dtype != xn.dtype) else self.bias
        return F.linear(xn, w, b)


class BitConv1d(nn.Module):
    """Per-filter scaled `-1/0/+1` 1D convolution (bakeable & row-wise rANS packable)."""

    trinary = True
    trinary_mode = "row"
    bio = False

    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.stride, self.dilation, self.groups = stride, dilation, groups
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(c_out, c_in // groups, kernel_size))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(c_out)) if bias else None
        self._baked_w: Optional[torch.Tensor] = None

    def _compute_w(self) -> torch.Tensor:
        w = self.weight
        s = w.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        return w + ((w / s).round().clamp(-1.0, 1.0) * s - w).detach()

    @torch.no_grad()
    def bake(self) -> "BitConv1d":
        self.eval()
        self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self) -> "BitConv1d":
        self._baked_w = None
        return self

    def forward(self, x: torch.Tensor, causal_pad: int = 0) -> torch.Tensor:
        if causal_pad > 0:
            x = F.pad(x, (causal_pad, 0))
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        b = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.conv1d(x, w, b, stride=self.stride, dilation=self.dilation, groups=self.groups)


class BitConv2d(nn.Module):
    """Per-filter scaled `-1/0/+1` 2D convolution (bakeable & row-wise rANS packable)."""

    trinary = True
    trinary_mode = "row"
    bio = False

    def __init__(
        self, c_in: int, c_out: int, k: int = 3, stride: int = 1, padding: int = 1, bias: bool = True
    ) -> None:
        super().__init__()
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.empty(c_out, c_in, k, k))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(c_out)) if bias else None
        self._baked_w: Optional[torch.Tensor] = None

    def _compute_w(self) -> torch.Tensor:
        w = self.weight
        s = w.abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        return w + ((w / s).round().clamp(-1.0, 1.0) * s - w).detach()

    @torch.no_grad()
    def bake(self) -> "BitConv2d":
        self.eval()
        self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self) -> "BitConv2d":
        self._baked_w = None
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        b = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding)


# Canonical global-scale bakeable & rANS-packable trinary tensor layers (zero BioNeuron)
TriLinear = M.TriLinearUP
TriConv2d = M.TriConvUP
TriConv1d = M.TriConv1dUP
safe_quadrant_pool = M._safe_2x2_pool

# Baking, SHA-256 sealing, and Standard #10 lossless rANS compression
bake_trinary = M.bake_trinary
unbake_trinary = M.unbake_trinary
rans_pack = M.rans_pack
rans_unpack = M.rans_unpack
module_sha256 = M._module_sha256


def pack_trinary_state(model: nn.Module) -> dict:
    """Standard #10 universal lossless rANS packer — single-pass packing across ALL trinary layer
    types (`global`, `group`, `row_mask`, and per-row/per-filter `BitLinearRMS`/`BitConv1d`/`BitConv2d`),
    plus automatic deduplication of weight-tied tensors (e.g. `lm_head.weight == tok_emb.weight`)."""
    from torch.nn.utils import parametrize as P

    unbake_trinary(model)
    raw_sd = model.state_dict()
    sd = {k: v.detach().cpu() for k, v in raw_sd.items()}
    tri, skip = {}, set()

    tied: Dict[str, str] = {}
    ptr_owner: Dict[int, str] = {}
    for k, v in raw_sd.items():
        if v.is_floating_point() and v.numel() > 256:
            ptr = v.data_ptr()
            if ptr in ptr_owner and ptr_owner[ptr] != k:
                tied[k] = ptr_owner[ptr]
            else:
                ptr_owner[ptr] = k

    def _pack_tensor(key: str, t: torch.Tensor, mode: str = "global", mask=None, active_per_row=None) -> None:
        if key in skip or key in tied:
            return
        orig_shape = tuple(t.shape)
        if mode == "group":
            s = t.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-5)
            q = (t / s).round().clamp(-1, 1).to(torch.int8)
            tri[key] = dict(
                rans=rans_pack(q.reshape(orig_shape[0], -1)),
                scale=s.squeeze(-1).squeeze(-1).float(),
                shape=orig_shape,
                mode=mode,
            )
        elif mode == "row_mask":
            w = t * mask
            s = (w.abs().sum(1, keepdim=True) / max(active_per_row, 1)).clamp(min=1e-5)
            q = ((w / s).round().clamp(-1, 1) * mask).to(torch.int8)
            tri[key] = dict(rans=rans_pack(q), scale=s.squeeze(1).float(), shape=orig_shape, mode=mode)
        elif mode == "row":
            t2 = t.reshape(orig_shape[0], -1)
            s = t2.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
            q = (t2 / s).round().clamp(-1, 1).to(torch.int8)
            tri[key] = dict(rans=rans_pack(q), scale=s.squeeze(1).float(), shape=orig_shape, mode=mode)
        else:
            w = t if mask is None else (t * mask)
            denom = (t.shape[0] * max(active_per_row, 1)) if (mask is not None and active_per_row) else t.numel()
            s = (w.abs().sum() / max(denom, 1)).clamp(min=1e-5)
            q = (w / s).round().clamp(-1, 1)
            if mask is not None:
                q = q * mask
            q = q.to(torch.int8)
            q2d = q.reshape(q.shape[0], -1) if q.dim() >= 2 else q.unsqueeze(0)
            tri[key] = dict(rans=rans_pack(q2d), scale=float(s), shape=orig_shape, mode="global")
        skip.add(key)

    for name, mod in model.named_modules():
        pfx = f"{name}." if name else ""
        if P.is_parametrized(mod, "weight"):
            k = f"{pfx}parametrizations.weight.original"
            if k in sd:
                _pack_tensor(k, sd[k], mode="global")
        elif isinstance(mod, M.GroupedPerceptronLayer):
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode="group")
        elif isinstance(mod, M.StackedGroupedPerceptronRegion):
            _pack_tensor(f"{pfx}hub_w", sd[f"{pfx}hub_w"], mode="global")
        elif isinstance(mod, M.TrinaryMarginHead) and mod.trinary_w:
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode="global")
        elif isinstance(mod, M.TrinaryPeerMonitor):
            _pack_tensor(
                f"{pfx}raw",
                sd[f"{pfx}raw"],
                mode="row_mask" if mod.per_row else "global",
                mask=mod.mask.detach().cpu(),
                active_per_row=mod.active_per_row,
            )
        elif isinstance(mod, M.TrinaryReplay):
            _pack_tensor(f"{pfx}raw", sd[f"{pfx}raw"], mode="row" if mod.per_row else "global")
        elif getattr(mod, "trinary", False) and hasattr(mod, "weight") and f"{pfx}weight" in sd:
            tmode = getattr(mod, "trinary_mode", "global")
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode=tmode)

    rest = {}
    for k, v in sd.items():
        if k in skip or k in tied or k.endswith(".mask"):
            continue
        keep_f32 = any(tag in k for tag in ("running_mean", "running_var", "err_mu", "err_std", "val_l1", "val_m"))
        if v.is_floating_point() and not keep_f32 and v.numel() > 2048:
            rest[k] = v.half()
        else:
            rest[k] = v
    return dict(tri=tri, rest=rest, tied=tied)


def unpack_trinary_state(model: nn.Module, z: dict) -> nn.Module:
    """Inverse of `pack_trinary_state` supporting global, group, row_mask, tied weights, and 2D/3D/4D per-row modes."""
    cur_sd = model.state_dict()
    st = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in z["rest"].items()}
    for k, v in cur_sd.items():
        if k.endswith(".mask") and k not in st:
            st[k] = v
    for k, tz in z["tri"].items():
        q = rans_unpack(tz["rans"]).float().reshape(tz["shape"])
        mode = tz["mode"]
        if mode == "group":
            s = tz["scale"].float().view(-1, 1, 1)
            nz = (q != 0).float().mean(dim=(1, 2), keepdim=True).clamp(min=1e-9)
            st[k] = q * s / nz
        elif mode == "row_mask":
            mask_k = k.rsplit(".", 1)[0] + ".mask"
            mask = st[mask_k].float()
            s = tz["scale"].float().unsqueeze(1)
            active = mask.sum(1, keepdim=True).clamp(min=1.0)
            nz_share = ((q != 0).float().sum(1, keepdim=True) / active).clamp(min=1e-9)
            st[k] = q * s / nz_share
        elif mode == "row":
            q2 = q.reshape(tz["shape"][0], -1)
            s = tz["scale"].float().unsqueeze(1)
            nz = (q2 != 0).float().mean(dim=1, keepdim=True).clamp(min=1e-9)
            st[k] = (q2 * s / nz).reshape(tz["shape"])
        else:
            s = float(tz["scale"])
            nz = float((q != 0).float().mean().clamp(min=1e-9))
            st[k] = q * s / nz
    for alias_k, owner_k in z.get("tied", {}).items():
        if owner_k in st:
            st[alias_k] = st[owner_k]
    model.load_state_dict(st)
    return model


def assert_pure_up(model: nn.Module) -> Dict[str, float]:
    """Audit any `nn.Module` against the Universal Networks frontier invariants.

    Fails fast if ANY active `BioNeuron`, legacy `BioSelective`, `Softmax` head, or `Softmax`
    self-attention sneaks into the module tree.
    """
    banned_types = (nn.Softmax, nn.LogSoftmax, M.Attention, M.BioSelective)
    n_trinary_layers = 0
    trinary_params = 0

    for name, mod in model.named_modules():
        if getattr(mod, "bio", False) or getattr(mod, "active", False):
            raise AssertionError(f"Frontier violation at {name!r}: BioNeuron / active spiking is retired.")
        if isinstance(mod, banned_types):
            raise AssertionError(
                f"Frontier violation at {name!r}: {type(mod).__name__} is retired "
                "(use Softmax-free TrinaryMarginHead / SlidingRelu2AttnUP / NoPERelu2AttnUP)."
            )
        is_tri = (
            getattr(mod, "trinary", False)
            or getattr(mod, "trinary_w", False)
            or isinstance(mod, (M.GroupedPerceptronLayer, M.TrinaryPeerMonitor, M.TrinaryReplay))
        )
        if is_tri:
            n_trinary_layers += 1
            for pname, p in mod.named_parameters(recurse=False):
                if pname in ("weight", "raw"):
                    trinary_params += p.numel()

    total_params = sum(p.numel() for p in model.parameters())
    rest_params = max(0, total_params - trinary_params)
    est_kb = (trinary_params * 0.25 + rest_params * 2.0) / 1024.0
    return {
        "n_trinary_layers": int(n_trinary_layers),
        "total_params": int(total_params),
        "trinary_params": int(trinary_params),
        "trinary_pct": round(100.0 * trinary_params / max(total_params, 1), 2),
        "est_2bit_kb": round(est_kb, 2),
    }


__all__ = [
    "BitConv1d",
    "BitConv2d",
    "BitLinearRMS",
    "CANONICAL_UP_MODES",
    "RMSNorm",
    "ROOT",
    "TriConv1d",
    "TriConv2d",
    "TriLinear",
    "UNIV_NET_DIR",
    "assert_pure_up",
    "bake_trinary",
    "bootstrap_paths",
    "make_up",
    "module_sha256",
    "pack_trinary_state",
    "rans_pack",
    "rans_unpack",
    "safe_quadrant_pool",
    "unbake_trinary",
    "unpack_trinary_state",
]
