"""Cortical Column Blocks, Composable `UniversalRegion`, and Dynamic Conflict Cascades.

Consolidates the Pareto-frontier Pure Universal Perceptron column architectures:
  1. `ConvColumnStack`         — Spatial / Vision column stack (`13.6x` smaller than Float32 CNN)
  2. `GroupedArrayBlock`       — Multi-sense `G=4..16` grouped perceptron array (`39-80x` faster than Active Bio)
  3. `DelaySlotLatchBlock`     — Clocked delay-slot + zero-decay step macro latch (`100%` `t-2` working memory)
  4. `UniversalRegion`         — Standardized L4 -> L5 `TrinaryMarginHead` + L2/3 Peer + L6 Replay + L1 Heal
  5. `PatternTriggeredCascade` — Conditional Fast -> Deep cortical wake (`70-93%` deep ops skipped)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import (
    TriLinear,
    assert_pure_up,
    bake_trinary,
    bootstrap_paths,
    module_sha256,
    safe_quadrant_pool,
    unbake_trinary,
)

bootstrap_paths()
import modules as M  # noqa: E402

TrinaryMarginHead = M.TrinaryMarginHead
TrinaryPeerMonitor = M.TrinaryPeerMonitor
TrinaryReplay = M.TrinaryReplay
l1_surprise_fuse = M.l1_surprise_fuse
PhotoV1Stem64 = M.PhotoV1Stem64
BalancedPhotoExperts = M.BalancedExpertColumnRegion


class ConvColumnStack(nn.Module):
    """Residual Pure-UP 2D Conv Column Stack -> quadrant-pooled hub vector `(B, d_hub)`."""

    bio = False

    def __init__(
        self,
        c_in: int = 3,
        channels: Sequence[int] = (32, 64, 96),
        d_hub: int = 128,
        pool_stages: Optional[Sequence[bool]] = None,
    ) -> None:
        super().__init__()
        self.c_in = c_in
        self.channels = tuple(channels)
        self.d_hub = d_hub
        if pool_stages is None:
            pool_stages = tuple(i < len(channels) - 1 for i in range(len(channels)))
        stages = []
        prev_c = c_in
        for c_out, do_pool in zip(self.channels, pool_stages):
            stages.append(M.ConvColumnUP(prev_c, c_out, pool=bool(do_pool), trinary=True))
            prev_c = c_out
        self.stages = nn.ModuleList(stages)
        self.hub_fc = TriLinear(prev_c * 4, d_hub, bias=True, trinary=True)
        self.hub_bn = nn.BatchNorm1d(d_hub)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for st in self.stages:
            h = st(h)
        q = safe_quadrant_pool(h).reshape(len(h), -1)
        return F.relu(self.hub_bn(self.hub_fc(q)))


class GroupedArrayBlock(nn.Module):
    """Stacked Grouped Universal Perceptron Array (`G=4..16`, 0 recurrence, 0 bio)."""

    bio = False

    def __init__(
        self,
        d_in: int,
        d_hub: int = 128,
        n_groups: int = 4,
        group_width: int = 32,
        n_stacks: int = 2,
        mix: str = "shuffle",
    ) -> None:
        super().__init__()
        assert n_groups >= 1 and n_stacks >= 1
        self.d_in = d_in
        self.d_hub = d_hub
        self.n_groups = n_groups
        self.group_width = group_width
        self.pad_in = (n_groups - (d_in % n_groups)) % n_groups
        self.d_per_group = (d_in + self.pad_in) // n_groups

        layers = [
            M.GroupedPerceptronLayer(
                n_groups, self.d_per_group, group_width, act="relu", mix=mix, residual=False
            )
        ]
        for s in range(1, n_stacks):
            layers.append(
                M.GroupedPerceptronLayer(
                    n_groups,
                    group_width,
                    group_width,
                    act="relu",
                    mix=(mix if s < n_stacks - 1 else "none"),
                    residual=True,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.hub_fc = TriLinear(n_groups * group_width, d_hub, bias=True, trinary=True)
        self.hub_bn = nn.BatchNorm1d(d_hub)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.reshape(len(x), -1)
        if self.pad_in > 0:
            x = F.pad(x, (0, self.pad_in))
        h = x.view(len(x), self.n_groups, self.d_per_group)
        for layer in self.layers:
            h = layer(h)
        flat = h.reshape(len(x), -1)
        return F.relu(self.hub_bn(self.hub_fc(flat)))


class DelaySlotLatchBlock(nn.Module):
    """Clocked Delay-Slot Grouped UP + Pure-UP Step Macro Latch (`0` RNN, `0` Bio, `0` decay)."""

    bio = False

    def __init__(
        self,
        d_in: int,
        d_hub: int = 64,
        taps: int = 4,
        group_width: int = 24,
        n_latch_channels: int = 0,
        return_last: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hub = d_hub
        self.taps = taps
        self.n_latch_channels = n_latch_channels
        self.return_last = return_last

        d_tap_in = d_in + n_latch_channels
        self.g1 = M.GroupedPerceptronLayer(taps, d_tap_in, group_width, act="relu", mix="shuffle", residual=False)
        self.g2 = M.GroupedPerceptronLayer(taps, group_width, group_width, act="relu", mix="none", residual=True)
        self.hub_fc = TriLinear(taps * group_width + n_latch_channels, d_hub, bias=True, trinary=True)
        self.hub_bn = nn.BatchNorm1d(d_hub)

    def _run_macro_latch(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        cue = x_seq[:, :, : self.n_latch_channels]
        latch = torch.zeros(B, self.n_latch_channels, device=x_seq.device, dtype=x_seq.dtype)
        out = []
        for t in range(T):
            latch = ((latch + cue[:, t]) > 0.5).to(x_seq.dtype)
            out.append(latch)
        return torch.stack(out, dim=1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        xp = F.pad(x_seq, (0, 0, self.taps - 1, 0))
        taps_t = torch.stack(
            [xp[:, self.taps - 1 - k : self.taps - 1 - k + T, :] for k in range(self.taps)], dim=2
        )
        latch = None
        if self.n_latch_channels > 0:
            latch = self._run_macro_latch(x_seq)
            taps_t = torch.cat([taps_t, latch.unsqueeze(2).expand(B, T, self.taps, self.n_latch_channels)], dim=-1)
        BT = B * T
        h = self.g2(self.g1(taps_t.reshape(BT, self.taps, -1))).reshape(BT, -1)
        if latch is not None:
            h = torch.cat([h, latch.reshape(BT, self.n_latch_channels)], dim=-1)
        zh = F.relu(self.hub_bn(self.hub_fc(h))).view(B, T, self.d_hub)
        return zh[:, -1, :] if self.return_last else zh


class UniversalRegion(nn.Module):
    """Standardized Pure-UP Cortical Region wrapping any frontier backbone (`L4 + L5 + L2/3 + L6 + L1`)."""

    bio = False

    def __init__(
        self,
        backbone: nn.Module,
        d_hub: int,
        d_replay: int,
        n_cls: int,
        n_peer_blocks: int = 1,
        trinary_head: bool = True,
        sigmoid_l6: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.d_hub = d_hub
        self.d_replay = d_replay
        self.n_cls = n_cls

        self.l23 = TrinaryPeerMonitor(d_hub, blocks=n_peer_blocks, per_row=True, normalize=True)
        self.l23_heal = TrinaryPeerMonitor(d_hub, blocks=n_peer_blocks, per_row=True, normalize=False)
        self.l6 = TrinaryReplay(d_hub, d_replay, sigmoid_out=sigmoid_l6, per_row=True, normalize_in=True)
        self.l5 = TrinaryMarginHead(d_hub, n_cls, trinary_w=trinary_head)

    def _replay_target(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            t = x[:, -1, :]
        else:
            t = x.reshape(len(x), -1)
        if t.shape[1] == self.d_replay:
            return t
        if t.shape[1] > self.d_replay:
            if t.shape[1] % self.d_replay == 0:
                return F.adaptive_avg_pool1d(t.unsqueeze(1), self.d_replay).squeeze(1)
            return F.interpolate(t.unsqueeze(1), size=self.d_replay, mode="linear", align_corners=False).squeeze(1)
        return F.pad(t, (0, self.d_replay - t.shape[1]))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        if isinstance(z, tuple):
            z = z[0]
        if z.dim() == 3:
            z = z[:, -1, :]
        return z

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.l5(z), z

    def margin_loss(
        self, scores_or_x: torch.Tensor, y: torch.Tensor, neg_weight: float = 2.5, is_scores: bool = True
    ) -> torch.Tensor:
        scores = scores_or_x if is_scores else self(scores_or_x)[0]
        oh = F.one_hot(y, self.n_cls).float()
        pos = (torch.relu(1.0 - scores) ** 2) * oh
        neg = (torch.relu(1.0 + scores) ** 2) * (1.0 - oh)
        return pos.sum(1).mean() + neg_weight * (neg.sum(1) / max(self.n_cls - 1, 1)).mean()

    def fit_monitors(self, X_tr: torch.Tensor, epochs: int = 15) -> "UniversalRegion":
        self.eval()
        with torch.no_grad():
            Z = self.encode(X_tr)
            X_ref = self._replay_target(X_tr)
        self.l23.fit_unsupervised(Z, epochs=epochs, lr=5e-4)
        self.l23_heal.fit_unsupervised(Z, epochs=epochs, lr=1e-3)
        self.l6.fit_unsupervised(Z, X_ref, epochs=epochs)
        self.eval()
        return self

    @torch.no_grad()
    def l1_surprise(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.encode(x) if z is None else z
        x_ref = self._replay_target(x)
        return self.l23.surprise(z) + self.l6.surprise(x_ref, z)

    @torch.no_grad()
    def heal_then_verify(
        self,
        x: torch.Tensor,
        alpha_lat: float = 0.5,
        surprise_thr: float = 2.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        s_pre = self.l1_surprise(x, z)
        needs_heal = s_pre > surprise_thr
        z_final = z.clone()
        if bool(needs_heal.any()):
            z_pred = self.l23_heal(z[needs_heal]).clamp(min=0.0)
            z_final[needs_heal] = (1.0 - alpha_lat) * z[needs_heal] + alpha_lat * z_pred
        s_post = self.l1_surprise(x, z_final)
        return self.l5(z_final), s_post, z_final

    def bake(self) -> "UniversalRegion":
        self.eval()
        for ch in self.children():
            bake_trinary(ch)
        return self

    def unbake(self) -> "UniversalRegion":
        for ch in self.children():
            unbake_trinary(ch)
        return self

    def sha256(self) -> str:
        return module_sha256(self)

    def verify_pure_up(self) -> Dict[str, float]:
        return assert_pure_up(self)


class PatternTriggeredCascade(nn.Module):
    """Conditional Fast -> Deep cortical cascade gated by assembly conflict & L1 surprise."""

    bio = False

    def __init__(
        self,
        fast_region: nn.Module,
        deep_region: nn.Module,
        conflict_margin: float = 0.50,
        conf_floor: float = 0.25,
        surprise_thr: Optional[float] = 2.5,
    ) -> None:
        super().__init__()
        self.fast_region = fast_region
        self.deep_region = deep_region
        self.conflict_margin = conflict_margin
        self.conf_floor = conf_floor
        self.surprise_thr = surprise_thr

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        fast_out = self.fast_region(x)
        scores = fast_out[0].clone() if isinstance(fast_out, tuple) else fast_out.clone()

        top2 = scores.topk(min(2, scores.shape[1]), dim=1).values
        margin = (top2[:, 0] - top2[:, 1]) if top2.shape[1] > 1 else top2[:, 0]
        wake_mask = (margin < self.conflict_margin) | (top2[:, 0] < self.conf_floor)

        if self.surprise_thr is not None and hasattr(self.fast_region, "l1_surprise"):
            l1 = self.fast_region.l1_surprise(x)
            if isinstance(l1, tuple):
                l1 = l1[0]
            wake_mask = wake_mask | (l1 > self.surprise_thr)

        n_wake = int(wake_mask.sum().item())
        if n_wake > 0:
            deep_out = self.deep_region(x[wake_mask])
            deep_scores = deep_out[0] if isinstance(deep_out, tuple) else deep_out
            scores[wake_mask] = deep_scores

        wake_rate = n_wake / max(len(x), 1)
        return scores, {
            "n_total": int(len(x)),
            "n_woken": n_wake,
            "wake_rate": round(wake_rate, 4),
            "skipped_pct": round(100.0 * (1.0 - wake_rate), 2),
        }


__all__ = [
    "BalancedPhotoExperts",
    "ConvColumnStack",
    "DelaySlotLatchBlock",
    "GroupedArrayBlock",
    "PatternTriggeredCascade",
    "PhotoV1Stem64",
    "TrinaryMarginHead",
    "TrinaryPeerMonitor",
    "TrinaryReplay",
    "UniversalRegion",
    "l1_surprise_fuse",
]
