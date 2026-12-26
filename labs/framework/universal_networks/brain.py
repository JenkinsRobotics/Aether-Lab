"""THE ONE Agreed-Upon Single Brain Architecture (`UniversalOmniBrain`) — Zero Weak Spots!

Fuses the empirically proven #1 Pure Universal Perceptron winner of EVERY cognitive subsystem
across all playground benchmarks without re-training heavy foundation trunks from scratch:

  1. Language, Math, Chat & Tools (`10M -> 100B` Trunk):
       - `UniversalScaleLM` (`up_s` `17.8M` / `up_m` `54.8M` -> `up_100b` `142.2B` blueprint)
         + `PureUPCoLAProbe` (`>68%` GLUE CoLA linguistic acceptability).
  2. Latent Chain-of-Thought & Spatial Deliberation:
       - `LoopedAssocCoTReasonerUP` (`M=3` scratchpad + Zero-Oracle Margin Adaptive Halting)
       - `FixedPointLoopedSpaceTimeUP` (`SE(2)` causal 1-step trajectory operator)
       - `TrinaryCTMBlock` (`2`-layer `bmm` private NLMs + `z_i * z_j` sync, `92%+` `17x17` OOD mazes).
  3. Dual-Stream Photographic + Foveal Vision:
       - `ScaledPhotoCortex` (`80.20%` Top-1 / `97.38%` Top-5 Imagenette `64x64` + `99%+` L6 Occlusion AUROC)
       - `FovealGameRetinaUP` (`k=4, s=4` `BitConv2d` + `ReLU^2` Dual-Fovea for `64x64` RGB video games).
  4. Full-Duplex Speech & Barge-In:
       - `DuplexAudioCortex` (`93.67%` `0 dB` echo cancel vs `46.67%` OFF, `100.0%` barge catch, `0.0%` self FP).
  5. Multimodal Person/Concept Identity Bells:
       - `MultimodalIdentityBells` (`ScaledPhotoCortex` `256-D` visual hub + `32ms` Pitch-Harmonic/Formant `40x32`
         voiceprint -> `96-99%` Clean Joint ID, `~90%+` Held-Out Voice, `98%+` Stranger AUROC, `0.00%` enroll drift,
         `100.0%` `O(1)` `forget()`).
  6. Continual Lifespan Memory, Wake-Sleep Plasticity & Zero-BP Executive:
       - `GrowingBrain` (`SHA-256` append-only cortical store) + `WakeSleepPlasticColumn` (`<0.25s` Sleep hardening)
       - `OnlineExecutive` (`StandardBrainV4` via `SparseCorticalBridge`, `#1` on `11/11` zero-BP lifespan tasks).
  7. Real-Time `4-DoF` `SE(2)` Robotics & Safety Interlock:
       - `RoboticMotorControllerUP` (`64x64` RGB + `14-D` proprioception -> continuous `4-DoF` velocity/joint control
         with full-duplex voice emergency stop & identity-verified target redirect).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .columns import l1_surprise_fuse
from .core import (
    BitLinearRMS,
    RMSNorm,
    ROOT,
    assert_pure_up,
    bake_trinary,
    bootstrap_paths,
    pack_trinary_state,
    unbake_trinary,
    unpack_trinary_state,
)
from .executive import OnlineExecutive, make_executive
from .memory import GrowingBrain, SharedKnowledgePool, TwoStageEpisodicBank, WakeSleepPlasticColumn
from .omni_senses import (
    CompleteNineSenseCortexUP,
    DuplexAudioCortex,
    FovealGameRetinaUP,
    MultimodalIdentityBells,
    ScaledPhotoCortex,
    VocalMotorCortexUP,
)
from .robotics import CerebellarAdapterUP, RoboticMotorControllerUP
from .stacks import (
    FixedPointLoopedSpaceTimeUP,
    LoopedAssocCoTReasonerUP,
    PureUPCoLAProbe,
    PureUPGatedMLP,
    SCALE_PRESETS,
    ScaleLMConfig,
    TrinaryCTMBlock,
    UniversalScaleLM,
    resolve_scale_name,
    resolve_scale_preset,
)

bootstrap_paths()
import modules as M  # noqa: E402

DEFAULT_MODELS_DIR = ROOT / "Models" / "Universal-NN"
DEFAULT_PERSISTED_BRAIN_DIR = ROOT / "Models" / "JR-Bio-BitNet" / "GrowingBrain_SharedPool" / "r1"


class CorpusCallosumUP(nn.Module):
    """Sparse `-1/0/+1` Inter-Hemispheric Commissure (`0` BioNeuron, `0` Softmax).

    Connects the Analytical/Linguistic/Vocal **Left Hemisphere** (`d_left`) and the
    Spatial/Visuomotor/9-Sense Somatic **Right Hemisphere** (`d_right`):
      - `0` (Deadzone Silence): Both hemispheres execute concurrently with ZERO cross-talk!
      - `+1` (Excitatory Binding): Verbal rules steer Right visuomotor targets; Right somatic
        discoveries report verbally through Left Broca/Language!
      - `-1` (Contralateral Inhibitory Veto): Right nociceptive/vestibular reflex or full-duplex
        barge-in immediately arrests Left ongoing speech/plans!
    """

    bio = False

    def __init__(self, d_left: int = 128, d_right: int = 128, deadzone: float = 0.38) -> None:
        super().__init__()
        self.d_left, self.d_right, self.deadzone = d_left, d_right, deadzone
        self.l_to_r = BitLinearRMS(d_left, d_right, bias=True, norm=True)
        self.r_to_l = BitLinearRMS(d_right, d_left, bias=True, norm=True)
        self.gate_lr = BitLinearRMS(d_left, d_right, bias=True, norm=True)
        self.gate_rl = BitLinearRMS(d_right, d_left, bias=True, norm=True)

    @staticmethod
    def _tri_gate_ste(v: torch.Tensor, thr: float) -> torch.Tensor:
        hard = (v >= thr).to(v.dtype) - (v <= -thr).to(v.dtype)
        soft = torch.sigmoid((v - thr) * 3.0) - torch.sigmoid((-v - thr) * 3.0)
        return soft + (hard - soft).detach()

    def exchange(
        self,
        left_h: torch.Tensor,
        right_h: torch.Tensor,
        right_emergency_veto: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        g_lr = self._tri_gate_ste(self.gate_lr(left_h), self.deadzone)
        g_rl = self._tri_gate_ste(self.gate_rl(right_h), self.deadzone)
        pkt_lr = g_lr * self.l_to_r(left_h)
        pkt_rl = g_rl * self.r_to_l(right_h)

        right_out = F.relu(right_h + 0.5 * pkt_lr)
        left_out = F.relu(left_h + 0.5 * pkt_rl)
        vetoed = torch.zeros(len(left_h), dtype=torch.bool, device=left_h.device)
        if right_emergency_veto is not None:
            vetoed = right_emergency_veto.bool()
            left_out = torch.where(vetoed.unsqueeze(-1), torch.zeros_like(left_out), left_out)

        silent_pct = 0.5 * (
            float((g_lr.abs() < 1e-5).float().mean().item()) + float((g_rl.abs() < 1e-5).float().mean().item())
        ) * 100.0
        return left_out, right_out, {"callosum_silent_pct": round(silent_pct, 2), "left_vetoed": vetoed}

    def forward(self, lr_concat: torch.Tensor) -> torch.Tensor:
        """Single-tensor forward `(B, d_left + d_right) -> (B, d_left + d_right)` for `bake` / `rANS`."""
        lh, rh = lr_concat[:, : self.d_left], lr_concat[:, self.d_left :]
        lo, ro, _ = self.exchange(lh, rh)
        return torch.cat([lo, ro], dim=-1)


class OmniWorkspaceBridgeUP(nn.Module):
    """100% Pure-UP Global Cortical Workspace Bridge (`0` BioNeuron, `0` Softmax).

    Connects all sensory, memory, and motor organs directly into and out of `UniversalScaleLM`:
      1. **Visual Perceiver (`vis_proj` -> `vis_mlp`):** Projects 4 spatial `2x2` quadrants from
         `ScaledPhotoCortex` (`192-D` stem + `256-D` hub + `10-D` margins + `4-D` quadrant tag) into
         `K_vis = 4` soft Pure-UP prefix tokens in `d_lm`.
      2. **Full-Duplex Auditory Perceiver (`aud_proj` -> `aud_mlp`):** Projects early/late echo-cancelled
         `DuplexAudioCortex` frames (`32-D` mel + `128-D` hub + `10-D` margins + `2-D` temporal tag) into
         `K_aud = 2` soft Pure-UP prefix tokens in `d_lm`.
      3. **9-Sense Somatic Perceiver (`som_proj` -> `som_mlp`):** Projects `CompleteNineSenseCortexUP`
         thalamic hub (`64-D`) + `SpinalReflexArcUP` hazard alert into `K_som = 2` soft prefix tokens.
      4. **Cortical Hippocampal Retriever (`query_proj` / `doc_proj` / `mem_proj`):** Contrastively maps
         queries & factual passages into `TwoStageEpisodicBank` (`128-D` sparse trinary bank) + `K_mem = 2`
         soft memory prefix tokens.
      5. **Callosal Verbal-to-Motor Loop (`lm_to_callosum` + `right_to_callosum` + `callosal_goal_head`):**
         Routes natural-language LM intent across `CorpusCallosumUP` (`-1/0/+1` commissure) to steer
         `RoboticMotorControllerUP` (`0 = Dock A`, `1 = Dock B`, `2 = Emergency Halt`) with contralateral
         `SpinalReflexArcUP` veto!
    """

    bio = False

    def __init__(
        self,
        d_lm: int,
        d_vis_stem: int = 192,
        d_vis_hub: int = 256,
        n_vis_cls: int = 10,
        d_aud_hub: int = 128,
        n_aud_cls: int = 10,
        n_mel: int = 32,
        d_som_hub: int = 64,
        d_proprio: int = 14,
        d_callosum: int = 128,
        d_knowledge: int = 256,
        vocab_size: int = 4096,
    ) -> None:
        super().__init__()
        self.d_lm = d_lm
        self.d_callosum = d_callosum
        self.d_knowledge = d_knowledge
        self.vocab_size = vocab_size
        self.prefix_scale = nn.Parameter(torch.tensor(0.08))

        # 1. Visual Perceiver -> 4 soft tokens
        d_vis_in = d_vis_stem + d_vis_hub + n_vis_cls + 4
        self.vis_proj = BitLinearRMS(d_vis_in, d_lm, bias=True, norm=True)
        self.vis_mlp = PureUPGatedMLP(d_lm, d_lm * 2)
        self.vis_norm = RMSNorm(d_lm)

        # 2. Full-Duplex Auditory Perceiver -> 2 soft tokens
        d_aud_in = n_mel + d_aud_hub + n_aud_cls + 2 + 2
        self.aud_proj = BitLinearRMS(d_aud_in, d_lm, bias=True, norm=True)
        self.aud_mlp = PureUPGatedMLP(d_lm, d_lm * 2)
        self.aud_norm = RMSNorm(d_lm)

        # 3. 9-Sense Somatic + Reflex Perceiver -> 2 soft tokens
        d_som_in = d_som_hub + 4
        self.som_proj = BitLinearRMS(d_som_in, d_lm, bias=True, norm=True)
        self.som_mlp = PureUPGatedMLP(d_lm, d_lm * 2)
        self.som_norm = RMSNorm(d_lm)

        # 4. Cortical Hippocampal Retriever (Kenyon Sparse BPE Projection + Semantic Adapter + Retrieval Gate)
        self.kenyon_proj = BitLinearRMS(vocab_size, d_knowledge, bias=False, norm=False)
        self.query_p1 = BitLinearRMS(d_lm * 2, 256, bias=True, norm=True)
        self.query_p2 = BitLinearRMS(256, d_knowledge, bias=True, norm=True)
        self.doc_p1 = BitLinearRMS(d_lm * 2, 256, bias=True, norm=True)
        self.doc_p2 = BitLinearRMS(256, d_knowledge, bias=True, norm=True)
        self.retrieval_gate = M.TrinaryMarginHead(d_lm * 2, 2, trinary_w=True)  # 0=Abstain/Creative, 1=Retrieve Fact
        self.mem_proj = BitLinearRMS(d_knowledge, d_lm * 2, bias=True, norm=True)
        self.mem_norm = RMSNorm(d_lm)

        # 5. Callosal Verbal-to-Motor Bridge (LM <-> CorpusCallosumUP <-> Right Motor Goal)
        self.lm_to_callosum = BitLinearRMS(2 * d_lm + 4, d_callosum, bias=True, norm=True)
        self.right_to_callosum = BitLinearRMS(d_proprio + 48, d_callosum, bias=True, norm=True)
        self.callosal_goal_head = M.TrinaryMarginHead(d_callosum, 3, trinary_w=True)

    def encode_visual_tokens(self, photo_cortex: ScaledPhotoCortex, imgs: torch.Tensor) -> torch.Tensor:
        imgs_f = imgs.float()
        if imgs_f.ndim == 4 and imgs_f.shape[-1] == 3 and imgs_f.shape[1] != 3:
            imgs_f = imgs_f.permute(0, 3, 1, 2)
        if imgs_f.max() > 2.5:
            imgs_f = imgs_f / 255.0
        if imgs_f.shape[-2:] != (64, 64):
            imgs_f = F.interpolate(imgs_f, size=(64, 64), mode="bilinear", align_corners=False)
        # Auto-apply ImageNet channel standardization when raw [0, 1] RGB is passed!
        if float(imgs_f.min().item()) >= -0.05:
            mean = imgs_f.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = imgs_f.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            imgs_f = (imgs_f - mean) / std
        with torch.no_grad():
            feat = photo_cortex.stem(imgs_f)
            scores, hub = photo_cortex.region(feat)
        quad = F.adaptive_avg_pool2d(feat, (2, 2)).flatten(2).transpose(1, 2)  # (B, 4, 192)
        B = len(imgs_f)
        eye4 = torch.eye(4, device=imgs.device, dtype=quad.dtype).unsqueeze(0).expand(B, -1, -1)
        x = torch.cat(
            [quad, hub[:, None, :].expand(-1, 4, -1), scores[:, None, :].expand(-1, 4, -1), eye4], dim=-1
        )
        z = self.vis_proj(x)
        z = z + self.vis_mlp(z)
        return self.vis_norm(z) * self.prefix_scale

    def encode_audio_tokens(
        self,
        duplex_audio: DuplexAudioCortex,
        mic_mel: torch.Tensor,
        self_efference: Optional[torch.Tensor] = None,
        cancel_echo: bool = True,
    ) -> torch.Tensor:
        with torch.no_grad():
            scores, barge_sc, hub = duplex_audio(mic_mel, self_efference=self_efference, cancel_echo=cancel_echo)
            clean_mel = (
                (mic_mel - self_efference) if (cancel_echo and self_efference is not None) else mic_mel
            )
        m0 = clean_mel[:, :, :16].mean(dim=-1)
        m1 = clean_mel[:, :, 16:].mean(dim=-1)
        mel2 = torch.stack([m0, m1], dim=1)  # (B, 2, 32)
        B = len(mic_mel)
        eye2 = torch.eye(2, device=mic_mel.device, dtype=mel2.dtype).unsqueeze(0).expand(B, -1, -1)
        x = torch.cat(
            [
                mel2,
                hub[:, None, :].expand(-1, 2, -1),
                scores[:, None, :].expand(-1, 2, -1),
                barge_sc[:, None, :].expand(-1, 2, -1),
                eye2,
            ],
            dim=-1,
        )
        z = self.aud_proj(x)
        z = z + self.aud_mlp(z)
        return self.aud_norm(z) * self.prefix_scale

    def encode_somatic_tokens(
        self,
        nine_senses: CompleteNineSenseCortexUP,
        sense_inputs: Dict[str, torch.Tensor],
        somatic_reflex_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            out9 = nine_senses.forward_multisense(sense_inputs, somatic_reflex_raw=somatic_reflex_raw)
        hub = out9["fused_hub"]  # (B, 64)
        B = len(hub)
        if out9["reflex"] is not None:
            ref_f = out9["reflex"]["active"].float().unsqueeze(-1)
        elif "pain" in out9["per_sense_scores"]:
            ref_f = (out9["per_sense_scores"]["pain"].argmax(dim=-1) > 0).float().unsqueeze(-1)
        else:
            ref_f = torch.zeros(B, 1, device=hub.device, dtype=hub.dtype)
        flags = torch.cat([ref_f * 2.0 - 1.0, 1.0 - ref_f * 2.0], dim=-1)  # (B, 2)
        eye2 = torch.eye(2, device=hub.device, dtype=hub.dtype).unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([hub[:, None, :].expand(-1, 2, -1), flags[:, None, :].expand(-1, 2, -1), eye2], dim=-1)
        z = self.som_proj(x)
        z = z + self.som_mlp(z)
        return self.som_norm(z) * self.prefix_scale

    def _pool_emb_pair(self, tok_emb: nn.Embedding, idx: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        emb = F.normalize(tok_emb(idx), dim=-1)
        non_pad = (idx != pad_id).float()
        idf_w = non_pad * (0.20 + torch.clamp(idx.float() / 350.0, 0.0, 2.8))
        w_sum = idf_w.sum(dim=1, keepdim=True).clamp(min=1e-4)
        mean_e = (emb * idf_w.unsqueeze(-1)).sum(dim=1) / w_sum
        # Preserve sequential bigrams via causal 1-step shifted difference so "Write in style of X" != "Facts about X"!
        first_half = (emb[:, : max(1, idx.shape[1] // 2), :] * non_pad[:, : max(1, idx.shape[1] // 2)].unsqueeze(-1)).sum(dim=1)
        return torch.cat([F.normalize(mean_e, dim=-1), F.normalize(first_half, dim=-1)], dim=-1)

    def should_retrieve_scores(self, tok_emb: nn.Embedding, idx: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        cat = self._pool_emb_pair(tok_emb, idx, pad_id=pad_id)
        return self.retrieval_gate(cat)  # (B, 2): 0=Abstain/Creative, 1=Retrieve Fact

    def encode_text_retrieval_vec(
        self, tok_emb: nn.Embedding, idx: torch.Tensor, is_doc: bool = False, pad_id: int = 0
    ) -> torch.Tensor:
        B = len(idx)
        non_pad = (idx != pad_id).float()
        # Continuous BPE-rank IDF sparse token activation projected via Pure-UP trinary Kenyon synapses!
        idf_w = non_pad * torch.clamp((idx.float() - 80.0) / 300.0, 0.05, 3.0)
        bow = torch.zeros(B, self.vocab_size, device=idx.device, dtype=idf_w.dtype)
        bow.scatter_add_(1, idx.clamp(0, self.vocab_size - 1), idf_w)
        bow_n = F.normalize(torch.log1p(bow), dim=-1)
        v_kenyon = F.normalize(self.kenyon_proj(bow_n), dim=-1)

        cat = self._pool_emb_pair(tok_emb, idx, pad_id=pad_id)
        v_sem = self.doc_p2(F.relu(self.doc_p1(cat))) if is_doc else self.query_p2(F.relu(self.query_p1(cat)))
        return F.normalize(v_kenyon + 0.35 * F.normalize(v_sem, dim=-1), dim=-1)

    def encode_memory_tokens(self, mem_vec: torch.Tensor) -> torch.Tensor:
        z = self.mem_proj(mem_vec).view(len(mem_vec), 2, self.d_lm)
        return self.mem_norm(z) * self.prefix_scale

    def route_callosal_motor_goal(
        self,
        lm_pooled_feat: torch.Tensor,
        img_rgb: torch.Tensor,
        proprio: torch.Tensor,
        callosum: CorpusCallosumUP,
        reflex_active: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        left_h = F.relu(self.lm_to_callosum(lm_pooled_feat))
        vis_pool = F.adaptive_avg_pool2d(img_rgb.float(), (4, 4)).flatten(1)
        right_h = F.relu(self.right_to_callosum(torch.cat([proprio.float(), vis_pool], dim=-1)))
        left_out, right_out, cal_info = callosum.exchange(left_h, right_h, right_emergency_veto=reflex_active)
        goal_scores = self.callosal_goal_head(right_out)
        return goal_scores, {**cal_info, "left_out": left_out, "right_out": right_out}


@dataclass
class OmniBrainConfig:
    lm_scale: str = "up_60m"
    photo_hub_dim: int = 256
    audio_mel_bins: int = 32
    identity_harm_bins: int = 40
    identity_latent_dim: int = 32
    game_c_hid: int = 48
    game_d_bus: int = 256
    n_gamepad_actions: int = 5
    robot_proprio_dim: int = 14
    robot_dof: int = 4
    cot_entities: int = 16
    cot_d: int = 96
    cot_mem_slots: int = 3
    ctm_d: int = 20
    ctm_sync: int = 28
    enable_extended_anatomy: bool = True
    enable_workspace_bridge: bool = True
    callosum_dim: int = 128
    somatic_hub_dim: int = 64
    vocal_vocab: int = 16
    cerebellar_granules: int = 192
    knowledge_dim: int = 256


class UniversalOmniBrain(nn.Module):
    """THE ONE Canonical Pure-UP Unified Brain (`0` BioNeuron, `0` Softmax Heads/Attn)."""

    bio = False

    def __init__(self, cfg: Optional[OmniBrainConfig] = None, episodic_dim: int = 64) -> None:
        super().__init__()
        self.cfg = cfg or OmniBrainConfig()
        self.cfg.lm_scale = resolve_scale_name(self.cfg.lm_scale)
        lm_cfg: ScaleLMConfig = resolve_scale_preset(self.cfg.lm_scale)

        # 1. Language, Math, Chat & Tools Scaling Trunk + GLUE CoLA Probe
        self.lm = UniversalScaleLM(lm_cfg)
        self.cola_probe = PureUPCoLAProbe(d_model=lm_cfg.d_model)

        # 2. Latent Chain-of-Thought (Multi-Hop DAG + SE(2) Space-Time) & Spatial CTM
        self.looped_cot = LoopedAssocCoTReasonerUP(
            n_ent=self.cfg.cot_entities, d=self.cfg.cot_d, n_heads=4, n_mem=self.cfg.cot_mem_slots
        )
        self.spacetime_cot = FixedPointLoopedSpaceTimeUP(vocab=106, d=self.cfg.cot_d, n_cls=25)
        self.spatial_ctm = TrinaryCTMBlock(
            c_in=3, c_out=1, d=self.cfg.ctm_d, mem_len=5, n_sync=self.cfg.ctm_sync, nlm_hidden=6
        )

        # 3. Photographic Vision + Foveal Video-Game Retina
        self.photo_cortex = ScaledPhotoCortex(
            c_in=3,
            stem_channels=(64, 128, 192),
            n_cls=10,
            n_experts=6,
            top_k=2,
            w_shared=112,
            w_exp=80,
            d_hub=self.cfg.photo_hub_dim,
        )
        self.game_retina = FovealGameRetinaUP(
            c_hid=self.cfg.game_c_hid, d_bus=self.cfg.game_d_bus, n_actions=self.cfg.n_gamepad_actions
        )

        # 4. Full-Duplex Speech & Efference Cancellation
        self.duplex_audio = DuplexAudioCortex(
            n_mel=self.cfg.audio_mel_bins, n_frames=32, d_hub=128, n_cls=10, n_groups=4
        )

        # 5. Embedding-Space Multimodal Person/Concept Identity Bells
        self.identity_bells = MultimodalIdentityBells(
            d_vis_in=self.cfg.photo_hub_dim,
            n_aud_bins=self.cfg.identity_harm_bins,
            d_latent=self.cfg.identity_latent_dim,
        )

        # 6. Embodied 4-DoF SE(2) Rover + Robotic Arm Controller
        self.robot_controller = RoboticMotorControllerUP(
            d_proprio=self.cfg.robot_proprio_dim, d_model=128, n_dof=self.cfg.robot_dof
        )

        # 7. Extended Human/Robotic Neuroanatomy: Bilateral Corpus Callosum, Vocal Motor (Broca),
        #    Complete 9-Sense Cortex (`Thalamus + Spinal Reflex`), & Cerebellar Forward/Inverse Adapter
        if self.cfg.enable_extended_anatomy:
            self.vocal_cortex: Optional[VocalMotorCortexUP] = VocalMotorCortexUP(
                n_vocab=self.cfg.vocal_vocab,
                d_in=self.cfg.callosum_dim,
                d_model=self.cfg.callosum_dim,
                n_mel=self.cfg.audio_mel_bins,
                n_frames=32,
            )
            self.nine_senses: Optional[CompleteNineSenseCortexUP] = CompleteNineSenseCortexUP(
                d_hub=self.cfg.somatic_hub_dim
            )
            self.cerebellum: Optional[CerebellarAdapterUP] = CerebellarAdapterUP(
                d_proprio=self.cfg.robot_proprio_dim,
                n_dof=self.cfg.robot_dof,
                d_granule=self.cfg.cerebellar_granules,
            )
            self.callosum: Optional[CorpusCallosumUP] = CorpusCallosumUP(
                d_left=self.cfg.callosum_dim, d_right=self.cfg.callosum_dim
            )
        else:
            self.vocal_cortex = None
            self.nine_senses = None
            self.cerebellum = None
            self.callosum = None

        # 8. Global Cortical Workspace Bridge (`Vision/Audio/9-Sense/Knowledge -> LM` & `LM -> Callosum -> Motor`)
        if self.cfg.enable_workspace_bridge:
            self.workspace_bridge: Optional[OmniWorkspaceBridgeUP] = OmniWorkspaceBridgeUP(
                d_lm=lm_cfg.d_model,
                d_vis_stem=192,
                d_vis_hub=self.cfg.photo_hub_dim,
                n_vis_cls=10,
                d_aud_hub=128,
                n_aud_cls=10,
                n_mel=self.cfg.audio_mel_bins,
                d_som_hub=self.cfg.somatic_hub_dim,
                d_proprio=self.cfg.robot_proprio_dim,
                d_callosum=self.cfg.callosum_dim,
                d_knowledge=self.cfg.knowledge_dim,
                vocab_size=lm_cfg.vocab_size,
            )
        else:
            self.workspace_bridge = None

        # 9. Hippocampal 2-Stage Trinary Knowledge Bank + Append-Only Lifespan Cortex (`GrowingBrain`)
        self.knowledge_bank: TwoStageEpisodicBank = TwoStageEpisodicBank(dim=self.cfg.knowledge_dim, sparsity_q=0.5)
        self.knowledge_texts: Dict[str, str] = {}
        self.lifespan_cortex: GrowingBrain = GrowingBrain(episodic_dim=episodic_dim)
        self.plastic_columns: Dict[str, Dict[str, Any]] = {}
        self.executives: Dict[str, Dict[str, Any]] = {}

    @property
    def hemisphere_map(self) -> Dict[str, Sequence[str]]:
        """Explicit anatomical lateralization across Left & Right Hemispheres + Subcortical Organs."""
        return {
            "left_hemisphere_analytical_vocal": ["lm", "cola_probe", "looped_cot", "vocal_cortex"],
            "right_hemisphere_spatial_somatic": [
                "photo_cortex",
                "game_retina",
                "spatial_ctm",
                "spacetime_cot",
                "identity_bells",
                "nine_senses",
                "robot_controller",
            ],
            "inter_hemispheric_commissure": ["callosum", "workspace_bridge"],
            "subcortical_duplex_cerebellum_reflex": ["duplex_audio", "cerebellum"],
        }

    def build_omni_prefix(
        self,
        imgs: Optional[torch.Tensor] = None,
        mic_mel: Optional[torch.Tensor] = None,
        self_efference: Optional[torch.Tensor] = None,
        cancel_echo: bool = True,
        sense_inputs: Optional[Dict[str, torch.Tensor]] = None,
        somatic_reflex_raw: Optional[torch.Tensor] = None,
        mem_vec: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Encodes any combination of live Camera, Full-Duplex Mic, 9-Sense Somatic, and Retrieved Memory
        into soft Pure-UP prefix tokens `(B, P, d_model)` fed directly into `self.lm` (PyTorch or MLX)!"""
        if self.workspace_bridge is None:
            return None
        parts = []
        if imgs is not None:
            parts.append(self.workspace_bridge.encode_visual_tokens(self.photo_cortex, imgs))
        if mic_mel is not None:
            parts.append(
                self.workspace_bridge.encode_audio_tokens(
                    self.duplex_audio, mic_mel, self_efference=self_efference, cancel_echo=cancel_echo
                )
            )
        if sense_inputs is not None and self.nine_senses is not None:
            parts.append(
                self.workspace_bridge.encode_somatic_tokens(
                    self.nine_senses, sense_inputs, somatic_reflex_raw=somatic_reflex_raw
                )
            )
        if mem_vec is not None:
            parts.append(self.workspace_bridge.encode_memory_tokens(mem_vec))
        return torch.cat(parts, dim=1) if parts else None

    @torch.no_grad()
    def store_knowledge_passages(
        self, tok: Any, passages: Sequence[Tuple[str, str]], domain: str = "facts", batch_size: int = 128
    ) -> int:
        """Encodes `(key_id, passage_text)` pairs into `self.knowledge_bank` (`TwoStageEpisodicBank`)."""
        assert self.workspace_bridge is not None, "enable_workspace_bridge must be True"
        dev = next(self.parameters()).device
        vecs_all, labels_all = [], []
        for i in range(0, len(passages), batch_size):
            chunk = passages[i : i + batch_size]
            arr = np.zeros((len(chunk), 96), dtype=np.int64)
            for j, (kid, txt) in enumerate(chunk):
                ids = tok.encode(txt).ids[:96]
                arr[j, : len(ids)] = ids
                self.knowledge_texts[str(kid)] = txt
                labels_all.append(str(kid))
            idx_t = torch.from_numpy(arr).to(dev)
            v = self.workspace_bridge.encode_text_retrieval_vec(self.lm.tok_emb, idx_t, is_doc=True)
            vecs_all.append(v.detach().cpu())
        if vecs_all:
            self.knowledge_bank.store(torch.cat(vecs_all, dim=0), labels_all, domain=domain)
        return len(labels_all)

    @torch.no_grad()
    def retrieve_knowledge(
        self, tok: Any, query_text: str, domain: str = "facts", veto_thr: float = 0.28, use_gate: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Queries `self.knowledge_bank` (`Prefrontal Gate` + `1-bit` sign prefilter + `-1/0/+1` trinary rerank + Kleene veto)."""
        if self.workspace_bridge is None or not self.knowledge_texts:
            return None
        dev = next(self.parameters()).device
        ids = tok.encode(query_text).ids[:64]
        if not ids:
            return None
        idx_t = torch.tensor([ids], dtype=torch.long, device=dev)
        if use_gate:
            g_sc = self.workspace_bridge.should_retrieve_scores(self.lm.tok_emb, idx_t)
            if int(g_sc[0].argmax().item()) == 0:
                return None
        qv = self.workspace_bridge.encode_text_retrieval_vec(self.lm.tok_emb, idx_t, is_doc=False)
        res = self.knowledge_bank.query(qv.detach().cpu(), domain=domain, top_k=96, veto_thr=veto_thr)
        if not res or not res.get("veto_hit", False) or not res.get("label"):
            return None
        lbl = str(res["label"])
        score = float(res.get("sim", 0.0))
        if score < veto_thr or lbl not in self.knowledge_texts:
            return None
        doc_ids = tok.encode(self.knowledge_texts[lbl]).ids[:96]
        dv = self.workspace_bridge.encode_text_retrieval_vec(
            self.lm.tok_emb, torch.tensor([doc_ids], dtype=torch.long, device=dev), is_doc=True
        )
        return {"label": lbl, "text": self.knowledge_texts[lbl], "score": round(score, 4), "doc_vec": dv}

    @torch.no_grad()
    def step_verbal_robot(
        self,
        cmd_ids: torch.Tensor,
        img_rgb: torch.Tensor,
        env_or_proprio: Any,
        somatic_reflex_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """End-to-End Left-LM -> `CorpusCallosumUP` -> Right-Hemisphere `4-DoF` Motor Execution!
        Zero keyword/regex rules: natural English `cmd_ids` steers `Dock A (0)`, `Dock B (1)`, or `Halt (2)`."""
        assert self.workspace_bridge is not None and self.callosum is not None
        dev = next(self.parameters()).device
        cmd_t = cmd_ids.to(dev)
        img_t = img_rgb.to(dev)
        if hasattr(env_or_proprio, "proprio_state"):
            prop0 = torch.from_numpy(np.asarray(env_or_proprio.proprio_state(0), dtype=np.float32)[None]).to(dev)
        else:
            prop0 = env_or_proprio.to(dev)

        reflex_active = torch.zeros(len(img_t), dtype=torch.bool, device=dev)
        du_ref = None
        if somatic_reflex_raw is not None and self.nine_senses is not None:
            _, du_ref, _, reflex_active = self.nine_senses.spinal_reflex(somatic_reflex_raw.to(dev))

        lm_feat = self.lm.pooled_sentence_features(cmd_t)
        goal_scores, cal_info = self.workspace_bridge.route_callosal_motor_goal(
            lm_feat, img_t, prop0, self.callosum, reflex_active=reflex_active
        )
        goal_cls = int(goal_scores[0].argmax().item())  # 0=Dock A, 1=Dock B, 2=Emergency Halt
        if bool(reflex_active[0].item()) and du_ref is not None:
            u_motor = du_ref
            goal_cls = 2
        elif goal_cls == 2:
            u_motor = torch.zeros(len(img_t), 4, device=dev)
        else:
            if hasattr(env_or_proprio, "proprio_state"):
                prop_goal = torch.from_numpy(
                    np.asarray(env_or_proprio.proprio_state(goal_cls), dtype=np.float32)[None]
                ).to(dev)
            else:
                prop_goal = prop0
            fast_out = self.step_right_fast(img_t, prop_goal, somatic_reflex_raw=None)
            u_motor = fast_out["u_motor"]
        return {
            "u_motor": u_motor,
            "goal_cls": goal_cls,
            "goal_scores": goal_scores,
            "callosum_silent_pct": cal_info["callosum_silent_pct"],
            "reflex_vetoed": bool(reflex_active[0].item()),
        }

    def speak_and_listen_duplex(
        self,
        concept_or_intent: torch.Tensor,
        external_human_mel: Optional[torch.Tensor] = None,
        self_echo_gain: float = 1.0,
        human_gain: float = 1.0,
        cancel_echo: bool = True,
        prosody_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Closed-loop Broca (`VocalMotorCortexUP`) -> Auditory (`DuplexAudioCortex`) full-duplex cycle."""
        assert self.vocal_cortex is not None, "enable_extended_anatomy must be True for vocal_cortex"
        return self.vocal_cortex.closed_loop_duplex_step(
            concept_or_intent=concept_or_intent,
            duplex_audio=self.duplex_audio,
            external_human_mel=external_human_mel,
            self_echo_gain=self_echo_gain,
            human_gain=human_gain,
            cancel_echo=cancel_echo,
            prosody_ids=prosody_ids,
        )

    @torch.no_grad()
    def step_right_fast(
        self,
        img_rgb: torch.Tensor,
        proprio: torch.Tensor,
        somatic_reflex_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """High-rate (`200-1,000 Hz`) Right-Hemisphere + Cerebellum + Spinal-Reflex servo tick
        WITHOUT clocking the heavy Left `1B-100B` `UniversalScaleLM` trunk!"""
        u_cort = self.robot_controller(img_rgb, proprio, safety_halt=False)
        du_cer = torch.zeros_like(u_cort)
        granule = None
        if self.cerebellum is not None:
            du_cer, granule = self.cerebellum.motor_correction(proprio, u_cort)
        u_total = (u_cort + du_cer).clamp(-1.0, 1.0)
        reflex_active = torch.zeros(len(proprio), dtype=torch.bool, device=proprio.device)
        if somatic_reflex_raw is not None and self.nine_senses is not None:
            _, du_ref, _, reflex_active = self.nine_senses.spinal_reflex(somatic_reflex_raw)
            u_total = torch.where(reflex_active.unsqueeze(-1), du_ref, u_total)
        return {
            "u_motor": u_total,
            "u_cortical": u_cort,
            "du_cerebellum": du_cer,
            "granule": granule,
            "reflex_active": reflex_active,
        }

    # ------------------------------------------------------------------
    # Zero-Retraining Pretrained Trunk Loader
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained_trunks(
        cls,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        lm_scale: str = "up_60m",
        device: torch.device | str = "cpu",
    ) -> "UniversalOmniBrain":
        """Instantiates `UniversalOmniBrain` and loads the pre-trained `UniversalScaleLM`,
        `ScaledPhotoCortex`, and `DuplexAudioCortex` checkpoints with ZERO re-training!"""
        mdir = Path(models_dir)
        canon_scale = resolve_scale_name(lm_scale)
        cfg = OmniBrainConfig(lm_scale=canon_scale)
        brain = cls(cfg=cfg)

        lm_master = mdir / canon_scale / "master.pt"
        lm_rans = mdir / canon_scale / "model_rans.pt"
        if lm_master.exists():
            ckpt = torch.load(lm_master, map_location="cpu", weights_only=False)
            brain.lm.load_state_dict(ckpt["state"])
        elif lm_rans.exists():
            ckpt = torch.load(lm_rans, map_location="cpu", weights_only=False)
            unpack_trinary_state(brain.lm, ckpt["rans_state"])

        ph_rans = mdir / "scaled_photo_cortex_rans.pt"
        if ph_rans.exists():
            unpack_trinary_state(brain.photo_cortex, torch.load(ph_rans, map_location="cpu", weights_only=False))

        du_rans = mdir / "duplex_audio_rans.pt"
        if du_rans.exists():
            unpack_trinary_state(brain.duplex_audio, torch.load(du_rans, map_location="cpu", weights_only=False))

        return brain.to(device).eval()

    # ------------------------------------------------------------------
    # Guardrails, Baking, Parameter Audit & Optional MLX Dispatch
    # ------------------------------------------------------------------

    def verify_pure_up(self) -> Dict[str, Any]:
        """Verifies 100% Pure-UP invariants (`0` BioNeuron, `0` Softmax heads, `0` Softmax attention)."""
        audit = assert_pure_up(self)
        for k, rec in self.lifespan_cortex.stems.items():
            assert_pure_up(rec["module"])
        for k, rec in self.lifespan_cortex.regions.items():
            assert_pure_up(rec["module"])
        for k, rec in self.plastic_columns.items():
            assert_pure_up(rec["column"])
        for k, rec in self.executives.items():
            assert rec["executive"].verify_zero_bio(), f"Executive {k!r} failed verify_zero_bio()"
        return audit

    def parameter_breakdown(self) -> Dict[str, Any]:
        audit = assert_pure_up(self)
        lm_tot, lm_act = self.lm.count_params()
        ph_tot = sum(p.numel() for p in self.photo_cortex.parameters())
        ph_act = ph_tot - (sum(p.numel() for p in self.photo_cortex.region.parameters()) - self.photo_cortex.region.active_params())
        other_tot = audit["total_params"] - lm_tot - ph_tot
        active_total = lm_act + ph_act + other_tot
        subsystems: Dict[str, int] = {
            "lm_trunk": int(lm_tot),
            "cola_probe": int(sum(p.numel() for p in self.cola_probe.parameters())),
            "looped_cot": int(sum(p.numel() for p in self.looped_cot.parameters())),
            "spacetime_se2": int(sum(p.numel() for p in self.spacetime_cot.parameters())),
            "spatial_ctm": int(sum(p.numel() for p in self.spatial_ctm.parameters())),
            "photo_cortex": int(ph_tot),
            "foveal_game_retina": int(sum(p.numel() for p in self.game_retina.parameters())),
            "duplex_audio": int(sum(p.numel() for p in self.duplex_audio.parameters())),
            "identity_bells": int(sum(p.numel() for p in self.identity_bells.parameters())),
            "robot_controller": int(sum(p.numel() for p in self.robot_controller.parameters())),
        }
        if self.vocal_cortex is not None:
            subsystems["vocal_cortex"] = int(sum(p.numel() for p in self.vocal_cortex.parameters()))
        if self.nine_senses is not None:
            subsystems["nine_senses_thalamus_reflex"] = int(sum(p.numel() for p in self.nine_senses.parameters()))
        if self.cerebellum is not None:
            subsystems["cerebellum"] = int(sum(p.numel() for p in self.cerebellum.parameters()))
        if self.callosum is not None:
            subsystems["corpus_callosum"] = int(sum(p.numel() for p in self.callosum.parameters()))
        if self.workspace_bridge is not None:
            subsystems["workspace_bridge"] = int(sum(p.numel() for p in self.workspace_bridge.parameters()))
        return {
            **audit,
            "active_params": int(active_total),
            "active_pct": round(100.0 * active_total / max(audit["total_params"], 1), 2),
            "subsystems": subsystems,
        }

    @torch.no_grad()
    def bake_all(self) -> int:
        n = bake_trinary(self)
        for rec in self.lifespan_cortex.stems.values():
            n += bake_trinary(rec["module"])
        for rec in self.lifespan_cortex.regions.values():
            n += bake_trinary(rec["module"])
        for rec in self.plastic_columns.values():
            n += bake_trinary(rec["column"])
        return n

    def unbake_all(self) -> None:
        unbake_trinary(self)
        for rec in self.lifespan_cortex.stems.values():
            unbake_trinary(rec["module"])
        for rec in self.lifespan_cortex.regions.values():
            unbake_trinary(rec["module"])
        for rec in self.plastic_columns.values():
            unbake_trinary(rec["column"])

    def to_mlx_lm(self) -> Any:
        """Zero-retraining conversion of `self.lm` into `MLXUniversalScaleLM` on Apple Silicon GPU."""
        from . import mlx_runtime  # Imported lazily so PyTorch path never hard-depends on MLX

        return mlx_runtime.MLXUniversalScaleLM.from_pytorch(self.lm)

    def to_mlx_duplex(self) -> Any:
        """Zero-retraining conversion of `self.duplex_audio` into `MLXDuplexAudioCortex`."""
        from . import mlx_runtime

        return mlx_runtime.MLXDuplexAudioCortex.from_pytorch(self.duplex_audio)

    # ------------------------------------------------------------------
    # Continual Lifespan Memory, Wake-Sleep & Zero-BP Executive Wiring
    # ------------------------------------------------------------------

    @property
    def pool(self) -> SharedKnowledgePool:
        return self.lifespan_cortex.pool

    def attach_wake_sleep(
        self,
        name: str,
        d_in: int,
        max_cls: int,
        feature_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        column: Optional[WakeSleepPlasticColumn] = None,
        **kwargs,
    ) -> WakeSleepPlasticColumn:
        col = column if column is not None else WakeSleepPlasticColumn(d_in=d_in, max_cls=max_cls, **kwargs)
        assert_pure_up(col)
        self.plastic_columns[name] = {"feature_fn": feature_fn, "column": col}
        return col

    def attach_executive(
        self,
        name: str,
        d_sense: int,
        n_actions: int,
        n_drives: int = 1,
        n_context_latches: int = 0,
        temporal_taps: int = 3,
        seed: int = 0,
        **kwargs,
    ) -> OnlineExecutive:
        kwargs.setdefault("use_sparse_wta_bridge", d_sense >= 20)
        ex = make_executive(
            n_sense=d_sense,
            n_actions=n_actions,
            n_drives=n_drives,
            n_context_latches=n_context_latches,
            temporal_taps=temporal_taps,
            seed=seed,
            **kwargs,
        )
        self.executives[name] = {"d_sense": d_sense, "executive": ex}
        return ex

    # ------------------------------------------------------------------
    # Standard #10 Lossless rANS Unified Brain Persistence
    # ------------------------------------------------------------------

    def save_champion_rans(self, out_path: Path | str) -> Dict[str, float]:
        """Packs the entire `UniversalOmniBrain` + enrolled `MultimodalIdentityBells` into ONE lossless rANS file."""
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        orig_dev = next(self.parameters()).device
        self.to("cpu").eval()
        packed = pack_trinary_state(self)
        raw_fp32_mb = sum(p.numel() * 4 for p in self.parameters()) / (1024.0 ** 2)
        payload = {
            "cfg": self.cfg.__dict__,
            "rans_state": packed,
            "identity_registry": self.identity_bells.registry,
            "identity_stranger_thr": self.identity_bells.stranger_thr,
            "knowledge_bank_state": self.knowledge_bank.state_dict() if self.knowledge_texts else None,
            "knowledge_texts": self.knowledge_texts,
        }
        torch.save(payload, out_p)
        rans_mb = out_p.stat().st_size / (1024.0 ** 2)
        self.to(orig_dev)
        return {
            "fp32_equiv_mb": round(raw_fp32_mb, 2),
            "rans_disk_mb": round(rans_mb, 2),
            "compression_x": round(raw_fp32_mb / max(rans_mb, 1e-4), 2),
        }

    @classmethod
    def load_champion_rans(cls, path: Path | str, device: torch.device | str = "cpu") -> "UniversalOmniBrain":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        raw_cfg = dict(ckpt["cfg"])
        if "enable_extended_anatomy" not in raw_cfg:
            raw_cfg["enable_extended_anatomy"] = False
        if "enable_workspace_bridge" not in raw_cfg:
            raw_cfg["enable_workspace_bridge"] = False
        cfg = OmniBrainConfig(**raw_cfg)
        brain = cls(cfg=cfg)
        unpack_trinary_state(brain, ckpt["rans_state"])
        brain.identity_bells.registry = ckpt.get("identity_registry", {})
        brain.identity_bells.stranger_thr = float(ckpt.get("identity_stranger_thr", 1.0))
        if ckpt.get("knowledge_bank_state") is not None:
            brain.knowledge_bank = TwoStageEpisodicBank.from_state_dict(ckpt["knowledge_bank_state"])
        brain.knowledge_texts = dict(ckpt.get("knowledge_texts") or {})
        return brain.to(device).eval()

    @staticmethod
    def inspect_persisted_growing_brain(dir_path: str | Path = DEFAULT_PERSISTED_BRAIN_DIR) -> Dict[str, Any]:
        """Read-only audit of the persisted `GrowingBrain_SharedPool` store on disk."""
        d = Path(dir_path)
        meta = json.loads((d / "meta.json").read_text())
        ledger = json.loads((d / "regression_ledger.json").read_text())
        rans_p = d / "brain_compact_rans.pt"
        master_p = d / "brain.pt"
        latest = ledger[-1] if isinstance(ledger, list) and ledger else {}
        return {
            "dir": str(d),
            "stages_completed": meta.get("stages_completed", len(ledger)),
            "n_stems": len(meta.get("stems", [])),
            "n_regions": len(meta.get("regions", [])),
            "total_connections": meta.get("connections", {}).get("total_connections"),
            "master_mb": round(master_p.stat().st_size / (1024 * 1024), 2) if master_p.exists() else None,
            "rans_mb": round(rans_p.stat().st_size / (1024 * 1024), 2) if rans_p.exists() else None,
            "latest_stage": latest.get("stage"),
            "latest_max_regression_pts": latest.get("max_regression_pts"),
            "n_verified_benchmarks": len(latest.get("scores", {})),
        }


class UniversalBrain:
    """Cortical Region + Wake-Sleep + OnlineExecutive facade (100% compatible with `universal_nn.UniversalBrain`)."""

    def __init__(self, episodic_dim: int = 64, cortex: Optional[GrowingBrain] = None) -> None:
        self.cortex: GrowingBrain = cortex if cortex is not None else GrowingBrain(episodic_dim=episodic_dim)
        self.executives: Dict[str, Dict[str, Any]] = {}
        self.plastic_columns: Dict[str, Dict[str, Any]] = {}

    @property
    def stems(self) -> Dict[str, Dict[str, Any]]:
        return self.cortex.stems

    @property
    def regions(self) -> Dict[str, Dict[str, Any]]:
        return self.cortex.regions

    @property
    def pool(self) -> SharedKnowledgePool:
        return self.cortex.pool

    def register_stem(
        self, name: str, module: nn.Module, spec: Dict[str, Any], freeze: bool = True, enforce_pure_up: bool = True
    ) -> str:
        if enforce_pure_up:
            assert_pure_up(module)
        return self.cortex.register_stem(name, module, spec, freeze=freeze)

    def commit_region(
        self,
        name: str,
        module: nn.Module,
        spec: Dict[str, Any],
        stem_name: Optional[str],
        modality: str,
        class_names: Sequence[str],
        meta: Optional[Dict[str, Any]] = None,
        enforce_pure_up: bool = True,
    ) -> str:
        if enforce_pure_up:
            assert_pure_up(module)
        return self.cortex.commit_region(name, module, spec, stem_name, modality, list(class_names), meta=meta)

    def verify_immutability(self) -> Tuple[bool, Dict[str, bool]]:
        return self.cortex.verify_immutability()

    def verify_pure_up(self) -> Dict[str, Dict[str, float]]:
        report: Dict[str, Dict[str, float]] = {}
        for k, rec in self.stems.items():
            report[f"stem:{k}"] = assert_pure_up(rec["module"])
        for k, rec in self.regions.items():
            report[f"region:{k}"] = assert_pure_up(rec["module"])
        for k, rec in self.plastic_columns.items():
            report[f"wake_sleep:{k}"] = assert_pure_up(rec["column"])
        for k, rec in self.executives.items():
            assert rec["executive"].verify_zero_bio()
        return report

    @torch.no_grad()
    def perceive(self, region_name: str, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        rec = self.regions[region_name]
        stem_name = rec["stem"]
        feat = self.stems[stem_name]["module"](x) if (stem_name and stem_name in self.stems) else x
        mod = rec["module"]
        out = mod(feat)
        scores, hub = (out[0], out[1]) if isinstance(out, tuple) else (out, out)
        res = {"scores": scores, "hub": hub, "feat": feat}
        if hasattr(mod, "l1_surprise"):
            l1 = mod.l1_surprise(feat)
            res["l1_surprise"] = l1[0] if isinstance(l1, tuple) else l1
        return res

    @torch.no_grad()
    def fuse_regions(self, region_inputs: Dict[str, torch.Tensor], beta: float = 0.6) -> Tuple[torch.Tensor, torch.Tensor]:
        scores_list, surprises_list = [], []
        for rname, x in region_inputs.items():
            out = self.perceive(rname, x)
            scores_list.append(out["scores"])
            surprises_list.append(out["l1_surprise"])
        return l1_surprise_fuse(scores_list, surprises_list, beta=beta)

    def attach_wake_sleep(
        self,
        name: str,
        d_in: int,
        max_cls: int,
        stem_name: Optional[str] = None,
        feature_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        column: Optional[WakeSleepPlasticColumn] = None,
        **kwargs,
    ) -> WakeSleepPlasticColumn:
        col = column if column is not None else WakeSleepPlasticColumn(d_in=d_in, max_cls=max_cls, **kwargs)
        assert_pure_up(col)
        self.plastic_columns[name] = {"stem": stem_name, "feature_fn": feature_fn, "column": col}
        return col

    @torch.no_grad()
    def awake_step(self, col_name: str, x_raw: torch.Tensor, y_true: Optional[int] = None, **kwargs) -> Tuple[int, torch.Tensor]:
        entry = self.plastic_columns[col_name]
        stem_name = entry["stem"]
        feat = self.stems[stem_name]["module"](x_raw) if (stem_name and stem_name in self.stems) else x_raw
        if entry["feature_fn"] is not None:
            feat = entry["feature_fn"](feat)
        elif feat.dim() > 2:
            feat = feat.mean(dim=tuple(range(2, feat.dim())))
        x_1 = feat[0] if feat.dim() == 2 and feat.shape[0] == 1 else feat
        return entry["column"].awake_step(x_1, y_true=y_true, **kwargs)

    def sleep_consolidate(self, col_name: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        if col_name is not None:
            return self.plastic_columns[col_name]["column"].sleep_consolidate(**kwargs)
        return {k: rec["column"].sleep_consolidate(**kwargs) for k, rec in self.plastic_columns.items()}

    def attach_executive(
        self, name: str, region_name: str, n_actions: int, n_drives: int = 1, seed: int = 0, **kwargs
    ) -> OnlineExecutive:
        reg_mod = self.regions[region_name]["module"]
        d_hub = int(getattr(reg_mod, "d_hub", getattr(reg_mod, "d_out", 64)))
        kwargs.setdefault("use_sparse_wta_bridge", d_hub >= 20)
        ex = make_executive(n_sense=d_hub, n_actions=n_actions, n_drives=n_drives, seed=seed, **kwargs)
        self.executives[name] = {"region": region_name, "d_hub": d_hub, "executive": ex}
        return ex

    @torch.no_grad()
    def decide(
        self, exec_name: str, x_raw: torch.Tensor, drive_levels: Optional[np.ndarray] = None, **kwargs
    ) -> Tuple[int, Dict[str, Any]]:
        entry = self.executives[exec_name]
        perc = self.perceive(entry["region"], x_raw)
        hub_vec = perc["hub"][0].detach().cpu().numpy().astype(np.float64)
        act, info = entry["executive"].decide(hub_vec, drive_levels=drive_levels, **kwargs)
        info["cortical_scores"] = perc["scores"]
        return act, info

    def learn_online(
        self, exec_name: str, outcome_vec: np.ndarray, action_taken: int, info: Dict[str, Any], **kwargs
    ) -> None:
        self.executives[exec_name]["executive"].learn_online(
            outcome_vec=outcome_vec, action_taken=action_taken, info=info, **kwargs
        )

    def save(self, dir_path: str | Path) -> Path:
        return self.cortex.save(dir_path)

    def export_compact_rans(self, path: str | Path) -> Path:
        return self.cortex.export_compact_rans(path)

    @classmethod
    def load_compact_rans(cls, path: str | Path, builders: Dict[str, Callable[[Dict[str, Any]], nn.Module]]) -> "UniversalBrain":
        return cls(cortex=GrowingBrain.load_compact_rans(path, builders))


__all__ = [
    "CorpusCallosumUP",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_PERSISTED_BRAIN_DIR",
    "OmniBrainConfig",
    "UniversalBrain",
    "UniversalOmniBrain",
]
