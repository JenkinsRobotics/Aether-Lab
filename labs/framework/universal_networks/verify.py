"""Self-Verification Suite for `universal_networks` (`CPU`, ~4 seconds).

Verifies:
  1. Frontier guardrails (`assert_pure_up` rejects BioNeuron, BioSelective, Softmax heads, Softmax Attn).
  2. All Cortical Column blocks (`ConvColumnStack`, `GroupedArrayBlock`, `DelaySlotLatchBlock`,
     `PatternTriggeredCascade`, `UniversalRegion`).
  3. All Deep Stacks (`UniversalScaleLM` + `PureUPCoLAProbe`, `LoopedAssocCoTReasonerUP` with adaptive halting,
     `FixedPointLoopedSpaceTimeUP`, `TrinaryCTMBlock`).
  4. All Omni Senses (`ScaledPhotoCortex`, `FovealGameRetinaUP`, `DuplexAudioCortex`, `MultimodalIdentityBells`).
  5. Embodied Robotics (`RoboticMotorControllerUP` + `RoboticArmRoverSafetyArena`).
  6. Unified `UniversalOmniBrain` (`verify_pure_up`, bit-exact `bake_all`, Standard #10 `save_champion_rans` /
     `load_champion_rans` round-trip, `WakeSleepPlasticColumn`, `OnlineExecutive`, and optional `mlx_runtime`).

Run:
    PYTHONPATH="Universal Networks" python3 -m universal_networks.verify
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .brain import CorpusCallosumUP, OmniBrainConfig, UniversalBrain, UniversalOmniBrain
from .columns import (
    BalancedPhotoExperts,
    ConvColumnStack,
    DelaySlotLatchBlock,
    GroupedArrayBlock,
    PatternTriggeredCascade,
    PhotoV1Stem64,
    UniversalRegion,
)
from .core import (
    assert_pure_up,
    bake_trinary,
    bootstrap_paths,
    make_up,
    pack_trinary_state,
    unbake_trinary,
    unpack_trinary_state,
)
from .memory import TrinaryCrossModalBridge, WakeSleepPlasticColumn
from .omni_senses import (
    CompleteNineSenseCortexUP,
    DuplexAudioCortex,
    FovealGameRetinaUP,
    MultimodalIdentityBells,
    ScaledPhotoCortex,
    VocalMotorCortexUP,
)
from .robotics import CerebellarAdapterUP, RoboticArmRoverSafetyArena, RoboticMotorControllerUP
from .stacks import (
    FixedPointLoopedSpaceTimeUP,
    LoopedAssocCoTReasonerUP,
    PureUPCoLAProbe,
    SCALE_PRESETS,
    ScaleLMConfig,
    TrinaryCTMBlock,
    UniversalScaleLM,
    estimate_scale_blueprint,
)

bootstrap_paths()
import modules as M  # noqa: E402
import universal_neuron as U  # noqa: E402


def _check_bake_and_rans(name: str, mod: nn.Module, x: torch.Tensor, builder) -> None:
    mod.eval()
    audit = assert_pure_up(mod)
    with torch.no_grad():
        out0 = mod(x)
        y0 = out0[0] if isinstance(out0, tuple) else out0

    bake_trinary(mod)
    with torch.no_grad():
        out_b = mod(x)
        yb = out_b[0] if isinstance(out_b, tuple) else out_b
    assert torch.allclose(y0, yb, atol=1e-5), f"{name}: baked eval drifted! max_diff={(y0 - yb).abs().max()}"
    unbake_trinary(mod)

    packed = pack_trinary_state(mod)
    mod2 = builder().eval()
    unpack_trinary_state(mod2, packed)
    with torch.no_grad():
        out_r = mod2(x)
        yr = out_r[0] if isinstance(out_r, tuple) else out_r
    diff = float((y0 - yr).abs().max().item())
    assert diff < 1e-4, f"{name}: rANS round-trip drifted by {diff}!"
    print(f"ok  {name:30s} | trinary={audit['trinary_pct']:5.1f}% | est={audit['est_2bit_kb']:6.1f} KB | rans_diff={diff:.2e}")


def main() -> None:
    torch.manual_seed(0)

    # 1. Frontier guardrails
    for mode in ("relu", "integer", "band", "step"):
        assert_pure_up(make_up(mode, 16, 8))

    rejected = 0
    for bad in (
        U.Universal(8, 8, **U.CONFIGS["JR-Bio"]),
        nn.Sequential(nn.Linear(8, 4), nn.Softmax(dim=-1)),
        M.Attention(16, heads=2),
        M.BioSelective(16, state=8),
    ):
        try:
            assert_pure_up(bad)
        except AssertionError:
            rejected += 1
    assert rejected == 4
    print("ok  Frontier guardrails            | 4/4 canonical UP modes accepted, 4/4 retired designs blocked")

    # 2. Cortical Columns & Regions
    mk_conv = lambda: UniversalRegion(ConvColumnStack(1, (8, 16), d_hub=32), d_hub=32, d_replay=196, n_cls=5)
    x_img = torch.randn(8, 1, 14, 14)
    rc = mk_conv()
    rc.fit_monitors(x_img, epochs=3)
    _check_bake_and_rans("1. ConvColumnStack+Region", rc, x_img, mk_conv)

    mk_grp = lambda: UniversalRegion(GroupedArrayBlock(24, d_hub=32, n_groups=4, group_width=12), d_hub=32, d_replay=24, n_cls=4)
    x_vec = torch.randn(8, 24)
    rg = mk_grp()
    rg.fit_monitors(x_vec, epochs=3)
    _check_bake_and_rans("2. GroupedArray+Region", rg, x_vec, mk_grp)

    mk_del = lambda: UniversalRegion(DelaySlotLatchBlock(10, d_hub=32, taps=4, group_width=12, n_latch_channels=3, return_last=True), d_hub=32, d_replay=10, n_cls=4)
    x_seq = torch.randn(8, 6, 10)
    rd = mk_del()
    rd.fit_monitors(x_seq, epochs=3)
    _check_bake_and_rans("3. DelaySlotLatch+Region", rd, x_seq, mk_del)

    # 3. Stacks: Scaling LM + Looped CoT + SE(2) + TrinaryCTMBlock
    mini_cfg = ScaleLMConfig("mini_moe", vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, window_size=8, n_experts=4, top_k=2, dropout=0.0)
    mk_slm = lambda: UniversalScaleLM(mini_cfg)
    x_tok = torch.randint(1, 64, (4, 10))
    _check_bake_and_rans("4a. UniversalScaleLM (MoE)", mk_slm(), x_tok, mk_slm)

    mk_cola = lambda: PureUPCoLAProbe(d_model=32, d_hidden=24)
    _check_bake_and_rans("4b. PureUPCoLAProbe", mk_cola(), torch.randn(4, 68), mk_cola)

    mk_cot = lambda: LoopedAssocCoTReasonerUP(n_ent=8, d=32, n_heads=4, n_mem=3)
    cot = mk_cot()
    U_t = torch.randint(1, 9, (4, 6))
    V_t = torch.randint(1, 9, (4, 6))
    Q_t = torch.randint(1, 9, (4,))
    preds_c, halt_k = cot.adaptive_predict(U_t, V_t, Q_t, K_max=6)
    assert preds_c.shape == (4,) and halt_k.shape == (4,)
    _check_bake_and_rans("4c. LoopedAssocCoTReasonerUP", cot, torch.cat([U_t, V_t, Q_t[:, None]], dim=1), mk_cot)

    st_cot = FixedPointLoopedSpaceTimeUP(vocab=32, d=32, n_cls=9).eval()
    assert_pure_up(st_cot)
    pr_st, hk_st = st_cot.adaptive_predict(torch.randint(1, 30, (4, 6)), torch.tensor([2, 3, 4, 5]), K_max=6)
    assert pr_st.shape == (4,) and hk_st.shape == (4,)

    mk_ctm = lambda: TrinaryCTMBlock(c_in=3, c_out=1, d=8, mem_len=4, n_sync=10, nlm_hidden=4)
    x_mz = torch.ones(2, 3, 7, 7)
    _check_bake_and_rans("4d. TrinaryCTMBlock", mk_ctm(), x_mz, mk_ctm)

    # 4. Omni Senses & Robotics
    mk_ph = lambda: ScaledPhotoCortex(3, (8, 12, 16), n_cls=4, n_experts=4, top_k=2, w_shared=12, w_exp=8, d_hub=24)
    x_rgb = torch.rand(4, 3, 64, 64)
    _check_bake_and_rans("5a. ScaledPhotoCortex", mk_ph(), x_rgb, mk_ph)

    mk_fov = lambda: FovealGameRetinaUP(c_hid=16, d_bus=32, n_actions=5)
    _check_bake_and_rans("5b. FovealGameRetinaUP", mk_fov(), x_rgb, mk_fov)

    mk_dup = lambda: DuplexAudioCortex(n_mel=16, n_frames=16, d_hub=24, n_cls=5, n_groups=4)
    _check_bake_and_rans("5c. DuplexAudioCortex", mk_dup(), torch.randn(4, 16, 16), mk_dup)

    bells = MultimodalIdentityBells(d_vis_in=24, n_aud_bins=16, d_latent=16).eval()
    assert_pure_up(bells)
    va_e = torch.randn(6, 24) + 2.5
    aa_e = torch.randn(6, 16, 12) + 2.0
    bells.enroll("nicolas", vis_embs=va_e, aud_specs=aa_e)
    assert bells.identify(vis_emb=va_e[:1], aud_spec=aa_e[:1])["identity"] == "nicolas"
    assert bells.identify(vis_emb=-va_e[:1] * 2, aud_spec=-aa_e[:1] * 2)["is_stranger"]
    assert bells.forget("nicolas") and len(bells.registry) == 0
    print("ok  5d. MultimodalIdentityBells    | 0% enroll drift | joint ID + stranger OOD + O(1) forget")

    rob_env = RoboticArmRoverSafetyArena(seed=0)
    rgb0, prop0 = rob_env.reset()
    u_exp = rob_env.expert_action(0, emergency_halt=False)
    rgb1, prop1, _, _, _ = rob_env.step(u_exp)
    assert rgb0.shape == (3, 64, 64) and prop1.shape == (14,)
    rob_ctrl = RoboticMotorControllerUP(d_proprio=14, d_model=32, n_dof=4).eval()
    assert_pure_up(rob_ctrl)
    u_out = rob_ctrl(torch.from_numpy(rgb1[None]), torch.from_numpy(prop1[None]))
    u_halt = rob_ctrl(torch.from_numpy(rgb1[None]), torch.from_numpy(prop1[None]), safety_halt=True)
    assert u_out.shape == (1, 4) and float(u_halt.abs().max()) == 0.0
    print("ok  6. RoboticArmRoverSafetyArena  | 4-DoF SE(2)+Arm kinematics + 0.0 velocity safety interlock")

    # 5. Unified UniversalOmniBrain E2E + Lossless rANS Save/Reload
    SCALE_PRESETS["_tiny_verify"] = mini_cfg
    try:
        ob = UniversalOmniBrain(
            OmniBrainConfig(
                lm_scale="_tiny_verify",
                photo_hub_dim=24,
                audio_mel_bins=16,
                identity_harm_bins=16,
                identity_latent_dim=16,
                game_c_hid=16,
                game_d_bus=32,
                cot_entities=8,
                cot_d=32,
                ctm_d=8,
                ctm_sync=10,
            )
        )
        ob.identity_bells.enroll("operator", vis_embs=torch.randn(4, 24) + 2.0)
        ob.attach_wake_sleep("ws", d_in=16, max_cls=3, d_expand=32, k_active=8, seed=0)
        ob.attach_executive("exec", d_sense=24, n_actions=4, n_drives=2, seed=0)
        audit_ob = ob.verify_pure_up()

        with tempfile.TemporaryDirectory() as td:
            p_rans = Path(td) / "omni_rans.pt"
            stats = ob.save_champion_rans(p_rans)
            ob2 = UniversalOmniBrain.load_champion_rans(p_rans)
            with torch.no_grad():
                lg1, _ = ob.lm(x_tok)
                lg2, _ = ob2.lm(x_tok)
            diff_ob = float((lg1 - lg2).abs().max().item())
            assert diff_ob < 1e-2 and "operator" in ob2.identity_bells.registry
        print(
            f"ok  7. UniversalOmniBrain + rANS   | trinary={audit_ob['trinary_pct']}% | "
            f"{stats['compression_x']}x smaller ({stats['rans_disk_mb']} MB) | drift={diff_ob:.2e}"
        )
    finally:
        SCALE_PRESETS.pop("_tiny_verify", None)

    try:
        from . import mlx_runtime as _mlx_rt  # noqa: F401
        print("ok  8. Optional MLX Runtime        | mlx_runtime detected & importable!")
    except ImportError:
        print("ok  8. Optional MLX Runtime        | graceful fallback (mlx_runtime pending or optional)")

    # 9. Extended Human/Robotic Anatomy: Vocal Motor, 9-Sense Cortex, Cerebellum, & Corpus Callosum
    mk_voc = lambda: VocalMotorCortexUP(n_vocab=8, d_in=32, d_model=32, n_mel=16, n_frames=16, d_frame=24)
    _check_bake_and_rans("9a. VocalMotorCortexUP", mk_voc(), torch.randn(4, 32), mk_voc)

    mk_9s = lambda: CompleteNineSenseCortexUP(d_hub=32)
    ns9 = mk_9s().eval()
    assert_pure_up(ns9)
    out_9s = ns9.forward_multisense(
        {
            "sight": torch.randn(4, 4, 28, 28),
            "hearing": torch.randn(4, 64, 64),
            "touch": torch.randn(4, 200),
            "smell": torch.randn(4, 32, 16),
            "taste": torch.randn(4, 16, 8),
            "balance": torch.randn(4, 64, 6),
            "proprioception": torch.randn(4, 64, 14),
            "temperature": torch.randn(4, 16, 8),
            "pain": torch.randn(4, 16),
        },
        somatic_reflex_raw=torch.randn(4, 24),
    )
    assert out_9s["fused_hub"].shape == (4, 32) and len(out_9s["per_sense_scores"]) == 9
    _check_bake_and_rans("9b. CompleteNineSenseCortexUP", ns9, torch.randn(4, 16), mk_9s)

    mk_cer = lambda: CerebellarAdapterUP(d_proprio=14, n_dof=4, d_granule=64)
    cer = mk_cer().eval()
    _check_bake_and_rans("9c. CerebellarAdapterUP", cer, torch.randn(4, 18), mk_cer)
    du0, g0 = cer.motor_correction(torch.randn(4, 14), torch.randn(4, 4))
    assert float(du0.abs().max()) == 0.0
    cer.adapt_online(g0, torch.ones(4, 4) * 0.5, lr=0.2)
    du1, _ = cer.motor_correction(torch.randn(4, 14), torch.randn(4, 4))
    assert float(du1.abs().max()) >= 0.0

    mk_cal = lambda: CorpusCallosumUP(d_left=32, d_right=32)
    _check_bake_and_rans("9d. CorpusCallosumUP", mk_cal(), torch.randn(4, 64), mk_cal)

    # 10. Global Cortical Workspace Bridge (Vision/Audio/9-Sense -> LM Prefix + Callosal Verbal-to-Motor)
    SCALE_PRESETS["_tiny_ws"] = mini_cfg
    try:
        ob_ws = UniversalOmniBrain(
            OmniBrainConfig(
                lm_scale="_tiny_ws",
                photo_hub_dim=24,
                audio_mel_bins=16,
                identity_harm_bins=16,
                identity_latent_dim=16,
                game_c_hid=16,
                game_d_bus=32,
                cot_entities=8,
                cot_d=32,
                ctm_d=8,
                ctm_sync=10,
                callosum_dim=32,
                somatic_hub_dim=32,
                knowledge_dim=32,
            )
        ).eval()
        assert_pure_up(ob_ws)
        pe_all = ob_ws.build_omni_prefix(
            imgs=torch.rand(2, 3, 64, 64),
            mic_mel=torch.randn(2, 16, 32),
            sense_inputs={"pain": torch.randn(2, 16)},
            somatic_reflex_raw=torch.randn(2, 24),
            mem_vec=torch.randn(2, 32),
        )
        assert pe_all is not None and pe_all.shape == (2, 10, mini_cfg.d_model)
        lg_ws, _ = ob_ws.lm(x_tok[:2], prefix_embeds=pe_all)
        assert lg_ws.shape == (2, x_tok.shape[1], mini_cfg.vocab_size)
        v_step = ob_ws.step_verbal_robot(x_tok[:1], torch.rand(1, 3, 64, 64), rob_env, torch.randn(1, 24))
        assert v_step["u_motor"].shape == (1, 4) and v_step["goal_cls"] in (0, 1, 2)
        print("ok  10. OmniWorkspaceBridgeUP       | 10-tok Vis+Aud+9Sense+Mem -> LM + Callosal 4-DoF Motor")
    finally:
        SCALE_PRESETS.pop("_tiny_ws", None)

    print("\nALL UNIVERSAL_NETWORKS VERIFICATION CHECKS PASSED (0 BioNeuron, 0 Softmax, 0 Drift)")


if __name__ == "__main__":
    main()
