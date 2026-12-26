"""Zero-Backprop Online Executive & Sparse Cortical Bridge (`StandardBrainV4`).

Connects frozen high-dimensional Pure-UP cortical hubs into live single-lifespan control:
  - `SparseCorticalBridge`           — Unsupervised lateral deadzone sparsifier (`~55%` exact `0`)
  - `OnlineExecutive`                — Zero-backprop Pure-UP `StandardBrainV4` (`#1` on `11/11` lifespan tasks:
                                       opponent RPE, ACh/NE neuromodulator, Kleene `0=Unknown` abstention,
                                       starvation re-sampling, multiplicative `-1` compositional double negation!)
  - `ExecutiveConfig`                — Configuration dataclass for `OnlineExecutive`
  - `TrinaryLanguageGroundingCortex` — Zero-template noun/operator split + `-1` negation fold
  - `OnlineGroupSurpriseMonitor`     — L2/3 peer surprise muting for broken sensory groups
"""
from __future__ import annotations

from .core import bootstrap_paths

bootstrap_paths()

from standard_brain_v3 import OnlineGroupSurpriseMonitor, ternary_row_quantize  # noqa: E402
from standard_brain_v4 import (  # noqa: E402
    SparseCorticalBridge,
    StandardBrainV4,
    StandardBrainV4Config,
    TrinaryLanguageGroundingCortex,
)

ExecutiveConfig = StandardBrainV4Config
OnlineExecutive = StandardBrainV4


def make_executive(
    n_sense: int,
    n_actions: int,
    n_drives: int = 1,
    n_context_latches: int = 0,
    temporal_taps: int = 3,
    n_sensory_groups: int = 1,
    seed: int = 0,
    **kwargs,
) -> OnlineExecutive:
    """Instantiate a verified zero-Bio, zero-backprop Pure-UP Online Executive."""
    cfg = ExecutiveConfig(
        n_sense=n_sense,
        n_actions=n_actions,
        n_drives=n_drives,
        n_context_latches=n_context_latches,
        temporal_taps=temporal_taps,
        n_sensory_groups=n_sensory_groups,
        **kwargs,
    )
    exec_brain = OnlineExecutive(cfg, seed=seed)
    assert exec_brain.verify_zero_bio(), "OnlineExecutive must contain ZERO BioNeuron cells!"
    return exec_brain


__all__ = [
    "ExecutiveConfig",
    "OnlineExecutive",
    "OnlineGroupSurpriseMonitor",
    "SparseCorticalBridge",
    "TrinaryLanguageGroundingCortex",
    "make_executive",
    "ternary_row_quantize",
]
