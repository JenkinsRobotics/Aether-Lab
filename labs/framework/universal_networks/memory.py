"""Unified Lifespan Memory Pool, Append-Only `GrowingBrain`, & Wake-Sleep Plasticity.

Exposes:
  - `GrowingBrain`            — Append-only SHA-256-sealed cortical region registry (`0.00%` forgetting)
  - `SharedKnowledgePool`     — Persistent cross-region concept & memory pool
  - `TwoStageEpisodicBank`    — 1-bit prefilter -> sparse trinary rerank + in-place reconsolidation
  - `DualPrincipleDistiller`  — Episodic -> general trinary principles + rare exception override
  - `EntityValenceBank`       — Factorized per-entity `+1/0/-1` valence (zero swap cross-talk)
  - `ActiveSequenceMemory`    — Sequence memory with fleeting trace pruning
  - `TrinaryWhiteMatterLink`  — Directed `-1/0/+1` cross-region associative routing
  - `TrinaryCrossModalBridge` — Softmax-free cross-modal language <-> vision trinary bridge
  - `WakeSleepPlasticColumn`  — Zero-awake-backprop real-time learning + `<0.25s` Sleep `-1/0/+1` hardening
"""
from __future__ import annotations

from .core import bootstrap_paths

bootstrap_paths()
import modules as M  # noqa: E402

GrowingBrain = M.GrowingBrain
SharedKnowledgePool = M.SharedKnowledgePool
TwoStageEpisodicBank = M.TwoStageEpisodicBank
DualPrincipleDistiller = M.DualPrincipleDistiller
EntityValenceBank = M.EntityValenceBank
ActiveSequenceMemory = M.ActiveSequenceMemory
TrinaryWhiteMatterLink = M.TrinaryWhiteMatterLink
TrinaryCrossModalBridge = M.TrinaryCrossModalBridge
WakeSleepPlasticColumn = M.WakeSleepPlasticColumn

__all__ = [
    "ActiveSequenceMemory",
    "DualPrincipleDistiller",
    "EntityValenceBank",
    "GrowingBrain",
    "SharedKnowledgePool",
    "TrinaryCrossModalBridge",
    "TrinaryWhiteMatterLink",
    "TwoStageEpisodicBank",
    "WakeSleepPlasticColumn",
]
