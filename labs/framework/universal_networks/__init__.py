"""`universal_networks`: The Canonical Unified Pure Universal Perceptron Brain & Networks Package."""
from __future__ import annotations

from .brain import (
    CorpusCallosumUP,
    DEFAULT_MODELS_DIR,
    DEFAULT_PERSISTED_BRAIN_DIR,
    OmniBrainConfig,
    UniversalBrain,
    UniversalOmniBrain,
)
from .columns import (
    BalancedPhotoExperts,
    ConvColumnStack,
    DelaySlotLatchBlock,
    GroupedArrayBlock,
    PatternTriggeredCascade,
    PhotoV1Stem64,
    TrinaryMarginHead,
    TrinaryPeerMonitor,
    TrinaryReplay,
    UniversalRegion,
    l1_surprise_fuse,
)
from .core import (
    BitConv1d,
    BitConv2d,
    BitLinearRMS,
    CANONICAL_UP_MODES,
    RMSNorm,
    ROOT,
    TriConv1d,
    TriConv2d,
    TriLinear,
    UNIV_NET_DIR,
    assert_pure_up,
    bake_trinary,
    make_up,
    module_sha256,
    pack_trinary_state,
    rans_pack,
    rans_unpack,
    safe_quadrant_pool,
    unbake_trinary,
    unpack_trinary_state,
)
from .executive import (
    ExecutiveConfig,
    OnlineExecutive,
    OnlineGroupSurpriseMonitor,
    SparseCorticalBridge,
    TrinaryLanguageGroundingCortex,
    make_executive,
    ternary_row_quantize,
)
from .memory import (
    ActiveSequenceMemory,
    DualPrincipleDistiller,
    EntityValenceBank,
    GrowingBrain,
    SharedKnowledgePool,
    TrinaryCrossModalBridge,
    TrinaryWhiteMatterLink,
    TwoStageEpisodicBank,
    WakeSleepPlasticColumn,
)
from .omni_senses import (
    CompleteNineSenseCortexUP,
    DuplexAudioCortex,
    EmbeddingConceptBellVAE,
    FovealGameRetinaUP,
    LyraGlobalCosineTracker,
    MultimodalIdentityBells,
    ScaledPhotoCortex,
    SpinalReflexArcUP,
    ThalamicGateUP,
    VocalMotorCortexUP,
    wav_to_duplex_mel32,
    wav_to_harmonic_formant_spec,
)
from .robotics import (
    CerebellarAdapterUP,
    DIRS_4,
    Float32PixelCNNGRUBaseline,
    Float32RobotGRUController,
    FullDuplexBargeInArcade,
    PixelDungeonDarkQuest,
    PixelSnakeArena,
    RoboticArmRoverSafetyArena,
    RoboticMotorControllerUP,
)
from .stacks import (
    AuxFreeBalancedExpertsUP,
    CausalDilatedConvScaleUP,
    FixedPointLoopedSpaceTimeUP,
    LanguageConceptRegion,
    LoopedAssocCoTReasonerUP,
    LoopedCoTBlockUP,
    NoPERelu2AttnUP,
    PureUPCoLAProbe,
    PureUPGatedMLP,
    PureUPLanguageStem,
    SCALE_PRESETS,
    ScaleLMConfig,
    SlidingRelu2AttnUP,
    TrinaryCTMBlock,
    UniversalScaleBlock,
    UniversalScaleLM,
    estimate_scale_blueprint,
    LEGACY_SCALE_ALIASES,
    resolve_scale_name,
    resolve_scale_preset,
)

try:
    from .mlx_runtime import (
        MLXAuxFreeMoE,
        MLXBitLinearRMS,
        MLXDuplexAudioCortex,
        MLXIdentityBells,
        MLXSlidingRelu2Attn,
        MLXUniversalScaleLM,
    )
except ImportError:
    pass
