"""
Supertonic TTS Training Package

This package provides training code for the Supertonic TTS model.
"""

from .config import (
    AudioConfig,
    ModelConfig,
    TrainConfig,
    LatentEncoderTrainConfig,
    DurationTrainConfig,
    FlowMatchingTrainConfig,
    get_default_configs,
)

from .dataset import (
    TTSDataset,
    TTSCollator,
    create_dataloader,
)

from .latent_encoder import (
    LatentEncoder,
    DeterministicEncoder,
)

from .speaker_encoder import (
    LearnedSpeakerEmbedding,
    ReferenceEncoder,
    HybridSpeakerEncoder,
)

from .losses import (
    MultiScaleSTFTLoss,
    MelSpectrogramLoss,
    KLDivergenceLoss,
    FlowMatchingLoss,
    CFGFlowMatchingLoss,
    DurationLoss,
    CombinedLoss,
)

__all__ = [
    # Config
    'AudioConfig',
    'ModelConfig',
    'TrainConfig',
    'LatentEncoderTrainConfig',
    'DurationTrainConfig',
    'FlowMatchingTrainConfig',
    'get_default_configs',

    # Dataset
    'TTSDataset',
    'TTSCollator',
    'create_dataloader',

    # Encoders
    'LatentEncoder',
    'DeterministicEncoder',
    'LearnedSpeakerEmbedding',
    'ReferenceEncoder',
    'HybridSpeakerEncoder',

    # Losses
    'MultiScaleSTFTLoss',
    'MelSpectrogramLoss',
    'KLDivergenceLoss',
    'FlowMatchingLoss',
    'CFGFlowMatchingLoss',
    'DurationLoss',
    'CombinedLoss',
]
