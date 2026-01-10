"""
Training configuration for Supertonic TTS.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    sample_rate: int = 44100
    hop_length: int = 512
    latent_hop: int = 6  # Additional downsampling factor
    latent_dim: int = 144
    n_mels: int = 128
    n_fft: int = 2048
    win_length: int = 2048

    @property
    def latent_rate(self) -> float:
        """Latent frames per second."""
        return self.sample_rate / self.hop_length / self.latent_hop

    def audio_to_latent_length(self, audio_samples: int) -> int:
        """Convert audio samples to latent length."""
        return audio_samples // self.hop_length // self.latent_hop

    def duration_to_latent_length(self, duration_sec: float) -> int:
        """Convert duration in seconds to latent length."""
        return int(duration_sec * self.latent_rate)


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Text encoder
    vocab_size: int = 65536
    text_embed_dim: int = 256
    text_hidden_dim: int = 256
    text_num_blocks: int = 6

    # Duration predictor
    dp_hidden_dim: int = 256
    dp_num_blocks: int = 6

    # Vector estimator
    ve_hidden_dim: int = 512
    ve_num_blocks: int = 28
    ve_num_heads: int = 8
    ve_cross_attn_indices: List[int] = field(default_factory=lambda: [5, 12, 19, 26])

    # Style
    style_num_tokens: int = 50
    style_dim: int = 256

    # Flow matching
    num_flow_steps: int = 8


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    # General
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: bool = True

    # Data
    batch_size: int = 16
    num_workers: int = 4
    max_audio_len: int = 44100 * 15  # 15 seconds max
    max_text_len: int = 512

    # Optimizer
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    warmup_steps: int = 1000
    max_steps: int = 500000

    # Scheduler
    scheduler_type: str = "cosine"  # cosine, linear, constant

    # Checkpointing
    save_every: int = 5000
    eval_every: int = 1000
    log_every: int = 100
    checkpoint_dir: str = "checkpoints"

    # Gradient
    grad_clip: float = 1.0
    gradient_accumulation_steps: int = 1


@dataclass
class LatentEncoderTrainConfig(TrainConfig):
    """Config for latent encoder training (Phase 1)."""
    batch_size: int = 8
    learning_rate: float = 1e-4
    max_steps: int = 100000

    # VAE
    kl_weight: float = 0.01
    kl_warmup_steps: int = 10000

    # Losses
    use_multi_scale_stft: bool = True
    use_mel_loss: bool = True
    mel_weight: float = 45.0


@dataclass
class DurationTrainConfig(TrainConfig):
    """Config for duration predictor training (Phase 2)."""
    batch_size: int = 32
    learning_rate: float = 1e-4
    max_steps: int = 50000


@dataclass
class FlowMatchingTrainConfig(TrainConfig):
    """Config for flow matching training (Phase 3)."""
    batch_size: int = 16
    learning_rate: float = 1e-4
    max_steps: int = 300000

    # Classifier-free guidance
    use_cfg: bool = True
    cfg_dropout: float = 0.1  # Probability of dropping conditioning

    # Joint training
    train_text_encoder: bool = True
    text_encoder_lr_scale: float = 0.1  # Lower LR for text encoder


def get_default_configs():
    """Get default configuration objects."""
    return {
        "audio": AudioConfig(),
        "model": ModelConfig(),
        "latent_encoder": LatentEncoderTrainConfig(),
        "duration": DurationTrainConfig(),
        "flow_matching": FlowMatchingTrainConfig(),
    }
