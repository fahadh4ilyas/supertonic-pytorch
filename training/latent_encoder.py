"""
Latent Encoder for Supertonic TTS.

This module provides a VAE-based encoder to convert audio waveforms
to the 144-dimensional latent space used by the Vector Estimator and Vocoder.

Since the original ONNX models only include the decoder (vocoder),
we need to train an encoder that produces compatible latents.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .config import AudioConfig


class ConvNeXtBlock(nn.Module):
    """ConvNeXt block for the encoder."""

    def __init__(self, dim: int, kernel_size: int = 7, mult: float = 4.0):
        super().__init__()
        hidden_dim = int(dim * mult)

        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = x * self.gamma
        x = x.transpose(1, 2)  # (B, T, C) -> (B, C, T)
        return residual + x


class DownsampleBlock(nn.Module):
    """Downsampling block with strided convolution."""

    def __init__(self, in_dim: int, out_dim: int, stride: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=stride * 2, stride=stride, padding=stride // 2)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        return x


class LatentEncoder(nn.Module):
    """
    VAE Encoder for audio-to-latent conversion.

    Architecture mirrors the vocoder in reverse:
    - Audio input (waveform)
    - Initial convolution
    - Downsample blocks (to match vocoder's upsample)
    - ConvNeXt processing blocks
    - Mean and logvar heads for VAE
    """

    def __init__(
        self,
        audio_config: AudioConfig = None,
        hidden_dims: Tuple[int, ...] = (64, 128, 256, 512),
        num_blocks_per_stage: int = 2,
        latent_dim: int = 144,
    ):
        super().__init__()
        self.audio_config = audio_config or AudioConfig()
        self.latent_dim = latent_dim

        # Calculate required downsampling
        # vocoder upsamples: hop_length * latent_hop = 512 * 6 = 3072x
        # We need to downsample by the same factor
        # Using strides: 8 * 8 * 8 * 6 = 3072
        self.strides = [8, 8, 8, 6]

        # Initial conv to expand from 1 channel
        self.input_conv = nn.Conv1d(1, hidden_dims[0], kernel_size=7, padding=3)
        self.input_norm = nn.LayerNorm(hidden_dims[0])

        # Downsample stages
        self.down_blocks = nn.ModuleList()
        self.conv_blocks = nn.ModuleList()

        in_dim = hidden_dims[0]
        for i, (out_dim, stride) in enumerate(zip(hidden_dims, self.strides)):
            # Downsample
            self.down_blocks.append(DownsampleBlock(in_dim, out_dim, stride))

            # ConvNeXt blocks
            blocks = nn.ModuleList([
                ConvNeXtBlock(out_dim) for _ in range(num_blocks_per_stage)
            ])
            self.conv_blocks.append(blocks)

            in_dim = out_dim

        # Final processing
        self.final_conv = nn.Sequential(
            nn.Conv1d(hidden_dims[-1], hidden_dims[-1], kernel_size=3, padding=1),
            nn.GELU(),
        )

        # VAE heads
        self.mu_head = nn.Conv1d(hidden_dims[-1], latent_dim, kernel_size=1)
        self.logvar_head = nn.Conv1d(hidden_dims[-1], latent_dim, kernel_size=1)

        # Initialize logvar to small values for stable training
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -2.0)

    def encode(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode audio to latent distribution parameters.

        Args:
            audio: (B, T) or (B, 1, T) audio waveform

        Returns:
            mu: (B, latent_dim, L) mean
            logvar: (B, latent_dim, L) log variance
        """
        # Ensure 3D input
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)  # (B, T) -> (B, 1, T)

        # Initial conv
        x = self.input_conv(audio)
        x = x.transpose(1, 2)
        x = self.input_norm(x)
        x = x.transpose(1, 2)

        # Downsample stages
        for down, blocks in zip(self.down_blocks, self.conv_blocks):
            x = down(x)
            for block in blocks:
                x = block(x)

        # Final processing
        x = self.final_conv(x)

        # VAE parameters
        mu = self.mu_head(x)
        logvar = self.logvar_head(x)

        # Clamp logvar for stability
        logvar = torch.clamp(logvar, min=-10, max=2)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu  # Use mean during inference

    def forward(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            audio: (B, T) or (B, 1, T) audio waveform

        Returns:
            z: (B, latent_dim, L) sampled latent
            mu: (B, latent_dim, L) mean
            logvar: (B, latent_dim, L) log variance
        """
        mu, logvar = self.encode(audio)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar


class DeterministicEncoder(nn.Module):
    """
    Non-VAE encoder for simpler training.

    Use this if you don't need the probabilistic latent space.
    """

    def __init__(
        self,
        audio_config: AudioConfig = None,
        hidden_dims: Tuple[int, ...] = (64, 128, 256, 512),
        num_blocks_per_stage: int = 2,
        latent_dim: int = 144,
    ):
        super().__init__()
        self.audio_config = audio_config or AudioConfig()
        self.latent_dim = latent_dim

        self.strides = [8, 8, 8, 6]

        self.input_conv = nn.Conv1d(1, hidden_dims[0], kernel_size=7, padding=3)
        self.input_norm = nn.LayerNorm(hidden_dims[0])

        self.down_blocks = nn.ModuleList()
        self.conv_blocks = nn.ModuleList()

        in_dim = hidden_dims[0]
        for i, (out_dim, stride) in enumerate(zip(hidden_dims, self.strides)):
            self.down_blocks.append(DownsampleBlock(in_dim, out_dim, stride))
            blocks = nn.ModuleList([
                ConvNeXtBlock(out_dim) for _ in range(num_blocks_per_stage)
            ])
            self.conv_blocks.append(blocks)
            in_dim = out_dim

        self.output_conv = nn.Conv1d(hidden_dims[-1], latent_dim, kernel_size=1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Encode audio to latent.

        Args:
            audio: (B, T) or (B, 1, T) audio waveform

        Returns:
            z: (B, latent_dim, L) latent representation
        """
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)

        x = self.input_conv(audio)
        x = x.transpose(1, 2)
        x = self.input_norm(x)
        x = x.transpose(1, 2)

        for down, blocks in zip(self.down_blocks, self.conv_blocks):
            x = down(x)
            for block in blocks:
                x = block(x)

        z = self.output_conv(x)
        return z


def test_encoder():
    """Test encoder output shapes."""
    config = AudioConfig()
    encoder = LatentEncoder(config)

    # Test input: 2 seconds of audio at 44.1kHz
    audio = torch.randn(2, 44100 * 2)

    z, mu, logvar = encoder(audio)

    expected_latent_len = config.audio_to_latent_length(44100 * 2)
    print(f"Input audio: {audio.shape}")
    print(f"Output latent: {z.shape}")
    print(f"Expected latent length: ~{expected_latent_len}")
    print(f"Actual latent length: {z.shape[2]}")


if __name__ == "__main__":
    test_encoder()
