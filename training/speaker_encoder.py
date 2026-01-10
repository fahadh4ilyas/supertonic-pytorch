"""
Speaker/Style encoder for Supertonic TTS.

Generates style tokens (style.ttl and style.dp) from reference audio or speaker ID.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LearnedSpeakerEmbedding(nn.Module):
    """
    Learned speaker embeddings for multi-speaker TTS.

    Each speaker has learnable style tokens that are used for conditioning.
    This is the simplest approach for a fixed set of speakers.
    """

    def __init__(
        self,
        num_speakers: int,
        num_tokens: int = 50,
        token_dim: int = 256,
    ):
        super().__init__()
        self.num_speakers = num_speakers
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        # Style tokens for text encoder / vector estimator
        self.style_ttl = nn.Embedding(num_speakers, num_tokens * token_dim)

        # Style tokens for duration predictor
        self.style_dp = nn.Embedding(num_speakers, num_tokens * token_dim)

        # Initialize with small values
        nn.init.normal_(self.style_ttl.weight, std=0.02)
        nn.init.normal_(self.style_dp.weight, std=0.02)

    def forward(self, speaker_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get style tokens for given speaker indices.

        Args:
            speaker_idx: (B,) speaker indices

        Returns:
            style_ttl: (B, num_tokens, token_dim)
            style_dp: (B, num_tokens, token_dim)
        """
        B = speaker_idx.shape[0]

        ttl = self.style_ttl(speaker_idx)  # (B, num_tokens * token_dim)
        ttl = ttl.view(B, self.num_tokens, self.token_dim)

        dp = self.style_dp(speaker_idx)
        dp = dp.view(B, self.num_tokens, self.token_dim)

        return ttl, dp


class ReferenceEncoder(nn.Module):
    """
    Reference audio encoder for zero-shot voice cloning.

    Encodes a reference audio clip into style tokens.
    """

    def __init__(
        self,
        input_dim: int = 128,  # Mel bins
        hidden_dim: int = 256,
        num_tokens: int = 50,
        token_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        # Mel-spectrogram processing
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, hidden_dim))

        # Cross-attention to extract fixed-size style tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # Output projections
        self.ttl_proj = nn.Linear(hidden_dim, token_dim)
        self.dp_proj = nn.Linear(hidden_dim, token_dim)

    def forward(
        self,
        mel: torch.Tensor,
        mel_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode reference mel-spectrogram to style tokens.

        Args:
            mel: (B, T, n_mels) mel-spectrogram
            mel_mask: (B, T) mask for valid positions

        Returns:
            style_ttl: (B, num_tokens, token_dim)
            style_dp: (B, num_tokens, token_dim)
        """
        B = mel.shape[0]

        # Project input
        x = self.input_proj(mel)  # (B, T, hidden_dim)

        # Create attention mask
        if mel_mask is not None:
            # Convert to attention mask format (True = masked)
            attn_mask = ~mel_mask.bool()
        else:
            attn_mask = None

        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # Expand query tokens
        queries = self.query_tokens.expand(B, -1, -1)  # (B, num_tokens, hidden_dim)

        # Cross-attention to get fixed-size output
        style_tokens, _ = self.cross_attn(
            queries, x, x,
            key_padding_mask=attn_mask,
        )  # (B, num_tokens, hidden_dim)

        # Project to output dimension
        style_ttl = self.ttl_proj(style_tokens)  # (B, num_tokens, token_dim)
        style_dp = self.dp_proj(style_tokens)    # (B, num_tokens, token_dim)

        return style_ttl, style_dp


class HybridSpeakerEncoder(nn.Module):
    """
    Hybrid speaker encoder combining learned embeddings with reference encoder.

    Uses learned embeddings for known speakers and reference encoder for new speakers.
    """

    def __init__(
        self,
        num_known_speakers: int,
        num_tokens: int = 50,
        token_dim: int = 256,
        mel_dim: int = 128,
    ):
        super().__init__()

        self.learned_embeddings = LearnedSpeakerEmbedding(
            num_speakers=num_known_speakers,
            num_tokens=num_tokens,
            token_dim=token_dim,
        )

        self.reference_encoder = ReferenceEncoder(
            input_dim=mel_dim,
            num_tokens=num_tokens,
            token_dim=token_dim,
        )

    def forward(
        self,
        speaker_idx: Optional[torch.Tensor] = None,
        reference_mel: Optional[torch.Tensor] = None,
        reference_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get style tokens from either speaker ID or reference audio.

        Args:
            speaker_idx: (B,) speaker indices for known speakers
            reference_mel: (B, T, n_mels) reference mel-spectrogram
            reference_mask: (B, T) mask for valid mel positions

        Returns:
            style_ttl: (B, num_tokens, token_dim)
            style_dp: (B, num_tokens, token_dim)
        """
        if speaker_idx is not None:
            return self.learned_embeddings(speaker_idx)
        elif reference_mel is not None:
            return self.reference_encoder(reference_mel, reference_mask)
        else:
            raise ValueError("Must provide either speaker_idx or reference_mel")
