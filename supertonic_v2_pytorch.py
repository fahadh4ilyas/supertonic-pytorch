"""
SupertonicTTS v2 - PyTorch Reconstruction from ONNX Analysis

Reconstructed from Supertone/supertonic-2 ONNX models.
Producer: pytorch 2.8.0, Opset 19

Model Summary (from ONNX analysis):
- vocoder.onnx:           25.34M params
- vector_estimator.onnx:  33.02M params
- text_encoder.onnx:       6.79M params
- duration_predictor.onnx: 0.34M params
- Total:                  ~65.5M params

Key Architecture Insights from v2 ONNX:
- Latent dimension: 144 channels (24 × 6 temporal compression)
- Vocoder: 10 ConvNeXt blocks with dilations [1,2,4,1,2,4,1,1,1,1]
- Vector Estimator: 24 main blocks with 4 time injection points
- Text Encoder: 6 ConvNeXt + 4 self-attention + 2 cross-attention
- Duration Predictor: 6 ConvNeXt + 2 self-attention + MLP head

DISCLAIMER: This is a reconstruction for research purposes only.
Not official code from Supertone Inc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# ==============================================================================
# Common Modules
# ==============================================================================

class LayerNormChannelFirst(nn.Module):
    """LayerNorm for (B, C, L) tensors - transposes, normalizes, transposes back."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, C) -> norm -> (B, C, L)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class SymmetricPad1d(nn.Module):
    """Symmetric (edge) padding for 1D convolutions.

    ONNX uses symmetric padding: [0, 0, pad, 0, 0, pad] for 3D tensors.
    For kernel_size=5: pad_left=2, pad_right=2
    For kernel_size=7: pad_left=3, pad_right=3
    """

    def __init__(self, kernel_size: int, dilation: int = 1):
        super().__init__()
        # Symmetric padding to maintain same output size
        total_pad = (kernel_size - 1) * dilation
        self.pad_left = total_pad // 2
        self.pad_right = total_pad - self.pad_left

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Edge padding (replicate mode) - symmetric on both sides
        return F.pad(x, (self.pad_left, self.pad_right), mode='replicate')


class CausalPad1d(nn.Module):
    """Causal (left-only) padding for 1D convolutions.

    ONNX vocoder uses causal padding: [0, 0, pad, 0, 0, 0] for 3D tensors.
    For kernel_size=7: pad_left=6, pad_right=0
    """

    def __init__(self, kernel_size: int, dilation: int = 1):
        super().__init__()
        # Causal padding: all padding on the left
        self.pad_left = (kernel_size - 1) * dilation
        self.pad_right = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Edge padding (replicate mode) - causal (left only)
        return F.pad(x, (self.pad_left, self.pad_right), mode='replicate')


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt v2 Block for 1D sequences.

    Structure from ONNX:
    - Pad -> DepthwiseConv -> LayerNorm -> PWConv1 -> GELU -> PWConv2 -> gamma * x + residual

    Args:
        dim: Channel dimension (512 for vocoder/VF, 256 for text encoder, 64 for DP)
        intermediate_dim: FFN intermediate dimension (typically 4x dim)
        kernel_size: Depthwise conv kernel size (7 for vocoder, 5 for others)
        dilation: Dilation rate for depthwise conv
        causal: If True, use causal (left-only) padding (Vocoder). If False, use symmetric.
    """

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        causal: bool = False
    ):
        super().__init__()

        # Padding: causal for Vocoder, symmetric for VE/TextEncoder/DP
        if causal:
            self.pad = CausalPad1d(kernel_size, dilation)
        else:
            self.pad = SymmetricPad1d(kernel_size, dilation)

        # Depthwise convolution (groups = dim)
        self.dwconv = nn.Conv1d(
            dim, dim,
            kernel_size=kernel_size,
            groups=dim,
            dilation=dilation,
            bias=True
        )

        # LayerNorm (channel-first wrapper)
        self.norm = LayerNormChannelFirst(dim, eps=1e-6)

        # Pointwise convolutions (implemented as 1x1 conv)
        self.pwconv1 = nn.Conv1d(dim, intermediate_dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(intermediate_dim, dim, kernel_size=1)

        # Learnable scale parameter (gamma)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1) * 1e-6)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        residual = x

        # Depthwise conv with symmetric padding
        x = self.pad(x)
        x = self.dwconv(x)

        # Apply mask after dwconv if provided (VE pattern)
        if mask is not None:
            x = x * mask

        # LayerNorm
        x = self.norm(x)

        # Feedforward with GELU
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)

        # Scale and residual
        out = residual + self.gamma * x

        # Apply mask to output if provided (VE pattern)
        if mask is not None:
            out = out * mask

        return out


# ==============================================================================
# Vocoder (25.34M params)
# ==============================================================================

class Vocoder(nn.Module):
    """
    Vocoder (Latent Decoder) from SupertonicTTS v2.

    Input: latent [B, 144, L] (normalized)
    Output: waveform [B, 1, L * hop_length]

    Architecture from ONNX:
    - Input: 144-dim latent (24 × 6 temporal compression)
    - Denormalize using learned mean/std
    - Embed: Conv1d(24, 512, k=7)
    - 10 ConvNeXt blocks with dilations [1, 2, 4, 1, 2, 4, 1, 1, 1, 1]
    - BatchNorm -> Head Conv(512, 2048, k=3) -> PReLU -> Conv(2048, 512, k=1)
    """

    def __init__(self, latent_channels: int = 24, hidden_dim: int = 512):
        super().__init__()

        # Normalization parameters (learned during training)
        self.register_buffer('normalizer_scale', torch.tensor(1.0))
        self.latent_mean = nn.Parameter(torch.zeros(1, latent_channels, 1))
        self.latent_std = nn.Parameter(torch.ones(1, latent_channels, 1))

        # Temporal factor for latent reshape
        self.temporal_factor = 6  # 144 / 24

        # Input embedding with causal padding
        self.embed_pad = CausalPad1d(7, dilation=1)
        self.embed = nn.Conv1d(latent_channels, hidden_dim, kernel_size=7)

        # 10 ConvNeXt blocks with specific dilation pattern (causal padding for Vocoder)
        dilations = [1, 2, 4, 1, 2, 4, 1, 1, 1, 1]
        self.convnext = nn.ModuleList([
            ConvNeXtBlock(hidden_dim, hidden_dim * 4, kernel_size=7, dilation=d, causal=True)
            for d in dilations
        ])

        # Final normalization (BatchNorm from ONNX)
        self.final_norm = nn.BatchNorm1d(hidden_dim)

        # Output head
        self.head_pad = CausalPad1d(3, dilation=1)
        self.head_layer1 = nn.Conv1d(hidden_dim, 2048, kernel_size=3)
        self.head_act = nn.PReLU(num_parameters=1)
        self.head_layer2 = nn.Conv1d(2048, hidden_dim, kernel_size=1, bias=False)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent: [B, 144, L] normalized latent representation

        Returns:
            waveform: [B, L * temporal_factor * 512] flattened audio samples
        """
        B, C, L = latent.shape

        # Denormalize
        x = latent / self.normalizer_scale

        # Reshape from 144 to 24 channels (unpack temporal compression)
        # [B, 144, L] -> [B, 24, 6, L] -> [B, 24, 6*L]
        x = x.view(B, 24, self.temporal_factor, L)
        x = x.permute(0, 1, 3, 2).contiguous()  # [B, 24, L, 6]
        x = x.view(B, 24, -1)  # [B, 24, L*6]

        # Apply learned mean/std
        x = x * self.latent_std + self.latent_mean

        # Embed
        x = self.embed_pad(x)
        x = self.embed(x)

        # ConvNeXt blocks
        for block in self.convnext:
            x = block(x)

        # Final norm and head
        x = self.final_norm(x)
        x = self.head_pad(x)
        x = self.head_layer1(x)
        x = self.head_act(x)
        x = self.head_layer2(x)  # [B, 512, T]

        # Transpose and reshape to match ONNX output: [B, T*512]
        x = x.transpose(1, 2)  # [B, T, 512]
        x = x.reshape(B, -1)  # [B, T*512]

        return x


# ==============================================================================
# Time Encoder for Vector Estimator
# ==============================================================================

class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding with MLP projection.

    From ONNX: 64-dim sinusoidal -> MLP(64, 256, 64) -> project to 512
    """

    def __init__(self, dim: int = 64, hidden_dim: int = 256, out_dim: int = 512):
        super().__init__()
        self.dim = dim

        # MLP: dim -> hidden -> dim -> out
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [B] timestep values in [0, 1]
        Returns:
            [B, dim] time embeddings
        """
        device = t.device
        half_dim = self.dim // 2

        # Sinusoidal embedding (ONNX multiplies t by 1000 first)
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = (t[:, None] * 1000) * emb[None, :]  # ONNX uses t * 1000 * freq
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)

        return self.mlp(emb)


# ==============================================================================
# Attention Modules
# ==============================================================================

class RoPEAttention(nn.Module):
    """
    Cross-attention with Rotary Position Embedding (RoPE).

    Used in Vector Estimator for cross-attention from latent to text_emb.

    ONNX structure:
    - W_query: query_dim -> attn_dim (512 -> 256)
    - W_key: context_dim -> attn_dim (256 -> 256)
    - W_value: context_dim -> attn_dim
    - out_fc: attn_dim -> query_dim (256 -> 512)
    """

    def __init__(
        self,
        query_dim: int = 512,
        context_dim: int = 256,
        attn_dim: int = 256,
        head_dim: int = 64,
        max_seq_len: int = 1000
    ):
        super().__init__()
        self.query_dim = query_dim
        self.context_dim = context_dim
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.n_heads = attn_dim // head_dim
        # ONNX uses attn_dim for scaling, not head_dim
        self.scale = attn_dim ** -0.5

        # Query from latent features
        self.W_query = nn.Linear(query_dim, attn_dim)

        # Key/Value from context
        self.W_key = nn.Linear(context_dim, attn_dim)
        self.W_value = nn.Linear(context_dim, attn_dim)

        # Output projection
        self.out_fc = nn.Linear(attn_dim, query_dim)

        # RoPE parameters
        theta = 10000.0 ** (-torch.arange(0, head_dim // 2).float() / (head_dim // 2))
        self.register_buffer('theta', theta)

        # Precompute position indices
        increments = torch.arange(max_seq_len).unsqueeze(0).unsqueeze(-1)
        self.register_buffer('increments', increments)

    def apply_rope(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Apply rotary position embedding.

        ONNX normalizes positions to [0, 1) range: pos_normalized = pos / seq_len
        Then computes angles = pos_normalized * theta
        """
        B, H, L, D = x.shape

        # Get position indices and normalize by sequence length (ONNX behavior)
        pos = self.increments[:, :seq_len, :].float()  # [1, L, 1]
        pos_normalized = pos / seq_len  # Normalize to [0, 1) range
        angles = pos_normalized * self.theta  # [1, L, D//2]

        # Split into pairs and rotate
        x1, x2 = x[..., :D//2], x[..., D//2:]
        cos = angles.cos().unsqueeze(0)  # [1, 1, L, D//2]
        sin = angles.sin().unsqueeze(0)

        x_rotated = torch.cat([
            x1 * cos - x2 * sin,
            x2 * cos + x1 * sin
        ], dim=-1)

        return x_rotated

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, L] query features
            context: [B, L_ctx, C_ctx] key/value features (if None, self-attention)
            mask: [B, 1, L] query mask (for output masking)
            context_mask: [B, 1, L_ctx] key/value mask (for attention masking)
        """
        B, C, L = x.shape

        # Transpose for attention
        x_t = x.transpose(1, 2)  # [B, L, C]

        # Query
        q = self.W_query(x_t)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, L, D]

        # Key/Value
        if context is None:
            context = x_t

        k = self.W_key(context)
        v = self.W_value(context)

        L_ctx = context.shape[1]
        k = k.view(B, L_ctx, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L_ctx, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to queries and keys
        q = self.apply_rope(q, L)
        k = self.apply_rope(k, L_ctx)

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if context_mask is not None:
            # Expand context_mask for attention [B, 1, L_ctx] -> [B, 1, 1, L_ctx]
            mask_expanded = context_mask.unsqueeze(1)
            scores = scores.masked_fill(mask_expanded == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        # Reshape and project (attention output is attn_dim, not query_dim)
        out = out.transpose(1, 2).contiguous().view(B, L, self.attn_dim)
        out = self.out_fc(out)

        # Apply output mask if provided
        result = out.transpose(1, 2)  # [B, query_dim, L]
        if mask is not None:
            result = result * mask
        return result


class RelPosAttention(nn.Module):
    """
    Self-Attention with Relative Position Embeddings.

    Used in TextEncoder for self-attention with local relative position bias.

    ONNX structure:
    - conv_q, conv_k, conv_v, conv_o: Conv1d(dim, dim, 1) with bias
    - emb_rel_k, emb_rel_v: [1, rel_window, head_dim] relative position embeddings
    """

    def __init__(
        self,
        dim: int = 256,
        head_dim: int = 64,
        rel_window: int = 9
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = dim // head_dim  # 4 heads for dim=256
        self.scale = head_dim ** -0.5
        self.rel_window = rel_window
        self.half_window = rel_window // 2  # 4 for window=9

        # Conv1d projections (from ONNX)
        self.conv_q = nn.Conv1d(dim, dim, 1)
        self.conv_k = nn.Conv1d(dim, dim, 1)
        self.conv_v = nn.Conv1d(dim, dim, 1)
        self.conv_o = nn.Conv1d(dim, dim, 1)

        # Relative position embeddings [1, rel_window, head_dim]
        self.emb_rel_k = nn.Parameter(torch.randn(1, rel_window, head_dim) * 0.02)
        self.emb_rel_v = nn.Parameter(torch.randn(1, rel_window, head_dim) * 0.02)

    def _get_relative_embeddings(self, emb: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Extract relative position embeddings for each position.

        For position i, gets embeddings for positions [i-half_window, i+half_window].
        Pads with zeros for positions outside the window.

        Returns: [1, seq_len, seq_len, head_dim]
        """
        # Pad embeddings for positions outside window
        # Need max(0, seq_len - 1 - half_window) zeros at start
        # Need max(0, seq_len - 1 - half_window) zeros at end
        pad_left = max(0, seq_len - 1 - self.half_window)
        pad_right = max(0, seq_len - 1 - self.half_window)

        # Pad: [1, rel_window, head_dim] -> [1, rel_window + pad, head_dim]
        padded = F.pad(emb, (0, 0, pad_left, pad_right), mode='constant', value=0)

        # For each query position i, extract embeddings for key positions
        # Using gather/unfold-like operation
        # Result shape: [seq_len, seq_len, head_dim]
        result = []
        for i in range(seq_len):
            # Position in padded tensor: i maps to pad_left + half_window - relative_offset
            # For key position j relative to query i: offset = j - i
            # range: [-half_window, seq_len - 1 - i] clamped to window
            row = []
            for j in range(seq_len):
                rel_pos = j - i  # relative position
                # Clamp to window
                if rel_pos < -self.half_window or rel_pos > self.half_window:
                    row.append(torch.zeros(self.head_dim, device=emb.device, dtype=emb.dtype))
                else:
                    idx = rel_pos + self.half_window
                    row.append(emb[0, idx])
            result.append(torch.stack(row, dim=0))

        return torch.stack(result, dim=0).unsqueeze(0)  # [1, L, L, D]

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, L] input features
            mask: [B, 1, L] attention mask
        Returns:
            [B, C, L] output features
        """
        B, C, L = x.shape

        # Project Q, K, V using Conv1d
        q = self.conv_q(x)  # [B, C, L]
        k = self.conv_k(x)  # [B, C, L]
        v = self.conv_v(x)  # [B, C, L]

        # Reshape for multi-head attention: [B, C, L] -> [B, H, L, D]
        q = q.view(B, self.n_heads, self.head_dim, L).permute(0, 1, 3, 2)  # [B, H, L, D]
        k = k.view(B, self.n_heads, self.head_dim, L).permute(0, 1, 3, 2)  # [B, H, L, D]
        v = v.view(B, self.n_heads, self.head_dim, L).permute(0, 1, 3, 2)  # [B, H, L, D]

        # Scale query
        q = q * self.scale

        # Content-based attention scores: [B, H, L, L]
        scores_content = torch.matmul(q, k.transpose(-2, -1))

        # Relative position key scores
        # Get relative embeddings: [1, L, L, D]
        rel_k = self._get_relative_embeddings(self.emb_rel_k, L)
        # q: [B, H, L, D], rel_k: [1, L, L, D] -> [B, H, L, L]
        scores_rel = torch.einsum('bhld,alcd->bhlc', q, rel_k)

        # Combined attention scores
        scores = scores_content + scores_rel

        # Apply mask if provided
        if mask is not None:
            # mask: [B, 1, L] -> [B, 1, 1, L]
            mask_expanded = mask.unsqueeze(2)
            scores = scores.masked_fill(mask_expanded == 0, -1e9)

        attn = F.softmax(scores, dim=-1)

        # Content-based values: [B, H, L, D]
        out_content = torch.matmul(attn, v)

        # Relative position value contribution
        rel_v = self._get_relative_embeddings(self.emb_rel_v, L)  # [1, L, L, D]
        out_rel = torch.einsum('bhlc,alcd->bhld', attn, rel_v)

        # Combined output
        out = out_content + out_rel

        # Reshape: [B, H, L, D] -> [B, C, L]
        out = out.permute(0, 1, 3, 2).contiguous().view(B, C, L)

        # Output projection
        out = self.conv_o(out)

        return out


class CrossAttention(nn.Module):
    """
    Cross-attention for VectorEstimator style attention.

    Key insight from ONNX analysis:
    - W_key operates on a PRECOMPUTED constant (/Expand_output_0), NOT style_ttl
    - W_value operates on style_ttl
    - W_query operates on the query features

    The precomputed K context is a learned "style key" (shape [1, 50, 256])
    that is tiled to match batch size.

    All 4 CrossAttention blocks share the same precomputed K context constant.
    """

    def __init__(
        self,
        query_dim: int = 512,
        context_dim: int = 256,
        attn_dim: int = 256,
        head_dim: int = 128  # Default to 128 for 2 heads
    ):
        super().__init__()
        self.head_dim = head_dim
        self.half_dim = attn_dim // 2  # 128 for attn_dim=256
        self.n_heads = attn_dim // head_dim  # 2
        # ONNX uses attn_dim for scaling: 1/sqrt(256) = 1/16
        self.scale = attn_dim ** -0.5
        self.attn_dim = attn_dim

        self.W_query = nn.Linear(query_dim, attn_dim)
        self.W_key = nn.Linear(context_dim, attn_dim)
        self.W_value = nn.Linear(context_dim, attn_dim)
        self.out_fc = nn.Linear(attn_dim, query_dim)

        # Precomputed K context - loaded from ONNX /Expand_output_0
        # Shape: [1, 50, 256] - shared across all CrossAttention blocks
        self.register_buffer('k_context', torch.zeros(1, 50, context_dim))

        # NOTE: Norm is external in VectorEstimator (not here)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, C, L] query features (already normalized externally)
            context: [B, L_ctx, C_ctx] value features (style_ttl: [B, 50, 256])
            mask: [B, 1, L] mask

        ONNX computation flow (main_blocks.5):
        1. Q = W_query(x) -> Split[axis=2] into [B, L, 128] x 2 -> Stack[axis=0] -> [2, B, L, 128]
        2. K = W_key(k_context) -> Split -> Stack -> Transpose -> Tanh -> [2, B, 128, L_ctx]
           NOTE: K uses precomputed k_context, NOT style_ttl!
        3. V = W_value(context) -> Split -> Stack -> [2, B, L_ctx, 128]
        4. scores = Q @ K_tanh / 16 -> [2, B, L, L_ctx]
        5. attn = softmax(scores)
        6. out = attn @ V -> [2, B, L, 128]
        7. Split and Concat -> [B, L, 256]
        8. out_fc -> [B, L, 512]
        """
        B, C, L = x.shape
        x_t = x.transpose(1, 2)  # [B, L, C]
        L_ctx = context.shape[1]  # 50

        # Query: [B, L, 512] -> [B, L, 256] -> Split -> Stack -> [2, B, L, 128]
        q = self.W_query(x_t)  # [B, L, 256]
        q0, q1 = q.split(self.half_dim, dim=-1)  # each [B, L, 128]
        q = torch.stack([q0, q1], dim=0)  # [2, B, L, 128]

        # Key: Use precomputed k_context (NOT style_ttl!)
        # k_context: [1, 50, 256] -> tile to [B, 50, 256]
        k_input = self.k_context.expand(B, -1, -1)  # [B, 50, 256]
        k = self.W_key(k_input)  # [B, L_ctx, 256]
        k0, k1 = k.split(self.half_dim, dim=-1)  # each [B, L_ctx, 128]
        k = torch.stack([k0, k1], dim=0)  # [2, B, L_ctx, 128]
        k = k.transpose(2, 3)  # [2, B, 128, L_ctx]
        k = torch.tanh(k)  # [2, B, 128, L_ctx]

        # Value: Use style_ttl (context) for V
        # [B, L_ctx, 256] -> Split -> Stack -> [2, B, L_ctx, 128]
        v = self.W_value(context)  # [B, L_ctx, 256]
        v0, v1 = v.split(self.half_dim, dim=-1)  # each [B, L_ctx, 128]
        v = torch.stack([v0, v1], dim=0)  # [2, B, L_ctx, 128]

        # Attention scores: Q @ K_tanh = [2, B, L, 128] @ [2, B, 128, L_ctx] = [2, B, L, L_ctx]
        scores = torch.matmul(q, k) * self.scale  # [2, B, L, L_ctx]

        # Softmax
        attn = F.softmax(scores, dim=-1)  # [2, B, L, L_ctx]

        # Apply mask after softmax (ONNX uses Where operation)
        if mask is not None:
            # mask: [B, 1, L] -> [1, B, L, 1] for broadcasting
            mask_expanded = mask.transpose(1, 2).unsqueeze(0)  # [1, B, L, 1]
            attn = attn * mask_expanded

        # Output: attn @ V = [2, B, L, L_ctx] @ [2, B, L_ctx, 128] = [2, B, L, 128]
        out = torch.matmul(attn, v)  # [2, B, L, 128]

        # Split and concat: [2, B, L, 128] -> Split at dim 0 -> Concat at dim -1 -> [B, L, 256]
        out0, out1 = out[0], out[1]  # each [B, L, 128]
        out = torch.cat([out0, out1], dim=-1)  # [B, L, 256]

        # Output projection and transpose back
        out = self.out_fc(out)  # [B, L, 512]
        out = out.transpose(1, 2)  # [B, 512, L]

        return out  # No residual here - handled by caller  # No residual here - handled by caller


class SpeechPromptedAttention(nn.Module):
    """
    Speech-Prompted Cross-Attention for TextEncoder.

    Different from CrossAttention in VectorEstimator:
    - Uses W_value for combined K+V (split in half)
    - Applies tanh to K
    - No separate W_key

    ONNX structure:
    - W_query: Linear(256, 256)
    - W_value: Linear(256, 256) - output split into K and V
    - out_fc: Linear(256, 256)
    """

    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2  # 128 - for K and V each

        # Query from text
        self.W_query = nn.Linear(dim, dim)

        # Combined K+V from style_ttl
        self.W_value = nn.Linear(dim, dim)

        # Output projection
        self.out_fc = nn.Linear(dim, dim)

        # Precomputed tanh(K).T constant - will be loaded from ONNX
        # Shape: [2, 1, 128, 50] - baked in for specific voice style
        self.register_buffer('tanh_k_constant', None)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, C] query features (transposed from [B, C, L])
            context: [B, L_ctx, C_ctx] key/value features (style_ttl: [B, 50, 256])
            mask: [B, 1, L] mask

        ONNX computation flow:
        1. Q = W_query(x) -> Split[axis=2] into [B, L, 128] x 2 -> Stack[axis=0] -> [2, B, L, 128]
        2. KV = W_value(context) -> Split into K[B, 50, 128], V[B, 50, 128]
        3. tanh_K is precomputed constant [2, 1, 128, 50]
        4. scores = Q @ tanh_K / sqrt(128) -> [2, B, L, 50]
        5. attn = softmax(scores) with mask
        6. V_stacked = Stack[K, V] on axis 0 -> [2, B, 50, 128]
        7. out = attn @ V_stacked -> [2, B, L, 128]
        8. Split and Concat on last dim -> [B, L, 256]
        9. out_fc(out)
        """
        B, L, C = x.shape
        L_ctx = context.shape[1]  # 50

        # Query: [B, L, 256] -> Split into 2 parts -> Stack -> [2, B, L, 128]
        q = self.W_query(x)  # [B, L, 256]
        q0, q1 = q.split(self.half_dim, dim=-1)  # each [B, L, 128]
        q = torch.stack([q0, q1], dim=0)  # [2, B, L, 128]

        # Combined K+V from context
        kv = self.W_value(context)  # [B, L_ctx, 256]
        k, v = kv.split(self.half_dim, dim=-1)  # each [B, L_ctx, 128]

        # For attention scores, use precomputed tanh_K if available
        if self.tanh_k_constant is not None:
            # Use precomputed tanh(K).T constant [2, 1, 128, 50]
            tanh_k_t = self.tanh_k_constant
        else:
            # Compute dynamically: tanh(K) then transpose
            k_tanh = torch.tanh(k)  # [B, L_ctx, 128]
            k_tanh_t = k_tanh.transpose(1, 2)  # [B, 128, L_ctx]
            # Stack for 2-way attention
            tanh_k_t = torch.stack([k_tanh_t, k_tanh_t], dim=0)  # [2, B, 128, L_ctx]

        # Attention scores: Q @ tanh_K = [2, B, L, 128] @ [2, B, 128, 50] = [2, B, L, 50]
        # Scale by 1/sqrt(256) = 1/16 = 0.0625 (ONNX uses 16.0 as divisor)
        scale = self.dim ** -0.5  # 1/sqrt(256) = 1/16
        scores = torch.matmul(q, tanh_k_t) * scale  # [2, B, L, L_ctx]

        # Apply softmax
        attn = F.softmax(scores, dim=-1)  # [2, B, L, L_ctx]

        # Apply mask after softmax (as shown in ONNX: Where operation)
        if mask is not None:
            # mask: [B, 1, L] -> [1, B, L, 1] for broadcasting
            mask_expanded = mask.transpose(1, 2).unsqueeze(0)  # [1, B, L, 1]
            # Where(mask == 0, 0, attn) - zero out masked positions
            attn = attn * mask_expanded

        # Stack K and V for output computation: [2, B, L_ctx, 128]
        # In ONNX, Concat_2 stacks split K and split V (Unsqueeze_4 and Unsqueeze_5)
        kv_stacked = torch.stack([k, v], dim=0)  # [2, B, L_ctx, 128]

        # Output: attn @ KV = [2, B, L, L_ctx] @ [2, B, L_ctx, 128] = [2, B, L, 128]
        out = torch.matmul(attn, kv_stacked)  # [2, B, L, 128]

        # Split and concat: [2, B, L, 128] -> Split at dim 0 -> Concat at dim -1 -> [B, L, 256]
        out0, out1 = out[0], out[1]  # each [B, L, 128]
        out = torch.cat([out0, out1], dim=-1)  # [B, L, 256]

        # Output projection
        out = self.out_fc(out)  # [B, L, 256]

        return out


# ==============================================================================
# Vector Estimator (33.02M params)
# ==============================================================================

class VectorEstimator(nn.Module):
    """
    Vector Field Estimator for Flow Matching.

    Inputs from ONNX:
    - noisy_latent: [B, 144, L]
    - text_emb: [B, 256, L_text]
    - style_ttl: [B, 50, 256]
    - latent_mask: [B, 1, L]
    - text_mask: [B, 1, L_text]
    - current_step: [B]
    - total_step: [B]

    Output: denoised_latent [B, 144, L]

    Architecture from ONNX (24 main_blocks):
    - proj_in: Conv1d(144, 512)
    - main_blocks.0: 4 ConvNeXt with dilations [1, 2, 4, 8]
    - main_blocks.1: Time injection (Linear 64->512)
    - main_blocks.2: ConvNeXt
    - main_blocks.3: RoPE Self-Attention
    - main_blocks.4: ConvNeXt
    - main_blocks.5: Cross-Attention to text
    - ... (repeating pattern with 4 time injections total)
    - proj_out: Conv1d(512, 144)
    """

    def __init__(
        self,
        latent_dim: int = 144,
        hidden_dim: int = 512,
        text_dim: int = 256,
        style_dim: int = 256,
        n_style_tokens: int = 50
    ):
        super().__init__()

        # Input projection (no bias in ONNX)
        self.proj_in = nn.Conv1d(latent_dim, hidden_dim, kernel_size=1, bias=False)

        # Time encoder
        self.time_encoder = SinusoidalTimeEmbedding(dim=64, hidden_dim=256, out_dim=64)

        # Time injection layers (4 total, at blocks 1, 7, 13, 19)
        self.time_proj = nn.ModuleList([
            nn.Linear(64, hidden_dim) for _ in range(4)
        ])

        # Main blocks
        self.main_blocks = nn.ModuleList()

        # Block pattern (repeats 4 times):
        # 0: 4x ConvNeXt dilated [1,2,4,8]
        # 1: time injection
        # 2: ConvNeXt
        # 3: RoPE cross-attention to TEXT_EMB (attn) + norm
        # 4: ConvNeXt
        # 5: Cross-attention to STYLE_TTL (attention) + norm

        for group in range(4):
            # 4x Dilated ConvNeXt
            dilated_convs = nn.Sequential(*[
                ConvNeXtBlock(hidden_dim, hidden_dim * 2, kernel_size=5, dilation=d)
                for d in [1, 2, 4, 8]
            ])
            self.main_blocks.append(dilated_convs)

            # ConvNeXt
            self.main_blocks.append(ConvNeXtBlock(hidden_dim, hidden_dim * 2, kernel_size=5))

            # RoPE Cross-Attention to text_emb + Norm
            self.main_blocks.append(RoPEAttention(
                query_dim=hidden_dim,  # 512
                context_dim=text_dim,   # 256
                attn_dim=text_dim,      # 256
                head_dim=64
            ))
            self.main_blocks.append(LayerNormChannelFirst(hidden_dim))

            # ConvNeXt
            self.main_blocks.append(ConvNeXtBlock(hidden_dim, hidden_dim * 2, kernel_size=5))

            # Cross-Attention to style_ttl + Norm
            self.main_blocks.append(CrossAttention(
                query_dim=hidden_dim,   # 512
                context_dim=style_dim,   # 256
                attn_dim=style_dim,      # 256
                head_dim=128             # ONNX uses 2 heads with head_dim=128
            ))
            self.main_blocks.append(LayerNormChannelFirst(hidden_dim))

        # Last ConvNeXt blocks (4 blocks with dilation=1)
        self.last_convnext = nn.Sequential(*[
            ConvNeXtBlock(hidden_dim, hidden_dim * 2, kernel_size=5, dilation=1)
            for _ in range(4)
        ])

        # Output projection (no bias in ONNX)
        self.proj_out = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1, bias=False)

    def forward(
        self,
        noisy_latent: torch.Tensor,
        text_emb: torch.Tensor,
        style_ttl: torch.Tensor,
        latent_mask: torch.Tensor,
        text_mask: torch.Tensor,
        current_step: torch.Tensor,
        total_step: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            noisy_latent: [B, 144, L]
            text_emb: [B, 256, L_text]
            style_ttl: [B, 50, 256]
            latent_mask: [B, 1, L]
            text_mask: [B, 1, L_text]
            current_step: [B] current diffusion step
            total_step: [B] total diffusion steps
        """
        # Normalize step to [0, 1]
        t = current_step / total_step.clamp(min=1)

        # Time embedding
        t_emb = self.time_encoder(t)  # [B, 64]

        # Input projection
        x = self.proj_in(noisy_latent) * latent_mask

        # Prepare text context
        text_context = text_emb.transpose(1, 2)  # [B, L_text, 256]

        # Process through main blocks
        time_idx = 0
        block_idx = 0

        for group in range(4):
            # 4x Dilated ConvNeXt (iterate through Sequential individually to pass mask)
            for conv_block in self.main_blocks[block_idx]:
                x = conv_block(x, mask=latent_mask)
            block_idx += 1

            # Time injection
            x = x + self.time_proj[time_idx](t_emb).unsqueeze(-1)
            time_idx += 1

            # ConvNeXt (single block, pass mask)
            x = self.main_blocks[block_idx](x, mask=latent_mask)
            block_idx += 1

            # RoPE Cross-Attention to text_emb + Norm
            x = x + self.main_blocks[block_idx](x, context=text_context, mask=latent_mask, context_mask=text_mask)
            x = self.main_blocks[block_idx + 1](x) * latent_mask
            block_idx += 2

            # ConvNeXt (pass mask)
            x = self.main_blocks[block_idx](x, mask=latent_mask)
            block_idx += 1

            # Cross-Attention to style_ttl + Norm (post-norm like ONNX)
            # ONNX: x * mask -> CrossAttn -> residual add -> Norm
            x = x + self.main_blocks[block_idx](x * latent_mask, context=style_ttl, mask=latent_mask)
            x = self.main_blocks[block_idx + 1](x) * latent_mask
            block_idx += 2

        # Last ConvNeXt blocks (iterate through Sequential individually to pass mask)
        for conv_block in self.last_convnext:
            x = conv_block(x, mask=latent_mask)

        # Output projection
        v_pred = self.proj_out(x) * latent_mask

        return v_pred


# ==============================================================================
# Text Encoder (6.79M params)
# ==============================================================================

class TextEncoder(nn.Module):
    """
    Text Encoder from SupertonicTTS v2.

    Inputs:
    - text_ids: [B, L] character indices (vocab_size=163)
    - style_ttl: [B, 50, 256] speaker embedding
    - text_mask: [B, 1, L]

    Output: text_emb [B, 256, L]

    Architecture from ONNX:
    - Embedding(163, 256)
    - 6 ConvNeXt blocks (256, 1024, k=5)
    - 4 Self-Attention encoder layers with relative position embeddings
    - 2 Speech-Prompted (Cross) Attention to style_ttl
    - Final norm (no proj_out)
    """

    def __init__(
        self,
        vocab_size: int = 163,
        embed_dim: int = 256,
        hidden_dim: int = 1024,
        n_style_tokens: int = 50,
        style_dim: int = 256
    ):
        super().__init__()

        # Text embedding
        self.text_embedder = nn.Embedding(vocab_size, embed_dim)

        # 6 ConvNeXt blocks
        self.convnext = nn.ModuleList([
            ConvNeXtBlock(embed_dim, hidden_dim, kernel_size=5)
            for _ in range(6)
        ])

        # 4 Self-Attention encoder layers with relative position embeddings
        # ONNX structure: conv_q/k/v/o + emb_rel_k/v + norm_layers_1 + ffn + norm_layers_2
        self.attn_layers = nn.ModuleList()
        self.attn_norms1 = nn.ModuleList()  # norm_layers_1
        self.attn_norms2 = nn.ModuleList()  # norm_layers_2
        self.attn_ffn = nn.ModuleList()

        for _ in range(4):
            # Conv1d-based self-attention (from ONNX)
            self.attn_layers.append(RelPosAttention(embed_dim, head_dim=64, rel_window=9))
            self.attn_norms1.append(LayerNormChannelFirst(embed_dim))
            self.attn_ffn.append(nn.Sequential(
                nn.Conv1d(embed_dim, hidden_dim, 1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, embed_dim, 1)
            ))
            self.attn_norms2.append(LayerNormChannelFirst(embed_dim))

        # 2 Speech-Prompted (Cross) Attention layers
        # ONNX uses combined W_value for K+V, with tanh on K
        # Uses 2-way split attention (not multi-head) with precomputed tanh constants
        self.speech_prompted_attn = nn.ModuleList([
            SpeechPromptedAttention(embed_dim)
            for _ in range(2)
        ])

        # Single final norm (speech_prompted_text_encoder.norm in ONNX)
        self.out_norm = LayerNormChannelFirst(embed_dim)

    def forward(
        self,
        text_ids: torch.Tensor,
        style_ttl: torch.Tensor,
        text_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            text_ids: [B, L] character indices
            style_ttl: [B, 50, 256] speaker embedding
            text_mask: [B, 1, L]
        """
        # Embed text
        x = self.text_embedder(text_ids)  # [B, L, 256]
        x = x.transpose(1, 2) * text_mask  # [B, 256, L]

        # ConvNeXt stack
        for block in self.convnext:
            x = block(x) * text_mask

        # Save ConvNeXt output for skip connection to speech_prompted attention
        convnext_out = x  # [B, 256, L]

        # Self-Attention encoder
        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers, self.attn_norms1, self.attn_ffn, self.attn_norms2
        ):
            # Self-attention with residual
            residual = x
            x = attn(x, mask=text_mask)
            x = residual + x
            x = norm1(x) * text_mask

            # FFN with residual
            residual = x
            x = ffn(x) * text_mask
            x = residual + x
            x = norm2(x) * text_mask

        # Skip connection: Add ConvNeXt output to Self-Attention output
        # ONNX: Add(attn_encoder/Mul_2_output_0, convnext.5/Mul_3_output_0)
        x = x + convnext_out  # [B, 256, L]
        x = x * text_mask  # Apply mask after skip connection

        # Speech-Prompted Cross-Attention
        # Transpose to [B, L, C] for SpeechPromptedAttention
        x = x.transpose(1, 2)  # [B, L, 256]

        # Save as shared residual for BOTH attention layers
        # ONNX: Both attention residuals use Transpose_output_0
        shared_residual = x  # [B, L, 256]

        # Attention 1: Add_output_0 = attention1/Mul_output_0 + Transpose_output_0
        attn1_out = self.speech_prompted_attn[0](x, context=style_ttl, mask=text_mask)
        attn1_out = attn1_out * text_mask.transpose(1, 2)
        x = shared_residual + attn1_out  # This is Add_output_0

        # Attention 2 uses Add_output_0 as input, but still adds Transpose_output_0 as residual
        # Add_1_output_0 = attention2/Mul_output_0 + Transpose_output_0
        attn2_out = self.speech_prompted_attn[1](x, context=style_ttl, mask=text_mask)
        attn2_out = attn2_out * text_mask.transpose(1, 2)
        x = shared_residual + attn2_out  # This is Add_1_output_0

        # Transpose back and apply final norm
        x = x.transpose(1, 2)  # [B, 256, L]
        x = self.out_norm(x) * text_mask

        return x


# ==============================================================================
# Duration Predictor (0.34M params)
# ==============================================================================

class DurationPredictor(nn.Module):
    """
    Duration Predictor from SupertonicTTS v2.

    Inputs:
    - text_ids: [B, L] character indices
    - style_dp: [B, 8, 16] duration/prosody style (128 total)
    - text_mask: [B, 1, L]

    Output: duration [B] predicted speech duration

    Architecture from ONNX:
    - Embedding(163, 64)
    - Prepend learnable sentence token
    - 6 ConvNeXt blocks (64, 256, k=5)
    - 2 Self-Attention layers with relative position embeddings
    - Output projection
    - MLP head: [64 + 128] -> 128 -> 1
    """

    def __init__(
        self,
        vocab_size: int = 163,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        style_dim: int = 128  # 8 * 16 flattened
    ):
        super().__init__()

        # Text embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Learnable sentence token
        self.sentence_token = nn.Parameter(torch.randn(1, embed_dim, 1))

        # 6 ConvNeXt blocks (BEFORE attention)
        self.convnext = nn.ModuleList([
            ConvNeXtBlock(embed_dim, hidden_dim, kernel_size=5)
            for _ in range(6)
        ])

        # 2 Self-Attention layers with relative position embeddings
        # n_heads=2, head_dim=32, window_size=9
        self.n_heads = 2
        self.head_dim = embed_dim // self.n_heads  # 32
        self.window_size = 9  # Relative position window

        self.attn_layers = nn.ModuleList()
        self.attn_norms1 = nn.ModuleList()
        self.attn_ffn = nn.ModuleList()
        self.attn_norms2 = nn.ModuleList()
        # Store relative position embeddings as ParameterLists (separate from ModuleDict)
        self.attn_emb_rel_k = nn.ParameterList()
        self.attn_emb_rel_v = nn.ParameterList()

        for _ in range(2):
            self.attn_layers.append(nn.ModuleDict({
                'conv_q': nn.Conv1d(embed_dim, embed_dim, 1),
                'conv_k': nn.Conv1d(embed_dim, embed_dim, 1),
                'conv_v': nn.Conv1d(embed_dim, embed_dim, 1),
                'conv_o': nn.Conv1d(embed_dim, embed_dim, 1),
            }))
            self.attn_emb_rel_k.append(nn.Parameter(torch.randn(1, self.window_size, self.head_dim)))
            self.attn_emb_rel_v.append(nn.Parameter(torch.randn(1, self.window_size, self.head_dim)))
            self.attn_norms1.append(LayerNormChannelFirst(embed_dim))
            self.attn_ffn.append(nn.Sequential(
                nn.Conv1d(embed_dim, hidden_dim, 1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, embed_dim, 1)
            ))
            self.attn_norms2.append(LayerNormChannelFirst(embed_dim))

        # Output projection (no bias in ONNX)
        self.proj_out = nn.Conv1d(embed_dim, embed_dim, 1, bias=False)

        # Duration prediction MLP
        # Input: 64 (text) + 128 (style) = 192
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + style_dim, 128),
            nn.PReLU(num_parameters=1),
            nn.Linear(128, 1)
        )

    def _get_relative_embeddings(self, emb: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Extract relative position embeddings for each position.

        For position i, gets embeddings for positions [i-half_window, i+half_window].
        Positions outside the window get zeros.

        Args:
            emb: [1, window_size, head_dim] relative position embeddings
            seq_len: sequence length

        Returns: [seq_len, seq_len, head_dim]
        """
        half_window = self.window_size // 2

        result = []
        for i in range(seq_len):
            row = []
            for j in range(seq_len):
                rel_pos = j - i  # relative position
                # Only use embeddings within window
                if rel_pos < -half_window or rel_pos > half_window:
                    row.append(torch.zeros(self.head_dim, device=emb.device, dtype=emb.dtype))
                else:
                    idx = rel_pos + half_window
                    row.append(emb[0, idx])
            result.append(torch.stack(row, dim=0))

        return torch.stack(result, dim=0)  # [L, L, D]

    def _self_attention(self, x: torch.Tensor, attn_module: nn.ModuleDict,
                         emb_rel_k: torch.Tensor, emb_rel_v: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
        """Self-attention with relative position embeddings.

        The relative position attention adds position-dependent bias to attention scores.
        For each query position i and key position j, we add a bias based on the
        relative position (i - j), clipped to window_size.
        """
        B, C, L = x.shape
        n_heads = self.n_heads
        head_dim = self.head_dim

        q = attn_module['conv_q'](x)  # [B, C, L]
        k = attn_module['conv_k'](x)
        v = attn_module['conv_v'](x)

        # Reshape for multi-head attention
        q = q.view(B, n_heads, head_dim, L).transpose(2, 3)  # [B, H, L, D]
        k = k.view(B, n_heads, head_dim, L).transpose(2, 3)
        v = v.view(B, n_heads, head_dim, L).transpose(2, 3)

        # Scale query
        scale = head_dim ** -0.5
        q_scaled = q * scale

        # Standard attention scores: [B, H, L, L]
        scores_content = torch.matmul(q_scaled, k.transpose(-2, -1))

        # Relative position key scores
        # Get relative embeddings: [L, L, D]
        rel_k = self._get_relative_embeddings(emb_rel_k, L)
        # q: [B, H, L, D], rel_k: [L, L, D] -> [B, H, L, L]
        scores_rel = torch.einsum('bhld,lcd->bhlc', q_scaled, rel_k)

        # Combined attention scores
        scores = scores_content + scores_rel

        # Apply mask
        if mask is not None:
            mask_expanded = mask.unsqueeze(1)  # [B, 1, 1, L]
            scores = scores.masked_fill(mask_expanded == 0, -1e9)

        attn = F.softmax(scores, dim=-1)

        # Content-based values: [B, H, L, D]
        out_content = torch.matmul(attn, v)

        # Relative position value contribution
        rel_v = self._get_relative_embeddings(emb_rel_v, L)  # [L, L, D]
        out_rel = torch.einsum('bhlc,lcd->bhld', attn, rel_v)

        # Combined output
        out = out_content + out_rel

        # Reshape back
        out = out.transpose(2, 3).contiguous().view(B, C, L)
        out = attn_module['conv_o'](out)

        return out * mask if mask is not None else out

    def forward(
        self,
        text_ids: torch.Tensor,
        style_dp: torch.Tensor,
        text_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            text_ids: [B, L] character indices
            style_dp: [B, 8, 16] duration/prosody style
            text_mask: [B, 1, L]
        """
        B = text_ids.shape[0]

        # Embed text
        x = self.embedding(text_ids).transpose(1, 2) * text_mask  # [B, 64, L]

        # Prepend sentence token
        token = self.sentence_token.expand(B, -1, -1)  # [B, 64, 1]
        x = torch.cat([token, x], dim=2)  # [B, 64, L+1]

        # Adjust mask
        mask_padded = F.pad(text_mask, (1, 0), value=1.0)  # [B, 1, L+1]

        # ConvNeXt blocks (BEFORE attention)
        for block in self.convnext:
            x = block(x) * mask_padded

        # Save convnext output for skip connection
        convnext_out = x  # [B, 64, L+1]

        # Self-Attention layers (AFTER ConvNeXt)
        for i, (attn_mod, norm1, ffn, norm2) in enumerate(zip(
            self.attn_layers, self.attn_norms1, self.attn_ffn, self.attn_norms2
        )):
            residual = x
            x = self._self_attention(x, attn_mod, self.attn_emb_rel_k[i], self.attn_emb_rel_v[i], mask_padded)
            x = residual + x
            x = norm1(x) * mask_padded

            residual = x
            x = ffn(x) * mask_padded
            x = residual + x
            x = norm2(x) * mask_padded

        # Skip connection: add convnext output to attention output
        x = x + convnext_out  # [B, 64, L+1]

        # Extract sentence token (first position) - NOT remove it!
        # The sentence token aggregates global information through attention
        sentence_repr = x[:, :, :1]  # [B, 64, 1]

        # Project sentence token representation
        # Also need the sliced mask for position 0 (always 1.0)
        sentence_repr = self.proj_out(sentence_repr)  # [B, 64, 1]
        # Mask is always 1.0 at position 0, so no need to multiply

        # Flatten sentence representation
        x_flat = sentence_repr.view(B, -1)  # [B, 64]

        # Flatten style
        style_flat = style_dp.reshape(B, -1)  # [B, 128]

        # Concatenate and predict
        combined = torch.cat([x_flat, style_flat], dim=-1)  # [B, 192]
        log_duration = self.mlp(combined)

        # Exponential to get positive duration
        duration = torch.exp(log_duration).squeeze(-1)

        return duration


# ==============================================================================
# Full Model Wrapper
# ==============================================================================

class SupertonicTTSv2(nn.Module):
    """
    Complete SupertonicTTS v2 model.

    Combines all components for inference:
    1. TextEncoder: text -> text_emb
    2. DurationPredictor: text + style_dp -> duration
    3. VectorEstimator: noisy_latent + text_emb + style_ttl -> denoised_latent (flow matching)
    4. Vocoder: latent -> waveform
    """

    def __init__(
        self,
        text_encoder: nn.Module = None,
        duration_predictor: nn.Module = None,
        vector_estimator: nn.Module = None,
        vocoder: nn.Module = None
    ):
        super().__init__()

        self.text_encoder = text_encoder if text_encoder is not None else TextEncoder()
        self.duration_predictor = duration_predictor if duration_predictor is not None else DurationPredictor()
        self.vector_estimator = vector_estimator if vector_estimator is not None else VectorEstimator()
        self.vocoder = vocoder if vocoder is not None else Vocoder()

    def forward(
        self,
        text_ids: torch.Tensor,
        style_ttl: torch.Tensor,
        style_dp: torch.Tensor,
        text_mask: torch.Tensor,
        num_steps: int = 32,
        cfg_scale: float = 3.0
    ) -> torch.Tensor:
        """
        Full inference pipeline.

        Args:
            text_ids: [B, L] character indices
            style_ttl: [B, 50, 256] speaker embedding for TTS
            style_dp: [B, 8, 16] speaker embedding for duration
            text_mask: [B, 1, L]
            num_steps: number of flow matching steps
            cfg_scale: classifier-free guidance scale
        """
        B = text_ids.shape[0]
        device = text_ids.device

        # 1. Encode text
        text_emb = self.text_encoder(text_ids, style_ttl, text_mask)  # [B, 256, L]

        # 2. Predict duration
        duration = self.duration_predictor(text_ids, style_dp, text_mask)  # [B]

        # 3. Compute latent length from duration
        # duration is in seconds, sample rate 44100, hop 512, temporal factor 6
        latent_length = (duration * 44100 / 512 / 6).long().clamp(min=1)
        max_latent_len = latent_length.max().item()

        # 4. Create latent mask
        latent_mask = torch.zeros(B, 1, max_latent_len, device=device)
        for i, l in enumerate(latent_length):
            latent_mask[i, :, :l] = 1.0

        # 5. Flow matching sampling (Euler method)
        latent = torch.randn(B, 144, max_latent_len, device=device)

        dt = 1.0 / num_steps
        total_step = torch.full((B,), num_steps, device=device, dtype=torch.float)

        for step in range(num_steps):
            current_step = torch.full((B,), step, device=device, dtype=torch.float)

            # Predict velocity
            v_pred = self.vector_estimator(
                latent, text_emb, style_ttl, latent_mask, text_mask,
                current_step, total_step
            )

            # Euler step
            latent = latent + v_pred * dt

        # 6. Decode to waveform
        waveform = self.vocoder(latent * latent_mask)

        return waveform


# ==============================================================================
# Utility Functions
# ==============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary():
    """Print model summary matching ONNX analysis."""
    print("SupertonicTTS v2 - PyTorch Reconstruction")
    print("=" * 50)

    models = {
        'Vocoder': Vocoder(),
        'VectorEstimator': VectorEstimator(),
        'TextEncoder': TextEncoder(),
        'DurationPredictor': DurationPredictor()
    }

    onnx_params = {
        'Vocoder': 25_338_451,
        'VectorEstimator': 33_023_903,
        'TextEncoder': 6_793_513,
        'DurationPredictor': 342_571
    }

    total = 0
    for name, model in models.items():
        params = count_parameters(model)
        onnx_p = onnx_params[name]
        diff = params - onnx_p
        diff_pct = (diff / onnx_p) * 100 if onnx_p > 0 else 0
        total += params
        print(f"{name:20s}: {params:>12,} params (ONNX: {onnx_p:>12,}, diff: {diff_pct:+.1f}%)")

    print("-" * 50)
    print(f"{'Total':20s}: {total:>12,} params")
    print(f"{'ONNX Total':20s}: {sum(onnx_params.values()):>12,} params")


# ==============================================================================
# ONNX Weight Loading
# ==============================================================================

def load_onnx_weights(onnx_path: str) -> dict:
    """Load weights from ONNX model into a dictionary."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    weights = {}
    for init in model.graph.initializer:
        # Skip most intermediate constants (but keep specific ones we need)
        if '/Constant_' in init.name or '/Split' in init.name:
            continue
        if '/Cast_' in init.name or '/Unsqueeze_' in init.name:
            continue
        # Skip internal tanh outputs EXCEPT the precomputed attention tanh constants
        if '/Tanh_' in init.name and 'speech_prompted_text_encoder' not in init.name:
            continue
        weights[init.name] = numpy_helper.to_array(init)
    return weights


def create_onnx_to_pytorch_mapping_vocoder() -> dict:
    """Create mapping from ONNX names to PyTorch names for Vocoder."""
    mapping = {
        # Normalization buffers and parameters
        'tts.ttl.normalizer.scale': 'normalizer_scale',
        'tts.ae.latent_mean': 'latent_mean',
        'tts.ae.latent_std': 'latent_std',
        # Embed layer (stored as onnx::Conv)
        'onnx::Conv_1440': 'embed.weight',
        'onnx::Conv_1441': 'embed.bias',
    }

    # ConvNeXt blocks (10 blocks) - ONNX has .dwconv.net. for depthwise
    for i in range(10):
        prefix_onnx = f'tts.ae.decoder.convnext.{i}'
        prefix_pt = f'convnext.{i}'
        mapping.update({
            f'{prefix_onnx}.dwconv.net.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.net.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })

    # Final normalization (BatchNorm)
    mapping.update({
        'tts.ae.decoder.final_norm.norm.weight': 'final_norm.weight',
        'tts.ae.decoder.final_norm.norm.bias': 'final_norm.bias',
        'tts.ae.decoder.final_norm.norm.running_mean': 'final_norm.running_mean',
        'tts.ae.decoder.final_norm.norm.running_var': 'final_norm.running_var',
    })

    # Head layers
    mapping.update({
        'tts.ae.decoder.head.layer1.net.weight': 'head_layer1.weight',
        'tts.ae.decoder.head.layer1.net.bias': 'head_layer1.bias',
        'onnx::PRelu_1505': 'head_act.weight',  # PReLU slope parameter
        'tts.ae.decoder.head.layer2.weight': 'head_layer2.weight',
    })

    return mapping


def create_onnx_to_pytorch_mapping_text_encoder() -> dict:
    """Create mapping from ONNX names to PyTorch names for TextEncoder."""
    mapping = {
        # Text embedding - ONNX uses char_embedder inside text_embedder
        'tts.ttl.text_encoder.text_embedder.char_embedder.weight': 'text_embedder.weight',
    }

    # ConvNeXt blocks (6 blocks) - ONNX has double .convnext.convnext.
    for i in range(6):
        prefix_onnx = f'tts.ttl.text_encoder.convnext.convnext.{i}'
        prefix_pt = f'convnext.{i}'
        mapping.update({
            f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })

    # Self-attention layers (4 layers) - ONNX path: attn_encoder.attn_layers
    for i in range(4):
        prefix_onnx = f'tts.ttl.text_encoder.attn_encoder.attn_layers.{i}'
        prefix_pt = f'attn_layers.{i}'
        mapping.update({
            f'{prefix_onnx}.conv_q.weight': f'{prefix_pt}.conv_q.weight',
            f'{prefix_onnx}.conv_q.bias': f'{prefix_pt}.conv_q.bias',
            f'{prefix_onnx}.conv_k.weight': f'{prefix_pt}.conv_k.weight',
            f'{prefix_onnx}.conv_k.bias': f'{prefix_pt}.conv_k.bias',
            f'{prefix_onnx}.conv_v.weight': f'{prefix_pt}.conv_v.weight',
            f'{prefix_onnx}.conv_v.bias': f'{prefix_pt}.conv_v.bias',
            f'{prefix_onnx}.conv_o.weight': f'{prefix_pt}.conv_o.weight',
            f'{prefix_onnx}.conv_o.bias': f'{prefix_pt}.conv_o.bias',
            f'{prefix_onnx}.emb_rel_k': f'{prefix_pt}.emb_rel_k',
            f'{prefix_onnx}.emb_rel_v': f'{prefix_pt}.emb_rel_v',
        })

        # Norms (after attention) and FFN
        mapping.update({
            f'tts.ttl.text_encoder.attn_encoder.norm_layers_1.{i}.norm.weight': f'attn_norms1.{i}.norm.weight',
            f'tts.ttl.text_encoder.attn_encoder.norm_layers_1.{i}.norm.bias': f'attn_norms1.{i}.norm.bias',
            f'tts.ttl.text_encoder.attn_encoder.norm_layers_2.{i}.norm.weight': f'attn_norms2.{i}.norm.weight',
            f'tts.ttl.text_encoder.attn_encoder.norm_layers_2.{i}.norm.bias': f'attn_norms2.{i}.norm.bias',
            f'tts.ttl.text_encoder.attn_encoder.ffn_layers.{i}.conv_1.weight': f'attn_ffn.{i}.0.weight',
            f'tts.ttl.text_encoder.attn_encoder.ffn_layers.{i}.conv_1.bias': f'attn_ffn.{i}.0.bias',
            f'tts.ttl.text_encoder.attn_encoder.ffn_layers.{i}.conv_2.weight': f'attn_ffn.{i}.2.weight',
            f'tts.ttl.text_encoder.attn_encoder.ffn_layers.{i}.conv_2.bias': f'attn_ffn.{i}.2.bias',
        })

    # Speech-prompted attention final norm
    mapping.update({
        'tts.ttl.speech_prompted_text_encoder.norm.norm.weight': 'out_norm.norm.weight',
        'tts.ttl.speech_prompted_text_encoder.norm.norm.bias': 'out_norm.norm.bias',
    })

    # Speech-prompted attention biases (weights are onnx::MatMul, handled separately)
    for i, name in enumerate(['attention1', 'attention2']):
        prefix_onnx = f'tts.ttl.speech_prompted_text_encoder.{name}'
        prefix_pt = f'speech_prompted_attn.{i}'
        mapping.update({
            f'{prefix_onnx}.W_query.linear.bias': f'{prefix_pt}.W_query.bias',
            f'{prefix_onnx}.W_value.linear.bias': f'{prefix_pt}.W_value.bias',
            f'{prefix_onnx}.out_fc.linear.bias': f'{prefix_pt}.out_fc.bias',
        })

    return mapping


def create_onnx_to_pytorch_mapping_duration_predictor() -> dict:
    """Create mapping from ONNX names to PyTorch names for DurationPredictor.

    Note: ONNX uses 'tts.dp.sentence_encoder.' prefix, not 'tts.ttl.duration_predictor.'
    """
    mapping = {
        # Text embedding - inside sentence_encoder with char_embedder
        'tts.dp.sentence_encoder.text_embedder.char_embedder.weight': 'embedding.weight',
        # Sentence token (learnable)
        'tts.dp.sentence_encoder.sentence_token': 'sentence_token',
    }

    # ConvNeXt blocks (6 blocks) - ONNX path: sentence_encoder.convnext.convnext
    for i in range(6):
        prefix_onnx = f'tts.dp.sentence_encoder.convnext.convnext.{i}'
        prefix_pt = f'convnext.{i}'
        mapping.update({
            f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })

    # Self-attention layers (2 layers in PyTorch, but ONNX has 4 - use first 2)
    for i in range(2):
        prefix_onnx = f'tts.dp.sentence_encoder.attn_encoder.attn_layers.{i}'
        prefix_pt = f'attn_layers.{i}'
        mapping.update({
            f'{prefix_onnx}.conv_q.weight': f'{prefix_pt}.conv_q.weight',
            f'{prefix_onnx}.conv_q.bias': f'{prefix_pt}.conv_q.bias',
            f'{prefix_onnx}.conv_k.weight': f'{prefix_pt}.conv_k.weight',
            f'{prefix_onnx}.conv_k.bias': f'{prefix_pt}.conv_k.bias',
            f'{prefix_onnx}.conv_v.weight': f'{prefix_pt}.conv_v.weight',
            f'{prefix_onnx}.conv_v.bias': f'{prefix_pt}.conv_v.bias',
            f'{prefix_onnx}.conv_o.weight': f'{prefix_pt}.conv_o.weight',
            f'{prefix_onnx}.conv_o.bias': f'{prefix_pt}.conv_o.bias',
            # Relative position embeddings are in ParameterLists
            f'{prefix_onnx}.emb_rel_k': f'attn_emb_rel_k.{i}',
            f'{prefix_onnx}.emb_rel_v': f'attn_emb_rel_v.{i}',
        })

        # Norms and FFN
        mapping.update({
            f'tts.dp.sentence_encoder.attn_encoder.norm_layers_1.{i}.norm.weight': f'attn_norms1.{i}.norm.weight',
            f'tts.dp.sentence_encoder.attn_encoder.norm_layers_1.{i}.norm.bias': f'attn_norms1.{i}.norm.bias',
            f'tts.dp.sentence_encoder.attn_encoder.norm_layers_2.{i}.norm.weight': f'attn_norms2.{i}.norm.weight',
            f'tts.dp.sentence_encoder.attn_encoder.norm_layers_2.{i}.norm.bias': f'attn_norms2.{i}.norm.bias',
            f'tts.dp.sentence_encoder.attn_encoder.ffn_layers.{i}.conv_1.weight': f'attn_ffn.{i}.0.weight',
            f'tts.dp.sentence_encoder.attn_encoder.ffn_layers.{i}.conv_1.bias': f'attn_ffn.{i}.0.bias',
            f'tts.dp.sentence_encoder.attn_encoder.ffn_layers.{i}.conv_2.weight': f'attn_ffn.{i}.2.weight',
            f'tts.dp.sentence_encoder.attn_encoder.ffn_layers.{i}.conv_2.bias': f'attn_ffn.{i}.2.bias',
        })

    # Predictor head layers - ONNX uses 'layers' not 'proj', and has 'activation' PReLU
    mapping.update({
        'tts.dp.sentence_encoder.proj_out.net.weight': 'proj_out.weight',
        'tts.dp.predictor.layers.0.weight': 'mlp.0.weight',
        'tts.dp.predictor.layers.0.bias': 'mlp.0.bias',
        'tts.dp.predictor.activation.weight': 'mlp.1.weight',
        'tts.dp.predictor.layers.1.weight': 'mlp.2.weight',
        'tts.dp.predictor.layers.1.bias': 'mlp.2.bias',
    })

    return mapping


def create_onnx_to_pytorch_mapping_vector_estimator() -> dict:
    """Create mapping from ONNX names to PyTorch names for VectorEstimator.
    
    ONNX block structure (repeats 4 times with indices 0-5, 6-11, 12-17, 18-23):
      main_blocks.{N*6+0}.convnext.{0-3} - 4 dilated ConvNeXt blocks
      main_blocks.{N*6+1}.linear.linear - time injection (single Linear)
      main_blocks.{N*6+2}.convnext.0 - 1 ConvNeXt
      main_blocks.{N*6+3}.attn - RoPE self-attention (to text_emb)
      main_blocks.{N*6+4}.convnext.0 - 1 ConvNeXt
      main_blocks.{N*6+5}.attention - cross-attention (to style_ttl) with internal norm
    
    PyTorch block structure per group (7 blocks per group):
      main_blocks[N*7+0] - nn.Sequential of 4 dilated ConvNeXt
      main_blocks[N*7+1] - ConvNeXtBlock
      main_blocks[N*7+2] - RoPEAttention
      main_blocks[N*7+3] - LayerNormChannelFirst (after RoPE)
      main_blocks[N*7+4] - ConvNeXtBlock
      main_blocks[N*7+5] - CrossAttention
      main_blocks[N*7+6] - LayerNormChannelFirst (after CrossAttn)
    """
    prefix = 'tts.ttl.vector_field'
    
    mapping = {
        # Input/output projections - ONNX has .net. inside
        f'{prefix}.proj_in.net.weight': 'proj_in.weight',
        f'{prefix}.proj_out.net.weight': 'proj_out.weight',
    }

    # Time encoder - ONNX has .linear. inside mlp layers
    mapping.update({
        f'{prefix}.time_encoder.mlp.0.linear.weight': 'time_encoder.mlp.0.weight',
        f'{prefix}.time_encoder.mlp.0.linear.bias': 'time_encoder.mlp.0.bias',
        f'{prefix}.time_encoder.mlp.2.linear.weight': 'time_encoder.mlp.2.weight',
        f'{prefix}.time_encoder.mlp.2.linear.bias': 'time_encoder.mlp.2.bias',
    })

    # Main blocks - 4 groups
    for group in range(4):
        onnx_base = group * 6  # ONNX uses 6 indices per group
        pt_base = group * 7    # PyTorch uses 7 modules per group
        
        # 4 dilated ConvNeXt blocks (ONNX: main_blocks.{N}.convnext.{0-3})
        for j in range(4):
            prefix_onnx = f'{prefix}.main_blocks.{onnx_base}.convnext.{j}'
            prefix_pt = f'main_blocks.{pt_base}.{j}'  # Inside nn.Sequential
            mapping.update({
                f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
                f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
                f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
                f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
                f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
                f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
                f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
                f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
                f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
            })
        
        # Time injection (ONNX: main_blocks.{N+1}.linear.linear)
        mapping.update({
            f'{prefix}.main_blocks.{onnx_base + 1}.linear.linear.weight': f'time_proj.{group}.weight',
            f'{prefix}.main_blocks.{onnx_base + 1}.linear.linear.bias': f'time_proj.{group}.bias',
        })
        
        # Single ConvNeXt after time injection (ONNX: main_blocks.{N+2}.convnext.0)
        prefix_onnx = f'{prefix}.main_blocks.{onnx_base + 2}.convnext.0'
        prefix_pt = f'main_blocks.{pt_base + 1}'
        mapping.update({
            f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })
        
        # RoPE self-attention (ONNX: main_blocks.{N+3}.attn)
        prefix_onnx = f'{prefix}.main_blocks.{onnx_base + 3}.attn'
        prefix_pt = f'main_blocks.{pt_base + 2}'
        mapping.update({
            f'{prefix_onnx}.W_query.linear.weight': f'{prefix_pt}.W_query.weight',
            f'{prefix_onnx}.W_query.linear.bias': f'{prefix_pt}.W_query.bias',
            f'{prefix_onnx}.W_key.linear.weight': f'{prefix_pt}.W_key.weight',
            f'{prefix_onnx}.W_key.linear.bias': f'{prefix_pt}.W_key.bias',
            f'{prefix_onnx}.W_value.linear.weight': f'{prefix_pt}.W_value.weight',
            f'{prefix_onnx}.W_value.linear.bias': f'{prefix_pt}.W_value.bias',
            f'{prefix_onnx}.out_fc.linear.weight': f'{prefix_pt}.out_fc.weight',
            f'{prefix_onnx}.out_fc.linear.bias': f'{prefix_pt}.out_fc.bias',
            # RoPE parameters (theta and increments are buffers, not learned)
            f'{prefix_onnx}.theta': f'{prefix_pt}.theta',
            f'{prefix_onnx}.increments': f'{prefix_pt}.increments',
        })

        # Norm after RoPE attention (ONNX: main_blocks.{N+3}.norm)
        # Maps to PyTorch main_blocks.{pt_base + 3} which is LayerNormChannelFirst
        mapping.update({
            f'{prefix}.main_blocks.{onnx_base + 3}.norm.norm.weight': f'main_blocks.{pt_base + 3}.norm.weight',
            f'{prefix}.main_blocks.{onnx_base + 3}.norm.norm.bias': f'main_blocks.{pt_base + 3}.norm.bias',
        })
        
        # Single ConvNeXt after attention (ONNX: main_blocks.{N+4}.convnext.0)
        prefix_onnx = f'{prefix}.main_blocks.{onnx_base + 4}.convnext.0'
        prefix_pt = f'main_blocks.{pt_base + 4}'
        mapping.update({
            f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })
        
        # Cross-attention to style (ONNX: main_blocks.{N+5}.attention)
        prefix_onnx = f'{prefix}.main_blocks.{onnx_base + 5}.attention'
        prefix_pt = f'main_blocks.{pt_base + 5}'
        mapping.update({
            f'{prefix_onnx}.W_query.linear.weight': f'{prefix_pt}.W_query.weight',
            f'{prefix_onnx}.W_query.linear.bias': f'{prefix_pt}.W_query.bias',
            f'{prefix_onnx}.W_key.linear.weight': f'{prefix_pt}.W_key.weight',
            f'{prefix_onnx}.W_key.linear.bias': f'{prefix_pt}.W_key.bias',
            f'{prefix_onnx}.W_value.linear.weight': f'{prefix_pt}.W_value.weight',
            f'{prefix_onnx}.W_value.linear.bias': f'{prefix_pt}.W_value.bias',
            f'{prefix_onnx}.out_fc.linear.weight': f'{prefix_pt}.out_fc.weight',
            f'{prefix_onnx}.out_fc.linear.bias': f'{prefix_pt}.out_fc.bias',
        })

        # Norm after cross-attention (ONNX: main_blocks.{N+5}.norm)
        # Maps to PyTorch main_blocks.{pt_base + 6} which is LayerNormChannelFirst
        mapping.update({
            f'{prefix}.main_blocks.{onnx_base + 5}.norm.norm.weight': f'main_blocks.{pt_base + 6}.norm.weight',
            f'{prefix}.main_blocks.{onnx_base + 5}.norm.norm.bias': f'main_blocks.{pt_base + 6}.norm.bias',
        })

    # Last ConvNeXt blocks (4 blocks) - ONNX: last_convnext.convnext.{0-3}
    for j in range(4):
        prefix_onnx = f'{prefix}.last_convnext.convnext.{j}'
        prefix_pt = f'last_convnext.{j}'
        mapping.update({
            f'{prefix_onnx}.dwconv.weight': f'{prefix_pt}.dwconv.weight',
            f'{prefix_onnx}.dwconv.bias': f'{prefix_pt}.dwconv.bias',
            f'{prefix_onnx}.norm.norm.weight': f'{prefix_pt}.norm.norm.weight',
            f'{prefix_onnx}.norm.norm.bias': f'{prefix_pt}.norm.norm.bias',
            f'{prefix_onnx}.pwconv1.weight': f'{prefix_pt}.pwconv1.weight',
            f'{prefix_onnx}.pwconv1.bias': f'{prefix_pt}.pwconv1.bias',
            f'{prefix_onnx}.pwconv2.weight': f'{prefix_pt}.pwconv2.weight',
            f'{prefix_onnx}.pwconv2.bias': f'{prefix_pt}.pwconv2.bias',
            f'{prefix_onnx}.gamma': f'{prefix_pt}.gamma',
        })

    return mapping


def load_weights_into_model(model: nn.Module, onnx_weights: dict, mapping: dict,
                           strict: bool = True, force_transpose_weights: set = None) -> tuple:
    """
    Load ONNX weights into PyTorch model using the provided mapping.

    Handles common shape transformations:
    - ONNX Linear weights are often stored transposed (matmul convention vs Linear convention)
    - Some scalars are stored with extra dimensions

    Args:
        force_transpose_weights: Set of ONNX weight names that should always be transposed,
            even when shapes already match (for square matrices used in MatMul->Linear).

    Returns:
        Tuple of (loaded_count, missing_in_onnx, missing_in_pytorch)
    """
    if force_transpose_weights is None:
        force_transpose_weights = set()
    state_dict = model.state_dict()
    loaded = []
    missing_in_onnx = []
    missing_in_pytorch = []

    # Create reverse mapping for unmapped ONNX weights
    mapped_onnx_names = set(mapping.keys())

    for pt_name in state_dict.keys():
        # Find corresponding ONNX name - try all mappings and prefer ones that exist
        onnx_name = None
        candidate_names = []
        for on, pn in mapping.items():
            if pn == pt_name:
                candidate_names.append(on)

        # Try candidates in order, prefer ones that exist in onnx_weights
        for candidate in candidate_names:
            if candidate in onnx_weights:
                onnx_name = candidate
                break

        # If no existing candidate found, use first one for error message
        if onnx_name is None and candidate_names:
            onnx_name = candidate_names[0]

        if onnx_name is None:
            # Check if it's a buffer (not a parameter)
            if 'num_batches_tracked' in pt_name or 'running_' in pt_name:
                continue
            missing_in_onnx.append(pt_name)
            continue

        if onnx_name not in onnx_weights:
            missing_in_onnx.append(f"{pt_name} (expected: {onnx_name})")
            continue

        # Load weight
        weight = torch.from_numpy(onnx_weights[onnx_name].copy())
        pt_shape = state_dict[pt_name].shape

        # Force transpose for specified MatMul weights (needed for square matrices)
        # ONNX MatMul: y = x @ W  (W is [in, out])
        # PyTorch Linear: y = x @ W.T + b  (W is [out, in])
        if onnx_name in force_transpose_weights and len(weight.shape) == 2:
            weight = weight.T.contiguous()

        # Handle shape mismatches
        if weight.shape != pt_shape:
            # Try common transformations
            transformed = False

            # 1. Transpose for Linear weights (ONNX MatMul uses [in, out], PyTorch Linear uses [out, in])
            # MUST check transpose BEFORE reshape to avoid incorrect reshaping of transposed matrices
            if len(weight.shape) == 2 and len(pt_shape) == 2:
                if weight.T.shape == pt_shape:
                    weight = weight.T.contiguous()
                    transformed = True

            # 2. Squeeze extra dimensions (e.g., [1,1,32] -> [32])
            if not transformed and weight.squeeze().shape == pt_shape:
                weight = weight.squeeze()
                transformed = True

            # 3. Reshape if total elements match AND shapes are not just transposed
            # Only use for scalar-like reshapes (e.g., [1,1] -> [1])
            if not transformed and weight.numel() == state_dict[pt_name].numel():
                # Don't reshape 2D matrices with same element count but different dims
                # Those should be transposed (handled above) or are incompatible
                if len(weight.shape) != 2 or len(pt_shape) != 2:
                    weight = weight.reshape(pt_shape)
                    transformed = True

            # 4. Unsqueeze for parameters with extra dims in PyTorch
            if not transformed and len(weight.shape) < len(pt_shape):
                # Try adding dimensions
                test_weight = weight
                for _ in range(len(pt_shape) - len(weight.shape)):
                    test_weight = test_weight.unsqueeze(0)
                if test_weight.shape == pt_shape:
                    weight = test_weight
                    transformed = True

            if not transformed:
                print(f"Shape mismatch for {pt_name}: ONNX {weight.shape} vs PyTorch {pt_shape}")
                continue

        state_dict[pt_name] = weight
        loaded.append(pt_name)

    # Check for unmapped ONNX weights
    for onnx_name in onnx_weights.keys():
        if onnx_name not in mapped_onnx_names:
            # Check if it's likely a constant
            if not any(x in onnx_name for x in ['weight', 'bias', 'gamma', 'mean', 'std', 'emb_rel', 'scale', 'theta', 'increments', 'token']):
                continue
            if 'onnx::' in onnx_name:
                continue  # These are handled specially
            missing_in_pytorch.append(onnx_name)

    model.load_state_dict(state_dict, strict=False)

    return len(loaded), missing_in_onnx, missing_in_pytorch


def load_all_models(onnx_dir: str = "onnx_models/onnx") -> dict:
    """
    Load all ONNX weights into PyTorch models.

    Returns:
        Dictionary of loaded models
    """
    import os

    models = {}

    # Vocoder
    print("Loading Vocoder...")
    vocoder = Vocoder()
    onnx_weights = load_onnx_weights(os.path.join(onnx_dir, "vocoder.onnx"))
    mapping = create_onnx_to_pytorch_mapping_vocoder()
    loaded, missing_onnx, missing_pt = load_weights_into_model(vocoder, onnx_weights, mapping)
    print(f"  Loaded {loaded} weights")
    if missing_onnx:
        print(f"  Missing in ONNX: {missing_onnx[:5]}...")
    if missing_pt:
        print(f"  Unmapped ONNX: {missing_pt[:5]}...")
    models['vocoder'] = vocoder

    # TextEncoder
    print("Loading TextEncoder...")
    text_encoder = TextEncoder()
    onnx_weights = load_onnx_weights(os.path.join(onnx_dir, "text_encoder.onnx"))
    mapping = create_onnx_to_pytorch_mapping_text_encoder()

    # Handle special onnx::MatMul weights for speech_prompted
    # These are the weight matrices stored with generic names
    # These need to be transposed because they're used in ONNX MatMul (x @ W)
    # but PyTorch Linear expects (x @ W.T), and shapes are square [256, 256]
    matmul_mapping = {
        'onnx::MatMul_3678': 'speech_prompted_attn.0.W_query.weight',  # attention1 W_query
        'onnx::MatMul_3680': 'speech_prompted_attn.0.W_value.weight',  # attention1 W_value
        'onnx::MatMul_3681': 'speech_prompted_attn.0.out_fc.weight',   # attention1 out_fc
        'onnx::MatMul_3682': 'speech_prompted_attn.1.W_query.weight',  # attention2 W_query
        'onnx::MatMul_3684': 'speech_prompted_attn.1.W_value.weight',  # attention2 W_value
        'onnx::MatMul_3685': 'speech_prompted_attn.1.out_fc.weight',   # attention2 out_fc
    }
    mapping.update(matmul_mapping)

    # Force transpose for all speech_prompted MatMul weights (square matrices)
    force_transpose = set(matmul_mapping.keys())

    loaded, missing_onnx, missing_pt = load_weights_into_model(
        text_encoder, onnx_weights, mapping, force_transpose_weights=force_transpose)
    print(f"  Loaded {loaded} weights")
    if missing_onnx:
        print(f"  Missing in ONNX: {missing_onnx[:5]}...")
    if missing_pt:
        print(f"  Unmapped ONNX: {missing_pt[:5]}...")

    # Load precomputed tanh constants for SpeechPromptedAttention
    # These are baked into the ONNX model for a specific voice style
    tanh_constants = {
        '/speech_prompted_text_encoder/attention1/tanh/Tanh_output_0': 0,  # attention1
        '/speech_prompted_text_encoder/attention2/tanh/Tanh_output_0': 1,  # attention2
    }
    for onnx_name, attn_idx in tanh_constants.items():
        if onnx_name in onnx_weights:
            tanh_const = torch.from_numpy(onnx_weights[onnx_name].copy())
            text_encoder.speech_prompted_attn[attn_idx].tanh_k_constant = tanh_const
            print(f"  Loaded tanh constant for attention{attn_idx+1}: shape={tanh_const.shape}")
        else:
            print(f"  Warning: tanh constant '{onnx_name}' not found in ONNX")

    models['text_encoder'] = text_encoder

    # DurationPredictor
    print("Loading DurationPredictor...")
    duration_predictor = DurationPredictor()
    onnx_weights = load_onnx_weights(os.path.join(onnx_dir, "duration_predictor.onnx"))
    mapping = create_onnx_to_pytorch_mapping_duration_predictor()
    loaded, missing_onnx, missing_pt = load_weights_into_model(duration_predictor, onnx_weights, mapping)
    print(f"  Loaded {loaded} weights")
    if missing_onnx:
        print(f"  Missing in ONNX: {missing_onnx[:5]}...")
    if missing_pt:
        print(f"  Unmapped ONNX: {missing_pt[:5]}...")
    models['duration_predictor'] = duration_predictor

    # VectorEstimator
    print("Loading VectorEstimator...")
    vector_estimator = VectorEstimator()
    onnx_weights = load_onnx_weights(os.path.join(onnx_dir, "vector_estimator.onnx"))
    mapping = create_onnx_to_pytorch_mapping_vector_estimator()
    
    # Add onnx::MatMul weights for Linear layers (ONNX stores them with generic names)
    # Time injection weights [64x512] -> [512x64] (ONNX stores transposed)
    matmul_mapping = {
        'onnx::MatMul_3095': 'time_proj.0.weight',  # main_blocks.1
        'onnx::MatMul_3140': 'time_proj.1.weight',  # main_blocks.7
        'onnx::MatMul_3185': 'time_proj.2.weight',  # main_blocks.13
        'onnx::MatMul_3230': 'time_proj.3.weight',  # main_blocks.19
        
        # Self-attention (main_blocks.3/9/15/21 -> attn) - [512x256] or [256x256] or [256x512]
        # Group 0 (ONNX main_blocks.3 -> PyTorch main_blocks.2)
        'onnx::MatMul_3101': 'main_blocks.2.W_query.weight',  # 512x256
        'onnx::MatMul_3102': 'main_blocks.2.W_key.weight',    # 256x256
        'onnx::MatMul_3103': 'main_blocks.2.W_value.weight',  # 256x256
        'onnx::MatMul_3110': 'main_blocks.2.out_fc.weight',   # 256x512
        
        # Group 1 (ONNX main_blocks.9 -> PyTorch main_blocks.9)
        'onnx::MatMul_3146': 'main_blocks.9.W_query.weight',
        'onnx::MatMul_3147': 'main_blocks.9.W_key.weight',
        'onnx::MatMul_3148': 'main_blocks.9.W_value.weight',
        'onnx::MatMul_3155': 'main_blocks.9.out_fc.weight',
        
        # Group 2 (ONNX main_blocks.15 -> PyTorch main_blocks.16)
        'onnx::MatMul_3191': 'main_blocks.16.W_query.weight',
        'onnx::MatMul_3192': 'main_blocks.16.W_key.weight',
        'onnx::MatMul_3193': 'main_blocks.16.W_value.weight',
        'onnx::MatMul_3200': 'main_blocks.16.out_fc.weight',
        
        # Group 3 (ONNX main_blocks.21 -> PyTorch main_blocks.23)
        'onnx::MatMul_3236': 'main_blocks.23.W_query.weight',
        'onnx::MatMul_3237': 'main_blocks.23.W_key.weight',
        'onnx::MatMul_3238': 'main_blocks.23.W_value.weight',
        'onnx::MatMul_3245': 'main_blocks.23.out_fc.weight',
        
        # Cross-attention (main_blocks.5/11/17/23 -> attention) - [512x256] or [256x256] or [256x512]
        # Group 0 (ONNX main_blocks.5 -> PyTorch main_blocks.5)
        'onnx::MatMul_3116': 'main_blocks.5.W_query.weight',
        'onnx::MatMul_3117': 'main_blocks.5.W_key.weight',
        'onnx::MatMul_3118': 'main_blocks.5.W_value.weight',
        'onnx::MatMul_3119': 'main_blocks.5.out_fc.weight',
        
        # Group 1 (ONNX main_blocks.11 -> PyTorch main_blocks.12)
        'onnx::MatMul_3161': 'main_blocks.12.W_query.weight',
        'onnx::MatMul_3162': 'main_blocks.12.W_key.weight',
        'onnx::MatMul_3163': 'main_blocks.12.W_value.weight',
        'onnx::MatMul_3164': 'main_blocks.12.out_fc.weight',
        
        # Group 2 (ONNX main_blocks.17 -> PyTorch main_blocks.19)
        'onnx::MatMul_3206': 'main_blocks.19.W_query.weight',
        'onnx::MatMul_3207': 'main_blocks.19.W_key.weight',
        'onnx::MatMul_3208': 'main_blocks.19.W_value.weight',
        'onnx::MatMul_3209': 'main_blocks.19.out_fc.weight',
        
        # Group 3 (ONNX main_blocks.23 -> PyTorch main_blocks.26)
        'onnx::MatMul_3251': 'main_blocks.26.W_query.weight',
        'onnx::MatMul_3252': 'main_blocks.26.W_key.weight',
        'onnx::MatMul_3253': 'main_blocks.26.W_value.weight',
        'onnx::MatMul_3254': 'main_blocks.26.out_fc.weight',
    }
    mapping.update(matmul_mapping)

    # Force transpose for square matrices (256x256) in RoPE/Cross attention
    # The auto-transpose logic only works when shapes mismatch
    force_transpose = {
        # Group 0 RoPE attn (W_key, W_value are 256x256)
        'onnx::MatMul_3102', 'onnx::MatMul_3103',
        # Group 1 RoPE attn
        'onnx::MatMul_3147', 'onnx::MatMul_3148',
        # Group 2 RoPE attn
        'onnx::MatMul_3192', 'onnx::MatMul_3193',
        # Group 3 RoPE attn
        'onnx::MatMul_3237', 'onnx::MatMul_3238',
        # Cross attention blocks (W_key, W_value are 256x256)
        # Group 0 Cross attn
        'onnx::MatMul_3117', 'onnx::MatMul_3118',
        # Group 1 Cross attn
        'onnx::MatMul_3162', 'onnx::MatMul_3163',
        # Group 2 Cross attn
        'onnx::MatMul_3207', 'onnx::MatMul_3208',
        # Group 3 Cross attn
        'onnx::MatMul_3252', 'onnx::MatMul_3253',
    }

    # First, load the main weights
    loaded, missing_onnx, missing_pt = load_weights_into_model(
        vector_estimator, onnx_weights, mapping, force_transpose_weights=force_transpose)

    # Shared theta/increments for all RoPE attention blocks (ONNX only stores once at block 3)
    # All 4 RoPE blocks (PyTorch: 2, 9, 16, 23) share the same theta/increments
    prefix = 'tts.ttl.vector_field'
    shared_rope = [
        (f'{prefix}.main_blocks.3.attn.theta', ['main_blocks.2.theta', 'main_blocks.9.theta', 'main_blocks.16.theta', 'main_blocks.23.theta']),
        (f'{prefix}.main_blocks.3.attn.increments', ['main_blocks.2.increments', 'main_blocks.9.increments', 'main_blocks.16.increments', 'main_blocks.23.increments']),
    ]

    # Manually copy shared buffers
    state_dict = vector_estimator.state_dict()
    shared_loaded = 0
    for onnx_name, pt_names in shared_rope:
        if onnx_name in onnx_weights:
            weight = torch.from_numpy(onnx_weights[onnx_name].copy())
            for pt_name in pt_names:
                if pt_name in state_dict:
                    pt_shape = state_dict[pt_name].shape
                    if weight.numel() == state_dict[pt_name].numel():
                        state_dict[pt_name] = weight.reshape(pt_shape)
                        shared_loaded += 1
                    elif weight.squeeze().shape == pt_shape:
                        state_dict[pt_name] = weight.squeeze()
                        shared_loaded += 1

    vector_estimator.load_state_dict(state_dict, strict=False)
    loaded += shared_loaded

    # Load precomputed K context for CrossAttention blocks
    # All 4 CrossAttention blocks (PyTorch: 5, 12, 19, 26) share the same constant
    k_context_name = '/Expand_output_0'
    if k_context_name in onnx_weights:
        k_context = torch.from_numpy(onnx_weights[k_context_name].copy())
        print(f"  Loaded k_context for CrossAttention: shape={k_context.shape}")
        # Copy to all 4 CrossAttention blocks
        crossattn_indices = [5, 12, 19, 26]
        for idx in crossattn_indices:
            block = vector_estimator.main_blocks[idx]
            if hasattr(block, 'k_context'):
                block.k_context.copy_(k_context)
                loaded += 1

    # Remove shared weights from missing list
    missing_onnx = [m for m in missing_onnx if 'theta' not in m and 'increments' not in m]

    print(f"  Loaded {loaded} weights (including {shared_loaded} shared RoPE buffers)")
    if missing_onnx:
        print(f"  Missing in ONNX: {missing_onnx[:5]}...")
    if missing_pt:
        print(f"  Unmapped ONNX: {missing_pt[:5]}...")
    models['vector_estimator'] = vector_estimator

    return models


if __name__ == "__main__":
    print_model_summary()

    # Test forward pass
    print("\nTesting forward pass...")

    device = 'cpu'
    B, L = 2, 50

    # Create dummy inputs
    text_ids = torch.randint(0, 163, (B, L))
    style_ttl = torch.randn(B, 50, 256)
    style_dp = torch.randn(B, 8, 16)
    text_mask = torch.ones(B, 1, L)

    # Test individual components
    print("  TextEncoder...", end=" ")
    te = TextEncoder()
    text_emb = te(text_ids, style_ttl, text_mask)
    print(f"output: {text_emb.shape}")

    print("  DurationPredictor...", end=" ")
    dp = DurationPredictor()
    duration = dp(text_ids, style_dp, text_mask)
    print(f"output: {duration.shape}")

    print("  VectorEstimator...", end=" ")
    ve = VectorEstimator()
    noisy_latent = torch.randn(B, 144, 20)
    latent_mask = torch.ones(B, 1, 20)
    current_step = torch.tensor([0.0, 0.0])
    total_step = torch.tensor([32.0, 32.0])
    v_pred = ve(noisy_latent, text_emb, style_ttl, latent_mask, text_mask, current_step, total_step)
    print(f"output: {v_pred.shape}")

    print("  Vocoder...", end=" ")
    voc = Vocoder()
    latent = torch.randn(B, 144, 20)
    waveform = voc(latent)
    print(f"output: {waveform.shape}")

    print("\nAll tests passed!")
