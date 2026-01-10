"""
Loss functions for Supertonic TTS training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import torchaudio


class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss for audio reconstruction.

    Computes spectral convergence and log magnitude loss
    at multiple STFT resolutions.
    """

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (128, 256, 512),
        win_sizes: Tuple[int, ...] = (512, 1024, 2048),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_sizes = win_sizes

    def _stft(self, x: torch.Tensor, fft_size: int, hop_size: int, win_size: int) -> torch.Tensor:
        """Compute STFT magnitude."""
        # Pad to avoid edge effects
        x = F.pad(x, (win_size // 2, win_size // 2), mode='reflect')

        window = torch.hann_window(win_size, device=x.device, dtype=x.dtype)
        stft = torch.stft(
            x, fft_size, hop_size, win_size, window,
            return_complex=True, center=False
        )
        return stft.abs()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute multi-scale STFT loss.

        Args:
            pred: (B, T) predicted audio
            target: (B, T) target audio

        Returns:
            Dictionary with 'spectral_convergence', 'log_magnitude', and 'total' losses
        """
        sc_loss = 0.0
        mag_loss = 0.0

        for fft_size, hop_size, win_size in zip(self.fft_sizes, self.hop_sizes, self.win_sizes):
            pred_mag = self._stft(pred, fft_size, hop_size, win_size)
            target_mag = self._stft(target, fft_size, hop_size, win_size)

            # Spectral convergence loss
            sc_loss += torch.norm(target_mag - pred_mag, p='fro') / (torch.norm(target_mag, p='fro') + 1e-8)

            # Log magnitude loss
            mag_loss += F.l1_loss(torch.log(pred_mag + 1e-8), torch.log(target_mag + 1e-8))

        sc_loss /= len(self.fft_sizes)
        mag_loss /= len(self.fft_sizes)

        return {
            'spectral_convergence': sc_loss,
            'log_magnitude': mag_loss,
            'total': sc_loss + mag_loss,
        }


class MelSpectrogramLoss(nn.Module):
    """Mel-spectrogram reconstruction loss."""

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float = None,
    ):
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max or sample_rate // 2,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute mel-spectrogram L1 loss.

        Args:
            pred: (B, T) predicted audio
            target: (B, T) target audio

        Returns:
            Mel-spectrogram L1 loss
        """
        pred_mel = self.mel_transform(pred)
        target_mel = self.mel_transform(target)

        # Log mel
        pred_mel = torch.log(pred_mel + 1e-8)
        target_mel = torch.log(target_mel + 1e-8)

        return F.l1_loss(pred_mel, target_mel)


class KLDivergenceLoss(nn.Module):
    """KL divergence loss for VAE."""

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute KL divergence from standard normal.

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            mask: Optional mask for valid positions

        Returns:
            KL divergence loss
        """
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

        if mask is not None:
            kl = kl * mask
            kl = kl.sum() / (mask.sum() + 1e-8)
        elif self.reduction == 'mean':
            kl = kl.mean()
        elif self.reduction == 'sum':
            kl = kl.sum()

        return kl


class FlowMatchingLoss(nn.Module):
    """
    Flow matching loss for the Vector Estimator.

    Uses optimal transport conditional flow matching:
    - x_t = (1 - t) * x_0 + t * x_1
    - v_true = x_1 - x_0
    - Loss = MSE(v_pred, v_true)
    """

    def __init__(self, sigma_min: float = 1e-4):
        super().__init__()
        self.sigma_min = sigma_min

    def forward(
        self,
        model: nn.Module,
        x_1: torch.Tensor,  # Target (clean latent)
        text_emb: torch.Tensor,
        style: torch.Tensor,
        latent_mask: torch.Tensor,
        text_mask: torch.Tensor,
        num_steps: int = 8,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute flow matching loss.

        Args:
            model: Vector estimator model
            x_1: (B, C, L) target latent
            text_emb: (B, D, T) text embeddings
            style: (B, S, D) style tokens
            latent_mask: (B, 1, L) latent mask
            text_mask: (B, 1, T) text mask
            num_steps: Number of flow steps (for time discretization)

        Returns:
            Dictionary with 'flow_matching' loss
        """
        B, C, L = x_1.shape
        device = x_1.device

        # Sample noise
        x_0 = torch.randn_like(x_1)

        # Sample time uniformly
        t = torch.rand(B, 1, 1, device=device)

        # Interpolate
        x_t = (1 - t) * x_0 + t * x_1

        # True velocity (constant for linear interpolation)
        v_true = x_1 - x_0

        # Predict velocity
        # Convert t to step format expected by model
        current_step = (t.squeeze() * num_steps).float()
        total_step = torch.full((B,), num_steps, device=device, dtype=torch.float32)

        v_pred = model(
            x_t, text_emb, style, latent_mask, text_mask,
            current_step, total_step
        )

        # Masked MSE loss
        loss = F.mse_loss(v_pred * latent_mask, v_true * latent_mask, reduction='sum')
        loss = loss / (latent_mask.sum() * C + 1e-8)

        return {'flow_matching': loss}


class DurationLoss(nn.Module):
    """Duration prediction loss."""

    def __init__(self, loss_type: str = 'l1'):
        super().__init__()
        self.loss_type = loss_type

    def forward(
        self,
        pred_duration: torch.Tensor,
        target_duration: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute duration loss.

        Args:
            pred_duration: (B,) predicted duration in seconds
            target_duration: (B,) target duration in seconds

        Returns:
            Duration loss
        """
        if self.loss_type == 'l1':
            return F.l1_loss(pred_duration, target_duration)
        elif self.loss_type == 'mse':
            return F.mse_loss(pred_duration, target_duration)
        elif self.loss_type == 'huber':
            return F.smooth_l1_loss(pred_duration, target_duration)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


class CFGFlowMatchingLoss(FlowMatchingLoss):
    """
    Flow matching loss with classifier-free guidance training.

    Randomly drops conditioning with probability `dropout_prob`
    to enable CFG during inference.
    """

    def __init__(self, sigma_min: float = 1e-4, dropout_prob: float = 0.1):
        super().__init__(sigma_min)
        self.dropout_prob = dropout_prob

    def forward(
        self,
        model: nn.Module,
        x_1: torch.Tensor,
        text_emb: torch.Tensor,
        style: torch.Tensor,
        latent_mask: torch.Tensor,
        text_mask: torch.Tensor,
        num_steps: int = 8,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute flow matching loss with CFG dropout.
        """
        B = x_1.shape[0]

        # Randomly drop conditioning
        if self.training and self.dropout_prob > 0:
            drop_mask = torch.rand(B, device=x_1.device) < self.dropout_prob

            # Zero out text embedding for dropped samples
            text_emb = text_emb.clone()
            text_emb[drop_mask] = 0

            # Zero out style for dropped samples
            style = style.clone()
            style[drop_mask] = 0

        return super().forward(
            model, x_1, text_emb, style, latent_mask, text_mask, num_steps
        )


class CombinedLoss(nn.Module):
    """Combined loss for end-to-end training."""

    def __init__(
        self,
        stft_weight: float = 1.0,
        mel_weight: float = 45.0,
        kl_weight: float = 0.01,
        flow_weight: float = 1.0,
        duration_weight: float = 1.0,
    ):
        super().__init__()
        self.stft_loss = MultiScaleSTFTLoss()
        self.mel_loss = MelSpectrogramLoss()
        self.kl_loss = KLDivergenceLoss()
        self.flow_loss = FlowMatchingLoss()
        self.duration_loss = DurationLoss()

        self.stft_weight = stft_weight
        self.mel_weight = mel_weight
        self.kl_weight = kl_weight
        self.flow_weight = flow_weight
        self.duration_weight = duration_weight

    def forward(self, outputs: Dict, targets: Dict) -> Dict[str, torch.Tensor]:
        """
        Compute all losses.

        Args:
            outputs: Dictionary of model outputs
            targets: Dictionary of target values

        Returns:
            Dictionary of all losses
        """
        losses = {}
        total_loss = 0.0

        # Reconstruction losses (if training encoder)
        if 'pred_audio' in outputs and 'target_audio' in targets:
            stft_losses = self.stft_loss(outputs['pred_audio'], targets['target_audio'])
            losses['stft'] = stft_losses['total'] * self.stft_weight

            mel_loss = self.mel_loss(outputs['pred_audio'], targets['target_audio'])
            losses['mel'] = mel_loss * self.mel_weight

            total_loss += losses['stft'] + losses['mel']

        # KL loss (if VAE)
        if 'mu' in outputs and 'logvar' in outputs:
            kl = self.kl_loss(outputs['mu'], outputs['logvar'], targets.get('latent_mask'))
            losses['kl'] = kl * self.kl_weight
            total_loss += losses['kl']

        # Duration loss
        if 'pred_duration' in outputs and 'target_duration' in targets:
            dur_loss = self.duration_loss(outputs['pred_duration'], targets['target_duration'])
            losses['duration'] = dur_loss * self.duration_weight
            total_loss += losses['duration']

        losses['total'] = total_loss
        return losses
