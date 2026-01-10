"""
Training script for the Latent Encoder (Phase 1).

This trains a VAE encoder to convert audio waveforms to the latent space
that the vocoder expects. The vocoder weights are frozen.
"""
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import torchaudio

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.config import AudioConfig, LatentEncoderTrainConfig
from training.dataset import TTSDataset, TTSCollator
from training.latent_encoder import LatentEncoder
from training.losses import MultiScaleSTFTLoss, MelSpectrogramLoss, KLDivergenceLoss
from supertonic_v2_pytorch import Vocoder, load_vocoder_weights


class LatentEncoderTrainer:
    """Trainer for the latent encoder."""

    def __init__(
        self,
        config: LatentEncoderTrainConfig,
        audio_config: AudioConfig,
        data_dir: str,
        vocoder_weights_dir: str,
        checkpoint_dir: str = "checkpoints/encoder",
        log_dir: str = "logs/encoder",
    ):
        self.config = config
        self.audio_config = audio_config
        self.device = torch.device(config.device)

        # Create directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize models
        print("Initializing encoder...")
        self.encoder = LatentEncoder(audio_config).to(self.device)

        print("Loading vocoder...")
        self.vocoder = Vocoder().to(self.device)
        load_vocoder_weights(self.vocoder, vocoder_weights_dir)

        # Freeze vocoder
        for param in self.vocoder.parameters():
            param.requires_grad = False
        self.vocoder.eval()

        # Losses
        self.stft_loss = MultiScaleSTFTLoss()
        self.mel_loss = MelSpectrogramLoss(sample_rate=audio_config.sample_rate)
        self.kl_loss = KLDivergenceLoss()

        # Optimizer
        self.optimizer = optim.AdamW(
            self.encoder.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_steps,
        )

        # Mixed precision
        self.scaler = GradScaler(enabled=config.mixed_precision)

        # Logging
        self.writer = SummaryWriter(log_dir)
        self.global_step = 0

        # Dataset
        print(f"Loading dataset from {data_dir}...")
        self.dataset = TTSDataset(
            data_dir=data_dir,
            audio_config=audio_config,
            max_audio_len=config.max_audio_len,
        )

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=TTSCollator(audio_config),
            pin_memory=True,
            drop_last=True,
        )

    def train_step(self, batch: dict) -> dict:
        """Single training step."""
        audio = batch['audio'].to(self.device)
        audio_mask = batch['audio_mask'].to(self.device)

        self.optimizer.zero_grad()

        with autocast(enabled=self.config.mixed_precision):
            # Encode
            z, mu, logvar = self.encoder(audio)

            # Decode with frozen vocoder
            with torch.no_grad():
                # Apply latent mask
                latent_mask = batch['latent_mask'].to(self.device)
                z_masked = z * latent_mask

            # Vocoder forward (still in autocast for speed)
            recon_audio = self.vocoder(z_masked)

            # Trim or pad to match original length
            target_len = int(audio_mask.sum(dim=1).max().item())
            if recon_audio.shape[1] > target_len:
                recon_audio = recon_audio[:, :target_len]
            elif recon_audio.shape[1] < target_len:
                recon_audio = nn.functional.pad(recon_audio, (0, target_len - recon_audio.shape[1]))

            # Also trim target audio
            target_audio = audio[:, :target_len]

            # Compute losses
            stft_losses = self.stft_loss(recon_audio, target_audio)
            mel_loss = self.mel_loss(recon_audio, target_audio)
            kl = self.kl_loss(mu, logvar, latent_mask)

            # KL warmup
            kl_weight = min(1.0, self.global_step / self.config.kl_warmup_steps) * self.config.kl_weight

            total_loss = stft_losses['total'] + self.config.mel_weight * mel_loss + kl_weight * kl

        # Backward
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        return {
            'loss': total_loss.item(),
            'stft_loss': stft_losses['total'].item(),
            'mel_loss': mel_loss.item(),
            'kl_loss': kl.item(),
            'kl_weight': kl_weight,
        }

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.max_steps} steps...")

        self.encoder.train()
        data_iter = iter(self.dataloader)

        while self.global_step < self.config.max_steps:
            # Get batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                batch = next(data_iter)

            # Train step
            losses = self.train_step(batch)
            self.global_step += 1

            # Logging
            if self.global_step % self.config.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(f"Step {self.global_step}: loss={losses['loss']:.4f}, "
                      f"stft={losses['stft_loss']:.4f}, mel={losses['mel_loss']:.4f}, "
                      f"kl={losses['kl_loss']:.4f}, lr={lr:.2e}")

                for key, value in losses.items():
                    self.writer.add_scalar(f'train/{key}', value, self.global_step)
                self.writer.add_scalar('train/lr', lr, self.global_step)

            # Evaluation
            if self.global_step % self.config.eval_every == 0:
                self.evaluate()

            # Checkpointing
            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint()

        print("Training complete!")
        self.save_checkpoint(final=True)

    @torch.no_grad()
    def evaluate(self):
        """Evaluate on a sample."""
        self.encoder.eval()

        # Get a sample
        sample = self.dataset[0]
        audio = sample['audio'].unsqueeze(0).to(self.device)

        # Encode and decode
        z, mu, logvar = self.encoder(audio)
        recon = self.vocoder(z)

        # Log audio
        self.writer.add_audio('eval/original', audio[0], self.global_step, self.audio_config.sample_rate)
        self.writer.add_audio('eval/reconstructed', recon[0], self.global_step, self.audio_config.sample_rate)

        self.encoder.train()

    def save_checkpoint(self, final: bool = False):
        """Save model checkpoint."""
        suffix = 'final' if final else f'step_{self.global_step}'
        path = self.checkpoint_dir / f'encoder_{suffix}.pt'

        torch.save({
            'step': self.global_step,
            'encoder_state_dict': self.encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
        }, path)

        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['step']

        print(f"Loaded checkpoint from {path} at step {self.global_step}")


def main():
    parser = argparse.ArgumentParser(description='Train latent encoder')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to training data')
    parser.add_argument('--vocoder_weights', type=str, default='onnx_models/onnx',
                        help='Path to vocoder ONNX weights')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/encoder')
    parser.add_argument('--log_dir', type=str, default='logs/encoder')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--max_steps', type=int, default=100000)

    args = parser.parse_args()

    # Configs
    audio_config = AudioConfig()
    train_config = LatentEncoderTrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )

    # Trainer
    trainer = LatentEncoderTrainer(
        config=train_config,
        audio_config=audio_config,
        data_dir=args.data_dir,
        vocoder_weights_dir=args.vocoder_weights,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == '__main__':
    main()
