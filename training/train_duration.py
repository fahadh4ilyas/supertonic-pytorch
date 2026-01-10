"""
Training script for the Duration Predictor (Phase 2).
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.config import AudioConfig, DurationTrainConfig, ModelConfig
from training.dataset import TTSDataset, TTSCollator
from training.speaker_encoder import LearnedSpeakerEmbedding
from training.losses import DurationLoss

from supertonic_v2_pytorch import DurationPredictor, load_all_models, UnicodeProcessor


class DurationTrainer:
    """Trainer for the duration predictor."""

    def __init__(
        self,
        config: DurationTrainConfig,
        audio_config: AudioConfig,
        model_config: ModelConfig,
        data_dir: str,
        onnx_weights_dir: str = "onnx_models/onnx",
        checkpoint_dir: str = "checkpoints/duration",
        log_dir: str = "logs/duration",
        num_speakers: int = 10,
    ):
        self.config = config
        self.audio_config = audio_config
        self.device = torch.device(config.device)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print("Loading models...")
        pretrained = load_all_models(onnx_weights_dir)

        # Duration predictor (initialize from pretrained or train from scratch)
        self.duration_predictor = pretrained['duration_predictor'].to(self.device)

        # Speaker embeddings
        self.speaker_encoder = LearnedSpeakerEmbedding(
            num_speakers=num_speakers,
            num_tokens=model_config.style_num_tokens,
            token_dim=model_config.style_dim,
        ).to(self.device)

        # Text processor
        self.text_processor = UnicodeProcessor(f"{onnx_weights_dir}/../assets/unicode_indexer.json")

        # Loss
        self.loss_fn = DurationLoss(loss_type='l1')

        # Optimizer
        params = list(self.duration_predictor.parameters()) + list(self.speaker_encoder.parameters())
        self.optimizer = optim.AdamW(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.max_steps
        )

        self.scaler = GradScaler(enabled=config.mixed_precision)
        self.writer = SummaryWriter(log_dir)
        self.global_step = 0

        # Dataset
        print(f"Loading dataset from {data_dir}...")
        self.dataset = TTSDataset(
            data_dir=data_dir,
            audio_config=audio_config,
            text_processor=self.text_processor,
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
        text_ids = batch['text_ids'].to(self.device)
        text_mask = batch['text_mask'].to(self.device)
        speaker_idx = batch['speaker_idx'].to(self.device)
        gt_duration = batch['gt_duration'].to(self.device)

        self.optimizer.zero_grad()

        with autocast(enabled=self.config.mixed_precision):
            # Get style tokens (using dp style)
            _, style_dp = self.speaker_encoder(speaker_idx)

            # Predict duration
            pred_duration = self.duration_predictor(text_ids, style_dp, text_mask)

            # Loss
            loss = self.loss_fn(pred_duration.squeeze(-1), gt_duration)

        # Backward
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.duration_predictor.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        # Compute metrics
        with torch.no_grad():
            mae = (pred_duration.squeeze(-1) - gt_duration).abs().mean()
            rel_error = ((pred_duration.squeeze(-1) - gt_duration).abs() / (gt_duration + 1e-8)).mean()

        return {
            'loss': loss.item(),
            'mae': mae.item(),
            'rel_error': rel_error.item() * 100,  # Percentage
        }

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.max_steps} steps...")

        self.duration_predictor.train()
        data_iter = iter(self.dataloader)

        while self.global_step < self.config.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                batch = next(data_iter)

            losses = self.train_step(batch)
            self.global_step += 1

            if self.global_step % self.config.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(f"Step {self.global_step}: loss={losses['loss']:.4f}, "
                      f"MAE={losses['mae']:.3f}s, RelErr={losses['rel_error']:.1f}%, lr={lr:.2e}")

                for key, value in losses.items():
                    self.writer.add_scalar(f'train/{key}', value, self.global_step)
                self.writer.add_scalar('train/lr', lr, self.global_step)

            if self.global_step % self.config.eval_every == 0:
                self.evaluate()

            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint()

        print("Training complete!")
        self.save_checkpoint(final=True)

    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set."""
        self.duration_predictor.eval()

        total_mae = 0
        total_count = 0

        for i, batch in enumerate(self.dataloader):
            if i >= 10:  # Evaluate on 10 batches
                break

            text_ids = batch['text_ids'].to(self.device)
            text_mask = batch['text_mask'].to(self.device)
            speaker_idx = batch['speaker_idx'].to(self.device)
            gt_duration = batch['gt_duration'].to(self.device)

            _, style_dp = self.speaker_encoder(speaker_idx)
            pred_duration = self.duration_predictor(text_ids, style_dp, text_mask)

            mae = (pred_duration.squeeze(-1) - gt_duration).abs().sum()
            total_mae += mae.item()
            total_count += gt_duration.shape[0]

        avg_mae = total_mae / total_count
        self.writer.add_scalar('eval/mae', avg_mae, self.global_step)
        print(f"Eval MAE: {avg_mae:.3f}s")

        self.duration_predictor.train()

    def save_checkpoint(self, final: bool = False):
        """Save checkpoint."""
        suffix = 'final' if final else f'step_{self.global_step}'
        path = self.checkpoint_dir / f'duration_{suffix}.pt'

        torch.save({
            'step': self.global_step,
            'duration_predictor_state_dict': self.duration_predictor.state_dict(),
            'speaker_encoder_state_dict': self.speaker_encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
        }, path)

        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.duration_predictor.load_state_dict(checkpoint['duration_predictor_state_dict'])
        self.speaker_encoder.load_state_dict(checkpoint['speaker_encoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['step']

        print(f"Loaded checkpoint from {path} at step {self.global_step}")


def main():
    parser = argparse.ArgumentParser(description='Train duration predictor')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--onnx_weights', type=str, default='onnx_models/onnx')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/duration')
    parser.add_argument('--log_dir', type=str, default='logs/duration')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--max_steps', type=int, default=50000)
    parser.add_argument('--num_speakers', type=int, default=10)

    args = parser.parse_args()

    audio_config = AudioConfig()
    model_config = ModelConfig()
    train_config = DurationTrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )

    trainer = DurationTrainer(
        config=train_config,
        audio_config=audio_config,
        model_config=model_config,
        data_dir=args.data_dir,
        onnx_weights_dir=args.onnx_weights,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        num_speakers=args.num_speakers,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == '__main__':
    main()
