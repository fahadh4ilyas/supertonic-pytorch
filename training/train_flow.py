"""
Training script for Flow Matching (Phase 3).

This trains the Text Encoder and Vector Estimator jointly using
the flow matching objective.
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.config import AudioConfig, FlowMatchingTrainConfig, ModelConfig
from training.dataset import TTSDataset, TTSCollator
from training.latent_encoder import LatentEncoder
from training.speaker_encoder import LearnedSpeakerEmbedding
from training.losses import FlowMatchingLoss, CFGFlowMatchingLoss

from supertonic_v2_pytorch import (
    TextEncoder, VectorEstimator, Vocoder,
    load_all_models, UnicodeProcessor
)


class FlowMatchingTrainer:
    """Trainer for flow matching (Text Encoder + Vector Estimator)."""

    def __init__(
        self,
        config: FlowMatchingTrainConfig,
        audio_config: AudioConfig,
        model_config: ModelConfig,
        data_dir: str,
        encoder_checkpoint: str,
        onnx_weights_dir: str = "onnx_models/onnx",
        checkpoint_dir: str = "checkpoints/flow",
        log_dir: str = "logs/flow",
        num_speakers: int = 10,
    ):
        self.config = config
        self.audio_config = audio_config
        self.model_config = model_config
        self.device = torch.device(config.device)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print("Loading models...")

        # Load pre-trained models as initialization
        pretrained = load_all_models(onnx_weights_dir)

        # Models to train
        self.text_encoder = pretrained['text_encoder'].to(self.device)
        self.vector_estimator = pretrained['vector_estimator'].to(self.device)

        # Frozen models
        self.vocoder = pretrained['vocoder'].to(self.device)
        for param in self.vocoder.parameters():
            param.requires_grad = False
        self.vocoder.eval()

        # Load trained latent encoder
        print(f"Loading latent encoder from {encoder_checkpoint}...")
        self.latent_encoder = LatentEncoder(audio_config).to(self.device)
        encoder_ckpt = torch.load(encoder_checkpoint, map_location=self.device)
        self.latent_encoder.load_state_dict(encoder_ckpt['encoder_state_dict'])
        for param in self.latent_encoder.parameters():
            param.requires_grad = False
        self.latent_encoder.eval()

        # Speaker embeddings
        self.speaker_encoder = LearnedSpeakerEmbedding(
            num_speakers=num_speakers,
            num_tokens=model_config.style_num_tokens,
            token_dim=model_config.style_dim,
        ).to(self.device)

        # Text processor
        self.text_processor = UnicodeProcessor(f"{onnx_weights_dir}/../assets/unicode_indexer.json")

        # Loss
        if config.use_cfg:
            self.flow_loss = CFGFlowMatchingLoss(dropout_prob=config.cfg_dropout)
        else:
            self.flow_loss = FlowMatchingLoss()

        # Optimizer with different LR for text encoder
        params = [
            {'params': self.vector_estimator.parameters(), 'lr': config.learning_rate},
            {'params': self.speaker_encoder.parameters(), 'lr': config.learning_rate},
        ]
        if config.train_text_encoder:
            params.append({
                'params': self.text_encoder.parameters(),
                'lr': config.learning_rate * config.text_encoder_lr_scale,
            })

        self.optimizer = optim.AdamW(params, weight_decay=config.weight_decay, betas=config.betas)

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
        audio = batch['audio'].to(self.device)
        text_ids = batch['text_ids'].to(self.device)
        text_mask = batch['text_mask'].to(self.device)
        speaker_idx = batch['speaker_idx'].to(self.device)
        latent_mask = batch['latent_mask'].to(self.device)

        self.optimizer.zero_grad()

        with autocast(enabled=self.config.mixed_precision):
            # Get target latents from frozen encoder
            with torch.no_grad():
                z_target, _, _ = self.latent_encoder(audio)
                z_target = z_target * latent_mask

            # Get style tokens
            style_ttl, style_dp = self.speaker_encoder(speaker_idx)

            # Text encoding
            if self.config.train_text_encoder:
                text_emb = self.text_encoder(text_ids, style_ttl, text_mask)
            else:
                with torch.no_grad():
                    text_emb = self.text_encoder(text_ids, style_ttl, text_mask)

            # Flow matching loss
            losses = self.flow_loss(
                model=self.vector_estimator,
                x_1=z_target,
                text_emb=text_emb,
                style=style_ttl,
                latent_mask=latent_mask,
                text_mask=text_mask,
                num_steps=self.model_config.num_flow_steps,
            )

            total_loss = losses['flow_matching']

        # Backward
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.vector_estimator.parameters(), self.config.grad_clip)
        if self.config.train_text_encoder:
            torch.nn.utils.clip_grad_norm_(self.text_encoder.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        return {'loss': total_loss.item()}

    @torch.no_grad()
    def inference(self, text: str, speaker_idx: int, lang: str = "en") -> torch.Tensor:
        """Generate audio from text."""
        self.text_encoder.eval()
        self.vector_estimator.eval()

        # Process text
        text_ids, text_mask = self.text_processor([text], [lang])
        text_ids = torch.from_numpy(text_ids).to(self.device)
        text_mask = torch.from_numpy(text_mask).to(self.device)

        # Get style
        speaker_t = torch.tensor([speaker_idx], device=self.device)
        style_ttl, style_dp = self.speaker_encoder(speaker_t)

        # Text encoding
        text_emb = self.text_encoder(text_ids, style_ttl, text_mask.unsqueeze(1))

        # Estimate duration (use fixed for now, or integrate duration predictor)
        duration_sec = len(text) * 0.08  # Rough estimate
        latent_len = self.audio_config.duration_to_latent_length(duration_sec)
        latent_len = max(latent_len, 1)

        # Create latent mask
        latent_mask = torch.ones(1, 1, latent_len, device=self.device)

        # Start from noise
        z = torch.randn(1, 144, latent_len, device=self.device)

        # Flow matching inference
        num_steps = self.model_config.num_flow_steps
        dt = 1.0 / num_steps

        for step in range(num_steps):
            current_step = torch.tensor([step], device=self.device, dtype=torch.float32)
            total_step = torch.tensor([num_steps], device=self.device, dtype=torch.float32)

            v = self.vector_estimator(
                z, text_emb, style_ttl, latent_mask, text_mask.unsqueeze(1),
                current_step, total_step
            )
            z = z + v * dt

        # Decode
        audio = self.vocoder(z * latent_mask)

        self.text_encoder.train()
        self.vector_estimator.train()

        return audio.squeeze(0)

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.max_steps} steps...")

        self.text_encoder.train()
        self.vector_estimator.train()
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
                print(f"Step {self.global_step}: loss={losses['loss']:.4f}, lr={lr:.2e}")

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
        """Generate sample audio for evaluation."""
        test_texts = [
            "Hello, this is a test of the text to speech system.",
            "The quick brown fox jumps over the lazy dog.",
        ]

        for i, text in enumerate(test_texts):
            audio = self.inference(text, speaker_idx=0)
            self.writer.add_audio(
                f'eval/sample_{i}', audio, self.global_step,
                self.audio_config.sample_rate
            )

    def save_checkpoint(self, final: bool = False):
        """Save checkpoint."""
        suffix = 'final' if final else f'step_{self.global_step}'
        path = self.checkpoint_dir / f'flow_{suffix}.pt'

        torch.save({
            'step': self.global_step,
            'text_encoder_state_dict': self.text_encoder.state_dict(),
            'vector_estimator_state_dict': self.vector_estimator.state_dict(),
            'speaker_encoder_state_dict': self.speaker_encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
        }, path)

        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.text_encoder.load_state_dict(checkpoint['text_encoder_state_dict'])
        self.vector_estimator.load_state_dict(checkpoint['vector_estimator_state_dict'])
        self.speaker_encoder.load_state_dict(checkpoint['speaker_encoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['step']

        print(f"Loaded checkpoint from {path} at step {self.global_step}")


def main():
    parser = argparse.ArgumentParser(description='Train flow matching')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--encoder_checkpoint', type=str, required=True,
                        help='Path to trained latent encoder checkpoint')
    parser.add_argument('--onnx_weights', type=str, default='onnx_models/onnx')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/flow')
    parser.add_argument('--log_dir', type=str, default='logs/flow')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--max_steps', type=int, default=300000)
    parser.add_argument('--num_speakers', type=int, default=10)

    args = parser.parse_args()

    audio_config = AudioConfig()
    model_config = ModelConfig()
    train_config = FlowMatchingTrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )

    trainer = FlowMatchingTrainer(
        config=train_config,
        audio_config=audio_config,
        model_config=model_config,
        data_dir=args.data_dir,
        encoder_checkpoint=args.encoder_checkpoint,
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
