"""
Dataset classes for Supertonic TTS training.
"""
import os
import json
import random
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np

from .config import AudioConfig


class TTSDataset(Dataset):
    """
    Dataset for TTS training.

    Expected data format (metadata.json):
    [
        {
            "audio_path": "wavs/speaker1/001.wav",
            "text": "Hello world.",
            "language": "en",
            "speaker_id": "speaker1",
            "duration": 1.5  # Optional, in seconds
        },
        ...
    ]
    """

    def __init__(
        self,
        data_dir: str,
        metadata_file: str = "metadata.json",
        audio_config: AudioConfig = None,
        text_processor = None,
        max_audio_len: int = 44100 * 15,
        max_text_len: int = 512,
        cache_audio: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.audio_config = audio_config or AudioConfig()
        self.text_processor = text_processor
        self.max_audio_len = max_audio_len
        self.max_text_len = max_text_len
        self.cache_audio = cache_audio
        self._audio_cache = {}

        # Load metadata
        with open(self.data_dir / metadata_file, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        # Build speaker mapping
        self.speakers = sorted(set(item["speaker_id"] for item in self.metadata))
        self.speaker_to_idx = {s: i for i, s in enumerate(self.speakers)}

        print(f"Loaded {len(self.metadata)} samples from {len(self.speakers)} speakers")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.metadata[idx]

        # Load audio
        audio_path = self.data_dir / item["audio_path"]
        audio = self._load_audio(audio_path)

        # Process text
        text = item["text"]
        lang = item.get("language", "en")

        if self.text_processor is not None:
            text_ids, text_mask = self.text_processor([text], [lang])
            text_ids = torch.from_numpy(text_ids[0])
            text_mask = torch.from_numpy(text_mask[0])
        else:
            # Placeholder - return raw text for external processing
            text_ids = torch.zeros(1, dtype=torch.long)
            text_mask = torch.ones(1)

        # Speaker ID
        speaker_idx = self.speaker_to_idx[item["speaker_id"]]

        # Ground truth duration (if available)
        gt_duration = item.get("duration", len(audio) / self.audio_config.sample_rate)

        return {
            "audio": audio,
            "text_ids": text_ids,
            "text_mask": text_mask,
            "speaker_idx": speaker_idx,
            "gt_duration": gt_duration,
            "text": text,
            "language": lang,
        }

    def _load_audio(self, path: str) -> torch.Tensor:
        """Load and preprocess audio file."""
        path = str(path)

        if self.cache_audio and path in self._audio_cache:
            return self._audio_cache[path].clone()

        waveform, sr = torchaudio.load(path)

        # Convert to mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.audio_config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sr, self.audio_config.sample_rate
            )

        # Remove channel dimension
        waveform = waveform.squeeze(0)

        # Truncate if too long
        if len(waveform) > self.max_audio_len:
            waveform = waveform[:self.max_audio_len]

        if self.cache_audio:
            self._audio_cache[path] = waveform.clone()

        return waveform


class TTSCollator:
    """Collate function for variable-length TTS data."""

    def __init__(self, audio_config: AudioConfig = None):
        self.audio_config = audio_config or AudioConfig()

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        # Get max lengths
        max_audio_len = max(len(item["audio"]) for item in batch)
        max_text_len = max(len(item["text_ids"]) for item in batch)

        batch_size = len(batch)

        # Pad audio
        audio_padded = torch.zeros(batch_size, max_audio_len)
        audio_mask = torch.zeros(batch_size, max_audio_len)

        # Pad text
        text_ids_padded = torch.zeros(batch_size, max_text_len, dtype=torch.long)
        text_mask_padded = torch.zeros(batch_size, max_text_len)

        # Other tensors
        speaker_idx = torch.zeros(batch_size, dtype=torch.long)
        gt_duration = torch.zeros(batch_size)

        for i, item in enumerate(batch):
            # Audio
            audio_len = len(item["audio"])
            audio_padded[i, :audio_len] = item["audio"]
            audio_mask[i, :audio_len] = 1.0

            # Text
            text_len = len(item["text_ids"])
            text_ids_padded[i, :text_len] = item["text_ids"]
            text_mask_padded[i, :text_len] = item["text_mask"][:text_len] if len(item["text_mask"]) >= text_len else 1.0

            # Speaker
            speaker_idx[i] = item["speaker_idx"]

            # Duration
            gt_duration[i] = item["gt_duration"]

        # Compute latent length from audio
        latent_lengths = (audio_mask.sum(dim=1) / self.audio_config.hop_length / self.audio_config.latent_hop).long()
        max_latent_len = latent_lengths.max().item()

        # Create latent mask
        latent_mask = torch.zeros(batch_size, 1, max_latent_len)
        for i, ll in enumerate(latent_lengths):
            latent_mask[i, :, :ll] = 1.0

        return {
            "audio": audio_padded,
            "audio_mask": audio_mask,
            "text_ids": text_ids_padded,
            "text_mask": text_mask_padded.unsqueeze(1),  # (B, 1, T)
            "speaker_idx": speaker_idx,
            "gt_duration": gt_duration,
            "latent_mask": latent_mask,
            "latent_lengths": latent_lengths,
        }


def create_dataloader(
    data_dir: str,
    audio_config: AudioConfig = None,
    text_processor = None,
    batch_size: int = 16,
    num_workers: int = 4,
    shuffle: bool = True,
    **kwargs
) -> DataLoader:
    """Create a DataLoader for TTS training."""
    audio_config = audio_config or AudioConfig()

    dataset = TTSDataset(
        data_dir=data_dir,
        audio_config=audio_config,
        text_processor=text_processor,
        **kwargs
    )

    collator = TTSCollator(audio_config=audio_config)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )
