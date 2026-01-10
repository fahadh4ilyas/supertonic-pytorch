# Supertonic TTS Training

This directory contains training code for the Supertonic TTS model.

## Training Phases

Training is done in 3 phases:

### Phase 1: Latent Encoder
Train a VAE encoder to convert audio waveforms to the 144-dim latent space.

```bash
python -m training.train_encoder \
    --data_dir /path/to/data \
    --vocoder_weights onnx_models/onnx \
    --batch_size 8 \
    --max_steps 100000
```

### Phase 2: Duration Predictor
Train the duration predictor using ground truth durations from forced alignment.

```bash
python -m training.train_duration \
    --data_dir /path/to/data \
    --onnx_weights onnx_models/onnx \
    --batch_size 32 \
    --max_steps 50000
```

### Phase 3: Flow Matching
Train the Text Encoder and Vector Estimator jointly with flow matching.

```bash
python -m training.train_flow \
    --data_dir /path/to/data \
    --encoder_checkpoint checkpoints/encoder/encoder_final.pt \
    --onnx_weights onnx_models/onnx \
    --batch_size 16 \
    --max_steps 300000
```

## Data Format

Prepare your data in the following format:

```
data_dir/
├── metadata.json
└── wavs/
    ├── speaker1/
    │   ├── 001.wav
    │   └── 002.wav
    └── speaker2/
        └── 001.wav
```

The `metadata.json` should contain:

```json
[
    {
        "audio_path": "wavs/speaker1/001.wav",
        "text": "Hello world.",
        "language": "en",
        "speaker_id": "speaker1",
        "duration": 1.5
    }
]
```

## Requirements

- PyTorch >= 2.0
- torchaudio
- tensorboard
- numpy

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Training Pipeline                     │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Phase 1: Latent Encoder (VAE)                          │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐              │
│  │  Audio  │ -> │ Encoder │ -> │ Vocoder │ -> Recon     │
│  └─────────┘    └─────────┘    └─────────┘ (frozen)     │
│                      │                                   │
│                      v                                   │
│                 z ~ N(μ, σ)                              │
│                                                          │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Phase 2: Duration Predictor                            │
│  ┌─────────┐    ┌──────────┐                            │
│  │  Text   │ -> │ Duration │ -> Duration (seconds)      │
│  │ + Style │    │Predictor │                            │
│  └─────────┘    └──────────┘                            │
│                                                          │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Phase 3: Flow Matching                                  │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐              │
│  │  Text   │ -> │  Text   │ -> │ Vector  │ -> v_pred    │
│  │ + Style │    │ Encoder │    │Estimator│              │
│  └─────────┘    └─────────┘    └─────────┘              │
│                                      │                   │
│            x_t = (1-t)·x₀ + t·x₁ ----┘                  │
│            Loss = MSE(v_pred, x₁ - x₀)                  │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Flow Matching Details

The Vector Estimator is trained with optimal transport conditional flow matching:

1. Sample target latent `x₁` from encoder
2. Sample noise `x₀ ~ N(0, I)`
3. Sample time `t ~ U(0, 1)`
4. Interpolate: `x_t = (1-t)·x₀ + t·x₁`
5. Compute true velocity: `v_true = x₁ - x₀`
6. Predict velocity: `v_pred = model(x_t, text_emb, style, t)`
7. Loss: `MSE(v_pred, v_true)`

At inference, we start from noise and integrate:
```
x₀ ~ N(0, I)
for step in range(num_steps):
    v = model(x_t, text_emb, style, t)
    x_{t+dt} = x_t + v · dt
```
