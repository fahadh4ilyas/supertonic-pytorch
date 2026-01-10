"""
Generate audio using our PyTorch implementation for comparison.
Uses ONNX Duration Predictor (for correct duration) with PyTorch for other components.
"""
import torch
import numpy as np
import wave
import onnxruntime as ort

def main():
    from supertonic_v2_pytorch import load_all_models
    from compare_tts import UnicodeProcessor, load_voice_style

    print("=== PyTorch TTS Audio Generation (Hybrid) ===\n")

    # Load PyTorch models
    models = load_all_models()

    # Load ONNX Duration Predictor (for correct duration with relative position attention)
    dp_onnx = ort.InferenceSession("supertonic_fresh/py/assets/onnx/duration_predictor.onnx")
    print("Loaded ONNX Duration Predictor for accurate duration\n")

    # Test inputs
    text_processor = UnicodeProcessor("assets/unicode_indexer.json")
    style = load_voice_style("assets/voice_styles/M1.json")

    text = """Performance testing is the general name for tests that check how the system behaves and performs. Performance testing examines the responsiveness, stability, scalability, reliability, speed, and resource usage of your software. Before performance testing, it's important to determine your system's business goals, so you can tell if your system behaves satisfactorily or not according to your customers' needs."""
    lang = "en"

    print(f"Text: '{text[:80]}...'")
    print(f"Language: {lang}")

    # Process text
    text_ids, text_mask = text_processor([text], [lang])
    print(f"Tokens: {text_ids.shape[1]}")

    # Convert to tensors
    text_ids_t = torch.from_numpy(text_ids)
    text_mask_t = torch.from_numpy(text_mask)
    style_ttl_t = torch.from_numpy(style.ttl)
    style_dp_t = torch.from_numpy(style.dp)

    te = models['text_encoder']
    ve = models['vector_estimator']
    vocoder = models['vocoder']

    te.eval()
    ve.eval()
    vocoder.eval()

    with torch.no_grad():
        # Duration prediction using ONNX (correct with relative position attention)
        print("\nRunning ONNX Duration Predictor...")
        dur_pred = dp_onnx.run(None, {
            'text_ids': text_ids,
            'style_dp': style.dp,
            'text_mask': text_mask
        })[0]
        dur = dur_pred[0]
        print(f"  Predicted duration: {dur:.2f}s")

        # Text encoding
        print("Running Text Encoder...")
        text_emb = te(text_ids_t, style_ttl_t, text_mask_t)
        print(f"  Text embedding shape: {text_emb.shape}")

        # Sample noisy latent
        sample_rate = 44100
        base_chunk_size = 512
        chunk_compress_factor = 6
        ldim = 24

        wav_length = int(dur * sample_rate)
        chunk_size = base_chunk_size * chunk_compress_factor
        latent_len = int((wav_length + chunk_size - 1) / chunk_size)
        latent_dim = ldim * chunk_compress_factor

        # Use fixed seed for reproducibility
        torch.manual_seed(42)
        noisy_latent = torch.randn(1, latent_dim, latent_len)

        # Create latent mask (shape: [B, 1, latent_len])
        latent_length_value = (wav_length + chunk_size - 1) // chunk_size
        ids = torch.arange(latent_len).unsqueeze(0)  # [1, latent_len]
        latent_lengths_t = torch.tensor([latent_length_value])  # [1]
        latent_mask = (ids < latent_lengths_t.unsqueeze(1)).float().unsqueeze(1)  # [1, 1, latent_len]
        noisy_latent = noisy_latent * latent_mask

        print(f"  noisy_latent shape: {noisy_latent.shape}")
        print(f"  latent_mask shape: {latent_mask.shape}")
        print(f"  text_mask shape: {text_mask_t.shape}")

        # Run diffusion steps
        total_step = 8
        print(f"Running Vector Estimator ({total_step} steps)...")
        xt = noisy_latent

        for step in range(total_step):
            current_step = torch.tensor([step], dtype=torch.float32)
            total_step_t = torch.tensor([total_step], dtype=torch.float32)

            v_pred = ve(xt, text_emb, style_ttl_t, latent_mask, text_mask_t, current_step, total_step_t)
            # Apply denoising step (matching ONNX behavior)
            xt = xt + v_pred / total_step

        print(f"  Final latent shape: {xt.shape}")

        # Vocoder
        print("Running Vocoder...")
        wav = vocoder(xt)
        print(f"  Wav shape: {wav.shape}")

    # Trim to predicted duration
    wav_samples = int(dur * sample_rate)
    wav_trimmed = wav[0, :wav_samples].numpy()

    # Normalize and convert to int16
    wav_normalized = wav_trimmed / np.abs(wav_trimmed).max() * 0.95
    wav_int16 = (wav_normalized * 32767).astype(np.int16)

    # Save as WAV
    output_path = "performance_testing_pytorch.wav"
    with wave.open(output_path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(wav_int16.tobytes())

    print(f"\nSaved: {output_path}")
    print(f"Duration: {len(wav_int16) / sample_rate:.2f}s")
    print("\n=== Done ===")

if __name__ == "__main__":
    main()
