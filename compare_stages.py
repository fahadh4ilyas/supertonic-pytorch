"""
Stage-by-stage comparison of full TTS pipeline.
"""
import torch
import numpy as np
import onnxruntime as ort
import scipy.io.wavfile as wavfile
from compare_tts import UnicodeProcessor, load_voice_style

def main():
    print("=== Full TTS Pipeline Stage Comparison ===\n")

    # Setup
    text = "The quick brown fox jumps over the lazy dog. This is a longer sentence to test the text-to-speech pipeline quality."
    lang = "en"

    text_processor = UnicodeProcessor("assets/unicode_indexer.json")
    style = load_voice_style("assets/voice_styles/M1.json")
    text_ids_np, text_mask_np = text_processor([text], [lang])

    print(f"Text: '{text}'")
    print(f"Text IDs shape: {text_ids_np.shape}")

    # =========== ONNX ===========
    print("\n--- ONNX ---")
    onnx_dir = "onnx_models/onnx"

    # Duration predictor
    dp_session = ort.InferenceSession(f"{onnx_dir}/duration_predictor.onnx")
    duration_onnx = dp_session.run(None, {
        "text_ids": text_ids_np,
        "style_dp": style.dp,
        "text_mask": text_mask_np
    })[0]
    print(f"1. Duration (ONNX): {duration_onnx[0]:.4f}s")

    # Text encoder
    text_enc_session = ort.InferenceSession(f"{onnx_dir}/text_encoder.onnx")
    text_emb_onnx = text_enc_session.run(None, {
        "text_ids": text_ids_np,
        "style_ttl": style.ttl,
        "text_mask": text_mask_np
    })[0]
    print(f"2. Text embedding (ONNX): shape={text_emb_onnx.shape}, mean={text_emb_onnx.mean():.4f}, std={text_emb_onnx.std():.4f}")

    # Compute latent length
    latent_length = int(duration_onnx[0] * 44100 / 512 / 6)
    latent_length = max(latent_length, 1)
    print(f"3. Latent length: {latent_length}")

    # Create inputs for vector estimator
    latent_mask = np.ones((1, 1, latent_length), dtype=np.float32)
    np.random.seed(42)
    xt = np.random.randn(1, 144, latent_length).astype(np.float32)
    print(f"4. Initial noise: mean={xt.mean():.4f}, std={xt.std():.4f}")

    # Vector estimator (1 step) - NOTE: ONNX returns denoised_latent = xt + v*dt, PyTorch returns v
    vector_est_session = ort.InferenceSession(f"{onnx_dir}/vector_estimator.onnx")
    denoised_onnx_step1 = vector_est_session.run(None, {
        "noisy_latent": xt,
        "text_emb": text_emb_onnx,
        "style_ttl": style.ttl,
        "latent_mask": latent_mask,
        "text_mask": text_mask_np,
        "current_step": np.array([0], dtype=np.float32),
        "total_step": np.array([8], dtype=np.float32)
    })[0]
    # Extract v_pred from ONNX: v_pred = (denoised - xt) * total_step
    v_pred_onnx = (denoised_onnx_step1 - xt) * 8
    print(f"5. Vector prediction (ONNX): mean={v_pred_onnx.mean():.4f}, std={v_pred_onnx.std():.4f}")

    # Full flow matching - ONNX returns next_x directly, not velocity
    xt_onnx = xt.copy()
    for step in range(8):
        xt_onnx = vector_est_session.run(None, {
            "noisy_latent": xt_onnx,
            "text_emb": text_emb_onnx,
            "style_ttl": style.ttl,
            "latent_mask": latent_mask,
            "text_mask": text_mask_np,
            "current_step": np.array([step], dtype=np.float32),
            "total_step": np.array([8], dtype=np.float32)
        })[0]
    print(f"6. Final latent (ONNX): mean={xt_onnx.mean():.4f}, std={xt_onnx.std():.4f}")

    # Vocoder
    vocoder_session = ort.InferenceSession(f"{onnx_dir}/vocoder.onnx")
    wav_onnx = vocoder_session.run(None, {"latent": xt_onnx * latent_mask})[0]
    print(f"7. Audio (ONNX): samples={len(wav_onnx.flatten())}, range=[{wav_onnx.min():.3f}, {wav_onnx.max():.3f}]")

    # =========== PyTorch ===========
    print("\n--- PyTorch ---")
    from supertonic_v2_pytorch import load_all_models

    models = load_all_models()

    text_ids_t = torch.from_numpy(text_ids_np)
    text_mask_t = torch.from_numpy(text_mask_np)
    style_ttl_t = torch.from_numpy(style.ttl)
    style_dp_t = torch.from_numpy(style.dp)

    with torch.no_grad():
        # Duration predictor
        duration_pt = models['duration_predictor'](text_ids_t, style_dp_t, text_mask_t)
        print(f"1. Duration (PyTorch): {duration_pt.item():.4f}s")

        # Text encoder
        text_emb_pt = models['text_encoder'](text_ids_t, style_ttl_t, text_mask_t)
        print(f"2. Text embedding (PyTorch): shape={text_emb_pt.shape}, mean={text_emb_pt.mean():.4f}, std={text_emb_pt.std():.4f}")
        print(f"   Text embedding diff: {np.abs(text_emb_onnx - text_emb_pt.numpy()).max():.6f}")

        # Create latent inputs
        latent_mask_t = torch.from_numpy(latent_mask)
        torch.manual_seed(42)
        np.random.seed(42)
        xt_pt = torch.from_numpy(xt.copy())
        print(f"4. Initial noise: mean={xt_pt.mean():.4f}, std={xt_pt.std():.4f}")

        # Vector estimator (1 step)
        current_step_t = torch.tensor([0], dtype=torch.float32)
        total_step_t = torch.tensor([8], dtype=torch.float32)
        v_pred_pt = models['vector_estimator'](
            xt_pt, text_emb_pt, style_ttl_t, latent_mask_t, text_mask_t,
            current_step_t, total_step_t
        )
        print(f"5. Vector prediction (PyTorch): mean={v_pred_pt.mean():.4f}, std={v_pred_pt.std():.4f}")
        print(f"   Vector pred diff: {np.abs(v_pred_onnx - v_pred_pt.numpy()).max():.6f}")

        # Full flow matching
        dt = 1.0 / 8
        xt_pt_flow = torch.from_numpy(xt.copy())
        for step in range(8):
            current_step_t = torch.tensor([step], dtype=torch.float32)
            v_pred = models['vector_estimator'](
                xt_pt_flow, text_emb_pt, style_ttl_t, latent_mask_t, text_mask_t,
                current_step_t, total_step_t
            )
            xt_pt_flow = xt_pt_flow + v_pred * dt
        print(f"6. Final latent (PyTorch): mean={xt_pt_flow.mean():.4f}, std={xt_pt_flow.std():.4f}")
        print(f"   Final latent diff: {np.abs(xt_onnx - xt_pt_flow.numpy()).max():.6f}")

        # Vocoder
        wav_pt = models['vocoder'](xt_pt_flow * latent_mask_t)
        print(f"7. Audio (PyTorch): samples={len(wav_pt.flatten())}, range=[{wav_pt.min():.3f}, {wav_pt.max():.3f}]")
        print(f"   Audio diff: {np.abs(wav_onnx.flatten() - wav_pt.numpy().flatten()).max():.6f}")

    # Save audio samples
    print("\n--- Saving Audio Samples ---")
    sample_rate = 44100

    # Normalize and convert to int16
    wav_onnx_flat = wav_onnx.flatten()
    wav_pt_flat = wav_pt.numpy().flatten()

    # Normalize to [-1, 1] range then scale to int16
    wav_onnx_norm = wav_onnx_flat / max(abs(wav_onnx_flat.max()), abs(wav_onnx_flat.min()))
    wav_pt_norm = wav_pt_flat / max(abs(wav_pt_flat.max()), abs(wav_pt_flat.min()))

    wav_onnx_int16 = (wav_onnx_norm * 32767).astype(np.int16)
    wav_pt_int16 = (wav_pt_norm * 32767).astype(np.int16)

    wavfile.write("output_onnx.wav", sample_rate, wav_onnx_int16)
    wavfile.write("output_pytorch.wav", sample_rate, wav_pt_int16)

    # Also save non-normalized versions to compare raw output
    wavfile.write("output_onnx_raw.wav", sample_rate, (wav_onnx_flat * 32767).astype(np.int16))
    wavfile.write("output_pytorch_raw.wav", sample_rate, (wav_pt_flat * 32767).astype(np.int16))

    print(f"Saved: output_onnx.wav ({len(wav_onnx_int16)} samples, {len(wav_onnx_int16)/sample_rate:.2f}s)")
    print(f"Saved: output_pytorch.wav ({len(wav_pt_int16)} samples, {len(wav_pt_int16)/sample_rate:.2f}s)")
    print(f"Saved: output_onnx_raw.wav, output_pytorch_raw.wav (without normalization)")

if __name__ == "__main__":
    main()
