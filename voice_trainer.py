#!/usr/bin/env python3
"""
PersonaPlex Voice Trainer v3 — Generate custom .pt voice prompts from reference audio.

First-ever open-source tool for creating PersonaPlex-compatible voice prompts on Apple Silicon.
Pipeline reverse-engineered from NVIDIA's PyTorch lm.py (LMGen._step_voice_prompt_frame).

The key insight: reference audio goes as moshi_tokens (ASSISTANT side), while the user side
gets a sine wave. The embeddings are captured via embed_codes() on the prepared input at
each autoregressive step, and the final cache state is saved alongside them.

Usage:
    python3 clone_voice.py voices/custom/marcus_reference.wav --output voices/custom/MARCUS.pt

Requirements:
    - PersonaPlex MLX (personaplex-mlx)
    - rustymimi, sphn, mlx, numpy, torch, sentencepiece

License: MIT — https://github.com/antigravity/personaplex-voice-trainer
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PERSONAPLEX_DIR = Path(__file__).parent.parent / "personaplex-mlx"
sys.path.insert(0, str(PERSONAPLEX_DIR))

# NVIDIA constants (from lm.py)
SINE_TOKENS = np.array([430, 1268, 381, 1611, 1095, 1495, 56, 472], dtype=np.int64)
SILENCE_TOKENS = np.array([948, 243, 1178, 546, 1736, 1030, 1978, 2008], dtype=np.int64)
AUDIO_TOKENS_PER_STREAM = 8
FRAME_RATE_HZ = 12.5


def normalize_audio_lufs(pcm: np.ndarray, sr: int, target_lufs: float = -24.0) -> np.ndarray:
    """Normalize audio to target LUFS (loudness units).
    
    NVIDIA normalizes voice prompts to -24 LUFS before encoding.
    Uses a simplified RMS-based approximation when pyloudnorm is unavailable.
    """
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        # pyloudnorm expects shape (samples, channels)
        if pcm.ndim == 1:
            loudness = meter.integrated_loudness(pcm[:, np.newaxis])
        else:
            loudness = meter.integrated_loudness(pcm.T)
        delta = target_lufs - loudness
        gain = 10 ** (delta / 20.0)
        return pcm * gain
    except ImportError:
        # Fallback: simple RMS normalization
        rms = np.sqrt(np.mean(pcm ** 2))
        if rms < 1e-8:
            return pcm
        # Approximate -24 LUFS as target RMS
        target_rms = 10 ** (target_lufs / 20.0)
        return pcm * (target_rms / rms)


def main():
    parser = argparse.ArgumentParser(
        description="PersonaPlex Voice Trainer — Generate custom voice prompts from reference audio"
    )
    parser.add_argument("audio", type=str, help="Path to reference WAV file (any sample rate)")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output .pt file path")
    parser.add_argument("--hf-repo", type=str, default="nvidia/personaplex-7b-v1")
    parser.add_argument("-q", "--quantize", type=int, default=4, choices=[4, 8])
    parser.add_argument("--max-seconds", type=float, default=10.0,
                        help="Max seconds of reference audio (default: 10)")
    parser.add_argument("--target-lufs", type=float, default=-24.0,
                        help="Target LUFS for normalization (default: -24)")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.audio).stem.upper()
        args.output = str(Path(args.audio).parent / f"{stem}.pt")

    print("=" * 60)
    print("  🎙️  PersonaPlex Voice Trainer v3")
    print("  First open-source voice prompt generator for PersonaPlex")
    print("  Pipeline: NVIDIA lm.py → MLX (Apple Silicon)")
    print("=" * 60)
    print()

    # ── Step 1: Load & normalize reference audio ──────────────
    print(f"📂 Loading audio: {args.audio}")
    import sphn
    
    # Load at model sample rate (24kHz for Mimi)
    SAMPLE_RATE = 24000
    pcm_data, sr = sphn.read(args.audio, sample_rate=SAMPLE_RATE)
    
    if len(pcm_data.shape) > 1:
        pcm_data = pcm_data[0] if pcm_data.shape[0] < pcm_data.shape[-1] else pcm_data[:, 0]
    
    # Trim to max seconds
    max_samples = int(args.max_seconds * SAMPLE_RATE)
    if pcm_data.shape[-1] > max_samples:
        pcm_data = pcm_data[:max_samples]
    
    duration = pcm_data.shape[-1] / SAMPLE_RATE
    print(f"   Duration: {duration:.1f}s, Sample rate: {SAMPLE_RATE}Hz")
    
    # Normalize to -24 LUFS (matching NVIDIA's pipeline)
    pcm_data = normalize_audio_lufs(pcm_data, SAMPLE_RATE, args.target_lufs)
    print(f"   Normalized to {args.target_lufs} LUFS")
    
    # ── Step 2: Load PersonaPlex model ────────────────────────
    print()
    print("🧠 Loading PersonaPlex model...")
    
    import mlx.core as mx
    import mlx.nn as nn
    import rustymimi
    
    from personaplex_mlx import models, utils
    from personaplex_mlx.persona_utils import (
        get_lm_config,
        get_or_download_mimi,
        get_or_download_model_file,
        seed_all,
        load_lm_weights,
    )
    
    seed_all(299792458)
    
    lm_config = get_lm_config(None, args.hf_repo)
    model_file, _ = get_or_download_model_file(args.hf_repo, args.quantize, None)
    mimi_file = get_or_download_mimi(args.hf_repo, None)
    
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    load_lm_weights(model, lm_config, model_file, args.quantize)
    print("   ✅ Model loaded")
    
    # ── Step 3: Create LmGen and initialize streaming ─────────
    print()
    print("🔧 Initializing generator...")
    
    gen = models.LmGen(
        model=model,
        max_steps=4000,
        text_sampler=utils.Sampler(temp=0.7, top_k=25),
        audio_sampler=utils.Sampler(temp=0.8, top_k=250),
        check=False,
    )
    
    print(f"   assistant_codebooks: {gen.assistant_codebooks}")
    print(f"   user_codebooks: {gen.user_codebooks}")
    print(f"   cache_len: {gen.cache_len}")
    print(f"   delays: {gen.delays}")
    
    # ── Step 4: Encode audio through Mimi ─────────────────────
    print()
    print("🎵 Encoding reference audio through Mimi...")
    
    FRAME_SIZE = int(SAMPLE_RATE / FRAME_RATE_HZ)  # 1920 samples @ 24kHz
    audio_tokenizer = rustymimi.Tokenizer(mimi_file, num_codebooks=AUDIO_TOKENS_PER_STREAM)
    
    # Iterate audio in frame-sized chunks (matching NVIDIA's _iterate_audio)
    frames = []
    remaining = pcm_data.copy()
    while remaining.shape[-1] > 0:
        chunk = remaining[:FRAME_SIZE]
        remaining = remaining[FRAME_SIZE:]
        # Pad last frame if needed
        if chunk.shape[-1] < FRAME_SIZE:
            chunk = np.concatenate([chunk, np.zeros(FRAME_SIZE - chunk.shape[-1])], axis=-1)
        frames.append(chunk)
    
    print(f"   {len(frames)} frames ({len(frames) * FRAME_SIZE / SAMPLE_RATE:.1f}s)")
    
    # Encode all frames through Mimi to get [1, 8, 1] tokens per frame
    encoded_frames = []
    for frame in frames:
        if frame.ndim == 1:
            frame = frame[np.newaxis, np.newaxis, :]  # [1, 1, T]
        encoded = audio_tokenizer.encode_step(frame)
        # encoded shape: [1, codebooks, 1] or similar
        tokens = np.array(encoded).flatten()[:AUDIO_TOKENS_PER_STREAM]
        encoded_frames.append(tokens)
    
    print(f"   ✅ Encoded {len(encoded_frames)} frames through Mimi")
    
    # ── Step 5: Autoregressive voice prompt generation ────────
    # THIS IS THE KEY DIFFERENCE FROM v2:
    # - Reference audio goes as moshi_tokens (ASSISTANT side)
    # - User side gets sine wave tokens
    # - Text is zero (padding token 3)
    # - Embeddings are captured via return_embeddings=True
    # - Cache builds up autoregressively through step()
    #
    # Source: NVIDIA/personaplex lm.py _step_voice_prompt_frame()
    
    print()
    print("🔮 Running autoregressive voice prompt generation...")
    print("   (moshi_tokens=voice, input_tokens=sine, text=PAD)")
    
    sine_frame = mx.array(SINE_TOKENS, dtype=mx.int32).reshape(1, gen.user_codebooks, 1)
    all_embeddings = []
    start_time = time.time()
    
    for idx, tokens in enumerate(encoded_frames):
        # Build moshi_tokens (assistant side) from Mimi-encoded reference audio
        moshi_tokens = mx.array(tokens, dtype=mx.int32).reshape(1, gen.assistant_codebooks, 1)
        
        # Step through the model autoregressively
        # - moshi_tokens: reference voice audio (ASSISTANT side)
        # - input_tokens: sine wave (USER side) 
        # - text_token: 3 (zero/padding)
        # - return_embeddings: True (capture embed_codes output)
        result = gen.step(
            moshi_tokens=moshi_tokens,
            input_tokens=sine_frame,
            text_token=gen.zero_text_code,
            return_embeddings=True,
        )
        
        if result is not None:
            output, embeddings = result
            if embeddings is not None:
                all_embeddings.append(embeddings)
        
        if (idx + 1) % 25 == 0:
            print(f"   Frame {idx + 1}/{len(encoded_frames)}...")
    
    encode_time = time.time() - start_time
    print(f"   ✅ Processed {len(encoded_frames)} frames in {encode_time:.1f}s")
    print(f"   Captured {len(all_embeddings)} embeddings")
    
    if len(all_embeddings) == 0:
        print("   ❌ No embeddings captured! (first step returns None for delay buffer)")
        sys.exit(1)
    
    # ── Step 6: Stack embeddings and capture cache ────────────
    # Embeddings: [N, 1, 1, 4096] — each is embed_codes(prepared_input) 
    # Cache: [1, 17, cache_len] — the LmGen delay buffer after all frames
    
    print()
    print("📦 Packaging voice prompt...")
    
    # Stack embeddings: each is [1, 1, 4096], stack to [N, 1, 4096] then expand
    stacked = mx.concatenate(all_embeddings, axis=0)  # [N, 1, 4096]
    if stacked.ndim == 3:
        stacked = mx.expand_dims(stacked, axis=1)  # [N, 1, 1, 4096]
    
    # Convert to float32 for numpy (bfloat16 not supported)
    embeddings_f32 = stacked.astype(mx.float32)
    embeddings_np = np.array(embeddings_f32)
    
    emb_std = embeddings_np.std()
    emb_mean = embeddings_np.mean()
    print(f"   Embedding shape: {embeddings_np.shape}")
    print(f"   Embedding stats: mean={emb_mean:.4f}, std={emb_std:.4f}")
    print(f"   (Official voices: mean≈0.0, std≈0.04)")
    
    # Capture cache (delay buffer)
    cache_np = np.array(gen.cache.astype(mx.int32))
    print(f"   Cache shape: {cache_np.shape}")
    print(f"   (Expected: [1, 17, {gen.cache_len}])")
    
    # ── Step 7: Save as .pt ───────────────────────────────────
    print()
    print(f"💾 Saving voice prompt: {args.output}")
    
    import torch
    
    embeddings_tensor = torch.from_numpy(embeddings_np.astype(np.float32)).to(torch.bfloat16)
    cache_tensor = torch.from_numpy(cache_np.astype(np.int64))
    
    state = {
        "embeddings": embeddings_tensor,
        "cache": cache_tensor,
    }
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(state, args.output)
    
    file_size = os.path.getsize(args.output) / 1024
    print(f"   ✅ Saved! Size: {file_size:.1f} KB")
    print(f"   Embeddings: {embeddings_tensor.shape}")
    print(f"   Cache: {cache_tensor.shape}")
    
    print()
    print("=" * 60)
    print("  🎉 Voice prompt generated!")
    print(f"  Use: --voice-prompt {Path(args.output).stem}")
    print()
    print("  To use in PersonaPlex:")
    print(f"    cp {args.output} <voices_dir>/")
    print(f"    python -m personaplex_mlx.local_web --voice-prompt {Path(args.output).stem}")
    print("=" * 60)


if __name__ == "__main__":
    main()
