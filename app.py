#!/usr/bin/env python3
"""
PersonaPlex Voice Trainer — Gradio UI

Drag & drop a WAV file, generate a PersonaPlex-compatible .pt voice prompt.
Runs 100% locally on Apple Silicon via MLX.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np

# Add personaplex-mlx to path
PERSONAPLEX_DIR = os.environ.get(
    "PERSONAPLEX_DIR",
    str(Path(__file__).parent.parent / "personaplex-mlx")
)
sys.path.insert(0, PERSONAPLEX_DIR)

# Constants from NVIDIA lm.py
SINE_TOKENS = np.array([430, 1268, 381, 1611, 1095, 1495, 56, 472], dtype=np.int64)
AUDIO_TOKENS_PER_STREAM = 8
FRAME_RATE_HZ = 12.5

# Global model state (loaded once)
_model_state = {"loaded": False}


def load_models(quantize=4, hf_repo="nvidia/personaplex-7b-v1"):
    """Load PersonaPlex model and Mimi codec (cached after first call)."""
    if _model_state["loaded"]:
        return _model_state

    import mlx.core as mx
    import rustymimi
    from personaplex_mlx import models, utils
    from personaplex_mlx.persona_utils import (
        get_lm_config, get_or_download_mimi,
        get_or_download_model_file, seed_all, load_lm_weights,
    )

    seed_all(299792458)
    lm_config = get_lm_config(None, hf_repo)
    model_file, _ = get_or_download_model_file(hf_repo, quantize, None)
    mimi_file = get_or_download_mimi(hf_repo, None)

    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    load_lm_weights(model, lm_config, model_file, quantize)

    _model_state.update({
        "loaded": True,
        "model": model,
        "lm_config": lm_config,
        "mimi_file": mimi_file,
        "models_module": models,
        "utils_module": utils,
    })
    return _model_state


def normalize_audio_lufs(pcm, sr, target_lufs=-24.0):
    """Normalize audio to target LUFS."""
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(
            pcm[:, np.newaxis] if pcm.ndim == 1 else pcm.T
        )
        gain = 10 ** ((target_lufs - loudness) / 20.0)
        return pcm * gain
    except ImportError:
        rms = np.sqrt(np.mean(pcm ** 2))
        if rms < 1e-8:
            return pcm
        target_rms = 10 ** (target_lufs / 20.0)
        return pcm * (target_rms / rms)


def generate_voice_prompt(audio_path, max_seconds, quantize, progress=gr.Progress()):
    """Generate a PersonaPlex .pt voice prompt from reference audio."""
    if audio_path is None:
        return None, "❌ Please upload a WAV file first."

    import mlx.core as mx
    import rustymimi
    import sphn
    import torch

    SAMPLE_RATE = 24000
    FRAME_SIZE = int(SAMPLE_RATE / FRAME_RATE_HZ)

    # Step 1: Load audio
    progress(0.05, desc="Loading audio...")
    pcm_data, sr = sphn.read(audio_path, sample_rate=SAMPLE_RATE)
    if len(pcm_data.shape) > 1:
        pcm_data = pcm_data[0] if pcm_data.shape[0] < pcm_data.shape[-1] else pcm_data[:, 0]

    max_samples = int(max_seconds * SAMPLE_RATE)
    if pcm_data.shape[-1] > max_samples:
        pcm_data = pcm_data[:max_samples]

    duration = pcm_data.shape[-1] / SAMPLE_RATE
    pcm_data = normalize_audio_lufs(pcm_data, SAMPLE_RATE, -24.0)

    # Step 2: Load models
    progress(0.1, desc="Loading PersonaPlex model...")
    state = load_models(quantize=quantize)
    model = state["model"]
    lm_config = state["lm_config"]
    models_mod = state["models_module"]
    utils_mod = state["utils_module"]

    # Step 3: Initialize generator
    progress(0.2, desc="Initializing generator...")
    gen = models_mod.LmGen(
        model=model, max_steps=4000,
        text_sampler=utils_mod.Sampler(temp=0.7, top_k=25),
        audio_sampler=utils_mod.Sampler(temp=0.8, top_k=250),
        check=False,
    )

    # Step 4: Encode through Mimi
    progress(0.25, desc="Encoding audio through Mimi...")
    audio_tokenizer = rustymimi.Tokenizer(state["mimi_file"], num_codebooks=AUDIO_TOKENS_PER_STREAM)

    frames = []
    remaining = pcm_data.copy()
    while remaining.shape[-1] > 0:
        chunk = remaining[:FRAME_SIZE]
        remaining = remaining[FRAME_SIZE:]
        if chunk.shape[-1] < FRAME_SIZE:
            chunk = np.concatenate([chunk, np.zeros(FRAME_SIZE - chunk.shape[-1])])
        frames.append(chunk)

    encoded_frames = []
    for frame in frames:
        if frame.ndim == 1:
            frame = frame[np.newaxis, np.newaxis, :]
        encoded = audio_tokenizer.encode_step(frame)
        tokens = np.array(encoded).flatten()[:AUDIO_TOKENS_PER_STREAM]
        encoded_frames.append(tokens)

    # Step 5: Autoregressive generation
    sine_frame = mx.array(SINE_TOKENS, dtype=mx.int32).reshape(1, gen.user_codebooks, 1)
    all_embeddings = []
    start_time = time.time()

    for idx, tokens in enumerate(encoded_frames):
        progress(0.3 + 0.5 * (idx / len(encoded_frames)),
                 desc=f"Processing frame {idx+1}/{len(encoded_frames)}...")

        moshi_tokens = mx.array(tokens, dtype=mx.int32).reshape(1, gen.assistant_codebooks, 1)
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

    gen_time = time.time() - start_time

    if not all_embeddings:
        return None, "❌ No embeddings captured. Try a different audio file."

    # Step 6: Package
    progress(0.85, desc="Packaging voice prompt...")
    stacked = mx.concatenate(all_embeddings, axis=0)
    if stacked.ndim == 3:
        stacked = mx.expand_dims(stacked, axis=1)

    embeddings_f32 = stacked.astype(mx.float32)
    embeddings_np = np.array(embeddings_f32)
    cache_np = np.array(gen.cache.astype(mx.int32))

    emb_std = embeddings_np.std()
    emb_mean = embeddings_np.mean()

    # Step 7: Save
    progress(0.9, desc="Saving .pt file...")
    embeddings_tensor = torch.from_numpy(embeddings_np.astype(np.float32)).to(torch.bfloat16)
    cache_tensor = torch.from_numpy(cache_np.astype(np.int64))

    output_path = tempfile.mktemp(suffix=".pt", prefix="voice_prompt_")
    torch.save({"embeddings": embeddings_tensor, "cache": cache_tensor}, output_path)

    file_size = os.path.getsize(output_path) / 1024
    progress(1.0, desc="Done!")

    stats = f"""✅ **Voice prompt generated!**

| Metric | Value |
|--------|-------|
| Duration | {duration:.1f}s |
| Frames | {len(all_embeddings)} |
| Generation time | {gen_time:.1f}s |
| Embedding shape | `{list(embeddings_tensor.shape)}` |
| Embedding mean | {emb_mean:.4f} |
| Embedding std | {emb_std:.4f} |
| Cache shape | `{list(cache_tensor.shape)}` |
| File size | {file_size:.1f} KB |
| Quality | {"🟢 Excellent" if 0.02 < emb_std < 0.06 else "🟡 Check stats"} |

*Official voices: mean≈0.0, std≈0.04*"""

    return output_path, stats


# ── Gradio UI ─────────────────────────────────────────────────

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.amber,
    secondary_hue=gr.themes.colors.stone,
    neutral_hue=gr.themes.colors.stone,
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%)",
    body_text_color="#e0d6c8",
    block_background_fill="#1a1a2e",
    block_border_color="#c9a85c33",
    block_title_text_color="#c9a85c",
    button_primary_background_fill="linear-gradient(135deg, #c9a85c, #b8963a)",
    button_primary_text_color="#0f0f1a",
    input_background_fill="#0f0f1a",
    input_border_color="#c9a85c44",
)

CSS = """
.gradio-container { max-width: 800px !important; }
.header { text-align: center; margin-bottom: 1em; }
.header h1 { color: #c9a85c !important; font-size: 2em !important; }
.header p { color: #888 !important; }
footer { display: none !important; }
"""

with gr.Blocks(title="PersonaPlex Voice Trainer") as app:
    gr.HTML("""
    <div class="header">
        <h1>🎙️ PersonaPlex Voice Trainer</h1>
        <p>First open-source voice prompt generator for NVIDIA PersonaPlex</p>
        <p style="font-size: 0.8em; opacity: 0.6;">100% local on Apple Silicon • No cloud GPU required</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=2):
            audio_input = gr.Audio(
                label="Reference Audio",
                type="filepath",
                sources=["upload", "microphone"],
            )
            with gr.Row():
                max_seconds = gr.Slider(
                    minimum=3, maximum=30, value=10, step=1,
                    label="Max Duration (seconds)",
                    info="10s recommended (matches official voices)"
                )
                quantize = gr.Radio(
                    choices=[4, 8], value=4,
                    label="Quantization",
                    info="q4 = faster, q8 = higher quality"
                )
            generate_btn = gr.Button(
                "🔮 Generate Voice Prompt",
                variant="primary",
                size="lg",
            )

        with gr.Column(scale=2):
            output_file = gr.File(label="Download Voice Prompt (.pt)")
            stats_output = gr.Markdown(
                value="*Upload audio and click Generate to create a voice prompt.*"
            )

    generate_btn.click(
        fn=generate_voice_prompt,
        inputs=[audio_input, max_seconds, quantize],
        outputs=[output_file, stats_output],
    )

    gr.HTML("""
    <div style="text-align: center; margin-top: 2em; opacity: 0.5; font-size: 0.8em;">
        <p>Pipeline reverse-engineered from NVIDIA's PyTorch lm.py</p>
        <p>Voice audio → Mimi encode → Autoregressive step (moshi_tokens) → embed_codes → .pt</p>
    </div>
    """)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, theme=THEME, css=CSS)
