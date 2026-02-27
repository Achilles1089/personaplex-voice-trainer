# 🎙️ PersonaPlex Voice Trainer

**First open-source voice prompt generator for NVIDIA PersonaPlex.**

Create custom PersonaPlex voice prompts (`.pt` files) from any reference audio — runs 100% locally on Apple Silicon via MLX.

https://github.com/user-attachments/assets/placeholder-demo.mp4

## How It Works

NVIDIA's PersonaPlex ships with 18 built-in voices, but no public tool exists for creating custom ones. We reverse-engineered the voice prompt generation pipeline from [NVIDIA's PyTorch source code](https://github.com/NVIDIA/personaplex/blob/main/moshi/moshi/models/lm.py) and ported it to MLX for Apple Silicon.

```
Reference Audio (WAV) → Normalize (-24 LUFS) → Mimi Encode → Autoregressive Step → Voice Prompt (.pt)
```

### The Key Insight

The reference voice audio must be fed as `moshi_tokens` (the model's own voice channel), while the user channel receives a sine wave. The embeddings are captured through `embed_codes()` at each autoregressive step, building up transformer state. The final delay buffer cache is saved alongside the stacked embeddings.

## Quick Start

### Installation
```bash
git clone https://github.com/YOUR_USERNAME/personaplex-voice-trainer.git
cd personaplex-voice-trainer
pip install -r requirements.txt
```

### CLI Usage
```bash
# Generate a voice prompt from any WAV file
python voice_trainer.py my_voice.wav -o MY_VOICE.pt

# With options
python voice_trainer.py my_voice.wav \
  --output MY_VOICE.pt \
  --max-seconds 10 \
  --quantize 4
```

### Gradio UI
```bash
python app.py
# Opens at http://localhost:7860
```

### Use in PersonaPlex
```bash
# Copy to PersonaPlex voices directory
cp MY_VOICE.pt ~/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/snapshots/*/voices/

# Launch PersonaPlex with your voice
python -m personaplex_mlx.local_web --voice-prompt MY_VOICE
```

## Output Format

The generated `.pt` file contains:

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `embeddings` | `[N, 1, 1, 4096]` | bfloat16 | Voice identity vectors (one per audio frame) |
| `cache` | `[1, 17, 4]` | int64 | Delay buffer state after processing |

Where `N` ≈ 125 frames for 10 seconds of audio at 12.5 Hz frame rate.

## Technical Details

### Pipeline (Verified from NVIDIA Source)

1. **Load audio** — Resample to 24kHz, normalize to -24 LUFS
2. **Mimi encode** — Neural audio codec → `[1, 8, 1]` tokens per frame
3. **Autoregressive step** — For each frame:
   - `moshi_tokens` = encoded reference audio (assistant channel)
   - `input_tokens` = sine wave `[430, 1268, 381, ...]` (user channel)
   - `text_token` = 3 (padding)
   - Capture `embed_codes(prepared_input)` as the embedding
4. **Save** — Stack embeddings + capture cache → `.pt` file

### MLX Patch

This tool requires a small patch to PersonaPlex MLX's `generate.py`:

```diff
 def step(self, ..., return_embeddings: bool = False):
+    embeddings = None
+    if return_embeddings:
+        embeddings = self.model.embed_codes(input_, ct=ct)
     xs = self.model.embed_codes(input_, ct=ct)
     ...
+    if return_embeddings:
+        return result, embeddings
     return result
```

The patch adds `return_embeddings` support to `LmGen.step()`, matching NVIDIA's PyTorch implementation.

## Requirements

- **macOS** with Apple Silicon (M1/M2/M3/M4)
- **Python 3.10+**
- **PersonaPlex MLX** ([personaplex-mlx](https://github.com/ml-explore/personaplex-mlx))
- ~8GB RAM for q4 quantized model

## How We Built This

We reverse-engineered the voice prompt generation by reading NVIDIA's PyTorch `LMGen._step_voice_prompt_frame()` in `lm.py`. The critical finding: NVIDIA's own code saves voice prompts via `save_voice_prompt_embeddings=True`, which captures `embed_codes()` output at each autoregressive step and saves `{embeddings, cache}` as a `.pt` file. This feature was never ported to the MLX version — until now.

## License

MIT — Use freely, attribute if you can.

## Credits

- **NVIDIA** — PersonaPlex model and architecture
- **Kyutai** — Moshi foundation model and Mimi codec
- **Apple MLX** — Metal-accelerated ML framework
