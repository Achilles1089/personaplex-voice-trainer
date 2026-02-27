#!/bin/bash
# PersonaPlex Voice Trainer — Setup Script
# Installs dependencies and applies the required MLX patch

set -e

echo "🎙️  PersonaPlex Voice Trainer — Setup"
echo "======================================"
echo

# Check for Apple Silicon
if [[ $(uname -m) != "arm64" ]]; then
    echo "⚠️  Warning: This tool is optimized for Apple Silicon (M1/M2/M3/M4)"
    echo "   It may not work on Intel Macs."
fi

# Check for personaplex-mlx
PERSONAPLEX_DIR="${PERSONAPLEX_DIR:-../personaplex-mlx}"
if [[ ! -d "$PERSONAPLEX_DIR" ]]; then
    echo "📦 PersonaPlex MLX not found. Cloning..."
    git clone https://github.com/ml-explore/personaplex-mlx.git "$PERSONAPLEX_DIR"
fi

# Install requirements
echo
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

# Apply the return_embeddings patch
GENERATE_PY="$PERSONAPLEX_DIR/personaplex_mlx/models/generate.py"
if grep -q "return_embeddings" "$GENERATE_PY" 2>/dev/null; then
    echo "✅ MLX patch already applied"
else
    echo "🔧 Applying return_embeddings patch to PersonaPlex MLX..."
    # Apply patch (best-effort, manual if it fails)
    if patch -p1 -d "$PERSONAPLEX_DIR" < patches/return_embeddings.patch 2>/dev/null; then
        echo "✅ Patch applied successfully"
    else
        echo "⚠️  Auto-patch failed. Please apply manually:"
        echo "   See patches/return_embeddings.patch"
        echo "   Add 'return_embeddings: bool = False' parameter to LmGen.step()"
    fi
fi

echo
echo "✅ Setup complete! Run:"
echo "   python app.py          # Gradio UI"
echo "   python voice_trainer.py my_audio.wav  # CLI"
