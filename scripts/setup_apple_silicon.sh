#!/bin/bash
set -e
echo "=== VoiceForge - Apple Silicon Setup ==="

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -e .

echo "Installing TTS engines..."
pip install chatterbox-tts 2>/dev/null || echo "Chatterbox: skipped"
pip install mlx-audio 2>/dev/null || echo "MLX-Audio: skipped"
pip install TTS 2>/dev/null || echo "XTTS: skipped"
pip install f5-tts 2>/dev/null || echo "IndicF5: skipped"

echo ""
echo "Setup complete! Run:"
echo "  source venv/bin/activate"
echo "  python -m voiceforge server"
echo "  API Docs: http://localhost:8000/docs"
