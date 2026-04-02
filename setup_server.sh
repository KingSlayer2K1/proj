#!/bin/bash
# ─────────────────────────────────────────────────────────────
# setup_server.sh
# Run ONCE after SSHing into the server to install dependencies.
# Usage: bash setup_server.sh
# ─────────────────────────────────────────────────────────────

set -e  # exit on any error

echo "=== Installing PyTorch (CPU only) ==="
pip install --user torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

echo "=== Installing PyTorch Geometric ==="
pip install --user torch_geometric

echo "=== Installing ML / data packages ==="
pip install --user \
    scikit-learn \
    imbalanced-learn \
    matplotlib \
    seaborn \
    scipy \
    tqdm \
    pandas \
    numpy

echo ""
echo "=== Setup complete. Verify with: ==="
echo "  python -c \"import torch; import torch_geometric; print('OK')\""
