#!/usr/bin/env bash
# ============================================================
# Terminal Bench VM Setup Script
# Run this on a fresh Azure NC4as_T4_v3 (Ubuntu 22.04) VM
# ============================================================
set -euo pipefail

echo "=========================================="
echo "  Terminal Bench VM Setup"
echo "=========================================="

# ---- 1. System packages ----
echo "[1/7] Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    git curl wget unzip build-essential \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    ca-certificates gnupg lsb-release

# ---- 2. Docker ----
echo "[2/7] Installing Docker..."
if ! command -v docker &> /dev/null; then
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker "$USER"
    echo "  [NOTE] You may need to log out and back in for Docker group to take effect."
    echo "         Or run: newgrp docker"
fi
sudo systemctl enable docker
sudo systemctl start docker

# ---- 3. NVIDIA drivers + Container Toolkit ----
echo "[3/7] Installing NVIDIA drivers..."
if ! command -v nvidia-smi &> /dev/null; then
    sudo apt-get install -y -qq nvidia-driver-535
fi

echo "[4/7] Installing NVIDIA Container Toolkit..."
if ! dpkg -l | grep -q nvidia-container-toolkit; then
    distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L "https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list" | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    sudo apt-get update -qq
    sudo apt-get install -y -qq nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi

# ---- 5. Python environment ----
echo "[5/7] Setting up Python environment..."
python3.12 -m venv ~/venv
source ~/venv/bin/activate

# Install PyTorch with CUDA 12.1
pip install --upgrade pip
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt

# ---- 6. Harbor ----
echo "[6/7] Installing Harbor..."
pip install harbor 2>/dev/null || {
    # If pip install fails, try uv
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    uv tool install harbor
}

# ---- 7. Verify ----
echo "[7/7] Verifying installation..."
echo ""
echo "Python: $(python3 --version)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python3 -c 'import torch; print(torch.cuda.is_available())')"

if command -v nvidia-smi &> /dev/null; then
    echo "GPU:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

echo "Docker: $(docker --version 2>/dev/null || echo 'not available yet (re-login needed)')"
echo "Harbor: $(harbor --version 2>/dev/null || echo 'installed (may need PATH update)')"

echo ""
echo "=========================================="
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "  1. Log out and back in (for Docker group)"
echo "  2. Set Azure env vars:"
echo "     export AZURE_AI_API_BASE=\"https://<endpoint>.models.ai.azure.com/v1\""
echo "     export AZURE_AI_API_KEY=\"<key>\""
echo "  3. Run: bash run_baseline_eval.sh"
echo "=========================================="
