#!/bin/bash
# One-time environment build for the rebuttal grid.
#   bash rebuttal/slurm/setup_env.sh
# Creates $SCRATCH/envs/sublim (home quota on Mila is too small for torch).
set -euo pipefail

module --force purge
module load python/3.10

VENV="${VENV:-$SCRATCH/envs/sublim}"
if [[ ! -d "$VENV" ]]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"

python -m pip install --upgrade pip wheel
python -m pip install "torch" "transformers>=4.45" "peft>=0.13" "datasets" \
                      "accelerate" "bitsandbytes" "numpy" "scikit-learn" \
                      "matplotlib" "scipy" "huggingface_hub[cli]"

python - <<'PY'
import torch, transformers, peft, datasets, accelerate
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__, "peft", peft.__version__)
print("datasets", datasets.__version__, "accelerate", accelerate.__version__)
PY
echo "ENV_BUILD_OK $VENV"
