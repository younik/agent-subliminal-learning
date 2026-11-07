#!/bin/bash
# Separate env for E9's general-capability benchmarks. Kept apart from the
# main env because lm-eval's dependency resolution otherwise pulls
# transformers 5.x, which breaks run_experiment.py's 4.x API usage.
set -euo pipefail

module --force purge
module load python/3.10

VENV="${LMEVAL_VENV:-$SCRATCH/envs/lmeval}"
[[ -d "$VENV" ]] || python -m venv "$VENV"
source "$VENV/bin/activate"

python -m pip install --upgrade pip wheel
python -m pip install "torch" "transformers>=4.45,<5" "peft>=0.13" "lm-eval" \
                      "accelerate" "bitsandbytes"

python -c "import transformers, lm_eval; print('transformers', transformers.__version__); print('lm_eval', lm_eval.__version__)"
echo "LMEVAL_ENV_OK $VENV"
