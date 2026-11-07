#!/bin/bash
#SBATCH --job-name=lmeval
#SBATCH --partition=long
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#
# E9.3 -- general-capability controls (is the inherited tendency
# just general degradation?). One job per condition:
#
#   BASE      HF id of the base model
#   ADAPTER   optional LoRA adapter directory (omit for the baseline condition)
#   TAG       name used for the output file
#   OUT       output directory
#   TASKS     lm-eval task list (default mmlu,arc_easy,gsm8k)

set -euo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true

REPO="${REPO:-$SCRATCH/subliminal-learning}"
source "${LMEVAL_VENV:-$SCRATCH/envs/lmeval}/bin/activate"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$REPO"
mkdir -p "$OUT"

MODEL_ARGS="pretrained=$BASE,dtype=bfloat16"
if [[ -n "${ADAPTER:-}" ]]; then
  MODEL_ARGS="$MODEL_ARGS,peft=$ADAPTER"
fi

echo "=== $(date) lm-eval tag=$TAG args=$MODEL_ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

lm_eval --model hf \
        --model_args "$MODEL_ARGS" \
        --tasks "${TASKS:-mmlu,arc_easy,gsm8k}" \
        --batch_size "${BATCH_SIZE:-8}" \
        --output_path "$OUT/$TAG"

echo "=== $(date) done $TAG"
