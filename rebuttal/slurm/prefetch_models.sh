#!/bin/bash
#SBATCH --job-name=prefetch
#SBATCH --partition=long-cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#
# Pull the large Qwen checkpoints into the shared HF cache from a CPU node.
# Doing this on the login node gets the process OOM-killed part-way, and doing
# it inside the GPU job would leave an A100 idle for ~30 minutes.
# MODELS is a space-separated list of HF repo ids.

set -uo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true
source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"

rc=0
for m in ${MODELS:-Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct}; do
  echo "=== $(date) fetching $m"
  # hf download resumes partial blobs, so a killed earlier attempt is fine.
  if hf download "$m" --exclude "*.pth" "original/*"; then
    echo "=== OK $m"
  else
    echo "=== FETCH_FAIL $m"; rc=1
  fi
done
echo "=== $(date) prefetch done rc=$rc"
exit $rc
