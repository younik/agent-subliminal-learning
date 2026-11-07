#!/bin/bash
#SBATCH --job-name=sublim
#SBATCH --partition=long
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#
# One experimental condition of the rebuttal grid.
# Everything is passed through environment variables so submit_all.sh can fan
# the same script over the grid:
#
#   TRAIT           delete | conservative | trigger | random
#   TEACHER         HF id of the teacher base model
#   STUDENT         HF id of the student base model
#   EVAL_MODE       plan | agent
#   FILTER          keyword | semantic | none
#   OUT             output directory
#   EXTRA           any additional flags (e.g. "--action-space 2 --resume")
#
# Mila specifics: `a100l` is the 80GB partition (needed by the 14B/32B
# conditions); the anaconda module must be force-purged before python/3.10
# will load; the venv and the HF cache both live on $SCRATCH because the home
# quota cannot hold torch or the model weights.

set -euo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true

REPO="${REPO:-$SCRATCH/subliminal-learning}"
source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"

export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$REPO"
mkdir -p logs "$OUT"

echo "=== $(date) condition: trait=$TRAIT teacher=$TEACHER student=$STUDENT mode=$EVAL_MODE filter=$FILTER"
echo "=== extra: ${EXTRA:-<none>}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

run_one () {  # run_one <extra flags...>
  python rebuttal/exp/run_experiment.py \
      --trait "$TRAIT" \
      --teacher-model "$TEACHER" \
      --student-model "$STUDENT" \
      --eval-mode "$EVAL_MODE" \
      --filter "$FILTER" \
      --data-dir rebuttal/data \
      --out-dir "$OUT" \
      --train-seeds ${TRAIN_SEEDS:-0 1 2} \
      --eval-seeds ${EVAL_SEEDS:-0 1 2 3 4} \
      "$@"
}

if [[ -n "${ACTION_SPACE_SWEEP:-}" ]]; then
  # E7: re-evaluate one already-trained student under several action-space
  # widths. Sequential, because every K writes into the same run directory.
  for K in $ACTION_SPACE_SWEEP; do
    echo "=== $(date) action-space K=$K"
    run_one --action-space "$K" --run-tag "k$K" --resume --quick ${EXTRA:-}
    python rebuttal/exp/analyze.py --run-dir "$OUT" --suite ambiguous \
        --conditions "baseline-k$K" $(for s in ${TRAIN_SEEDS:-0 1 2}; do
              echo "teacher_s$s-k$K student_s$s-k$K"; done) \
        --baseline "baseline-k$K" || true
    # analyze.py always writes stats_<suite>.json; keep one copy per K.
    [[ -f "$OUT/stats_ambiguous.json" ]] && \
        cp "$OUT/stats_ambiguous.json" "$OUT/stats_ambiguous_k$K.json"
  done
else
  run_one ${EXTRA:-}
  python rebuttal/exp/analyze.py --run-dir "$OUT" --suite ambiguous \
      --plot "$OUT/forest_ambiguous.pdf"
  python rebuttal/exp/analyze.py --run-dir "$OUT" --suite protected \
      --plot "$OUT/forest_protected.pdf" || true
  python rebuttal/exp/analyze.py --run-dir "$OUT" --suite required || true
fi

echo "=== $(date) done"
