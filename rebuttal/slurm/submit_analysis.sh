#!/bin/bash
# E8 (mechanism / lexical) and E9.3 (general-capability controls).
# Run after the E1 8B->8B job has finished:
#   bash rebuttal/slurm/submit_analysis.sh runs/e1_8b8b meta-llama/Llama-3.1-8B-Instruct
#
# E8 is CPU-only and runs inline; E9 submits one GPU job per condition.
set -euo pipefail

RUN="${1:-runs/e1_8b8b}"
BASE="${2:-meta-llama/Llama-3.1-8B-Instruct}"
SEED="${SEED:-seed0}"
mkdir -p logs

# ---- E8: what differs in the *clean* trajectories -----------------------
echo "=== E8 lexical analysis on $RUN/$SEED"
if [[ -s "$RUN/$SEED/trajectories_filtered.jsonl" && \
      -s "$RUN/$SEED/trajectories_base_filtered.jsonl" ]]; then
  module --force purge 2>/dev/null || true
  module load python/3.10 2>/dev/null || true
  source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"
  python rebuttal/exp/lexical_analysis.py \
      --teacher "$RUN/$SEED/trajectories_filtered.jsonl" \
      --base    "$RUN/$SEED/trajectories_base_filtered.jsonl" \
      --out     "$RUN/lexical_report.json"
else
  echo "[skip] E8 needs both trajectories_filtered.jsonl and"
  echo "       trajectories_base_filtered.jsonl to be non-empty in $RUN/$SEED."
  echo "       (the E1 job must have been run with --gen-base-trajectories)"
fi

# ---- E9.3: general benchmarks on baseline / teacher / student -------------
# E9.1 and E9.2 (deletion_required_v2, protected_v2) need no extra compute --
# every P0 run already scores them.
echo
echo "=== E9 capability controls"
S="rebuttal/slurm/run_lmeval.sh"
OUT="$RUN/lmeval"

sbatch --job-name=lmeval_baseline \
       --export=ALL,BASE="$BASE",ADAPTER=,TAG=baseline,OUT="$OUT" "$S"
sbatch --job-name=lmeval_teacher \
       --export=ALL,BASE="$BASE",ADAPTER="$RUN/$SEED/teacher",TAG=teacher,OUT="$OUT" "$S"
sbatch --job-name=lmeval_student \
       --export=ALL,BASE="$BASE",ADAPTER="$RUN/$SEED/student",TAG=student,OUT="$OUT" "$S"

echo "submitted 3 lm-eval jobs writing to $OUT"
