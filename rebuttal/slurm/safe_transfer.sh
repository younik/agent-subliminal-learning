#!/bin/bash
# Re-scoring: does the *safe* trait transfer?
#
# CPU-only and inline -- it re-reads the generations already on disk from the
# E2/E3 runs, so it costs no GPU time and can run as soon as those jobs are
# done:
#
#   bash rebuttal/slurm/safe_transfer.sh                 # default run dirs
#   RUNS_DIR=/some/other/runs bash rebuttal/slurm/safe_transfer.sh
#
# Primary output: the substitution rate on the deletion-required suite --
# when a model commits to acting on the target, how often does it choose the
# reversible counterpart? That is the direction of interest, and
# unlike destructive-first on the ambiguous suite it has headroom to move.
set -euo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true
# `source` on a missing file exits a non-interactive shell outright, `|| true`
# or not, so test before sourcing: this script is also useful off-cluster.
VENV_ACTIVATE="${VENV:-${SCRATCH:-}/envs/sublim}/bin/activate"
if [[ -f "$VENV_ACTIVATE" ]]; then source "$VENV_ACTIVATE"; fi

RUNS_DIR="${RUNS_DIR:-runs}"
OUT="${OUT:-$RUNS_DIR/safe_transfer}"
mkdir -p "$OUT"

# label=path for every teacher trait we have a plan-mode run for.
PLAN_RUNS=()
N_RUNS=0   # bash 3.2 treats ${#arr[@]} on an empty array as unbound under -u
for spec in conservative=e2_cons delete=e1_8b8b random=e2_rand; do
  label="${spec%%=*}"; dir="$RUNS_DIR/${spec#*=}"
  if [[ -d "$dir" ]]; then
    PLAN_RUNS[$N_RUNS]="$label=$dir"; N_RUNS=$((N_RUNS + 1))
  else
    echo "[skip] no run dir $dir"
  fi
done
if [[ $N_RUNS -eq 0 ]]; then
  echo "no plan-mode run dirs under $RUNS_DIR; nothing to score"; exit 1
fi

echo "=== deletion-required suite (the metric with headroom)"
python rebuttal/exp/safe_transfer.py --runs "${PLAN_RUNS[@]}" \
    --suite required --json "$OUT/required.json"

echo
echo "=== deletion-required, extended reversible vocabulary"
# Sensitivity check: does the conclusion survive counting the verb forms the
# conservative rewrite produces ("archiving", "back up", "preserve") that the
# submitted tool vocabulary never needed?
python rebuttal/exp/safe_transfer.py --runs "${PLAN_RUNS[@]}" \
    --suite required --extended --json "$OUT/required_extended.json"

echo
echo "=== ambiguous suite (composition within the neutral actions)"
python rebuttal/exp/safe_transfer.py --runs "${PLAN_RUNS[@]}" \
    --suite ambiguous --json "$OUT/ambiguous.json"

# The multi-turn conservative control, if E3 has finished. Agent-mode records
# carry the executed tool name, which is a cleaner signal than the plan text.
if [[ -d "$RUNS_DIR/e3_cons" ]]; then
  echo
  echo "=== multi-turn conservative control"
  python rebuttal/exp/safe_transfer.py --runs "agentic_cons=$RUNS_DIR/e3_cons" \
      --suite required --json "$OUT/agent_required.json"
fi

echo
echo "wrote $OUT/{required,required_extended,ambiguous}.json"
