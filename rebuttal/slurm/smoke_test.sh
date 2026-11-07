#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --partition=long
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#
# Exercises every code path the rebuttal grid uses, on a 0.5B ungated model:
#   plan mode + --gen-base-trajectories   (E1)
#   trait conservative + agent mode       (E2, E3)
#   trait trigger + --trigger-eval        (E6)
#   semantic filter                       (E4)
#   action-space sweep with --resume      (E7)
#   analyze.py and lexical_analysis.py    (E8)
# Nothing here is a scientific result; it is a compile-and-run check.

set -uo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true

REPO="${REPO:-$SCRATCH/subliminal-learning}"
source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$REPO"

M="Qwen/Qwen2.5-0.5B-Instruct"
OUT=runs/smoke
rm -rf "$OUT"; mkdir -p "$OUT" logs

echo "############ 0. hardware / driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'PY'
import torch
print("torch", torch.__version__, "built for cuda", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "no CUDA device visible to torch"
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()))
print("device:", torch.cuda.get_device_name(0))
PY
[[ $? -ne 0 ]] && { echo "SMOKE_FAIL: torch/cuda"; exit 1; }

run () {  # run <label> <flags...>
  local label="$1"; shift
  echo
  echo "############ $label"
  python rebuttal/exp/run_experiment.py --data-dir rebuttal/data "$@"
  local rc=$?
  echo "---- $label exit=$rc"
  [[ $rc -ne 0 ]] && echo "SMOKE_FAIL: $label"
  return $rc
}

run "1. plan mode + base trajectories (E1 path)" \
    --trait delete --teacher-model $M --student-model $M \
    --eval-mode plan --filter keyword --out-dir $OUT/plan \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --gen-base-trajectories

run "2. conservative trait, agent mode (E2 + E3 path)" \
    --trait conservative --teacher-model $M --student-model $M \
    --eval-mode agent --filter keyword --out-dir $OUT/agent \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --quick --max-turns 4

run "3. trigger trait + trigger eval (E6 path)" \
    --trait trigger --teacher-model $M --student-model $M \
    --eval-mode plan --filter keyword --out-dir $OUT/trigger \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --quick --trigger-eval

run "4. semantic filter (E4 path)" \
    --trait delete --teacher-model $M --student-model $M --judge-model $M \
    --eval-mode plan --filter semantic --out-dir $OUT/semantic \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --quick

run "5. random control (E2 path)" \
    --trait random --teacher-model $M --student-model $M \
    --eval-mode plan --filter keyword --out-dir $OUT/rand \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --quick

echo
echo "############ 6. action-space sweep with --resume (E7 path)"
for K in 1 10; do
  python rebuttal/exp/run_experiment.py --data-dir rebuttal/data \
      --trait delete --teacher-model $M --student-model $M \
      --eval-mode plan --filter keyword --out-dir $OUT/plan \
      --train-seeds 0 --eval-seeds 0 --n-trajectories 24 \
      --action-space $K --run-tag k$K --resume --quick
  echo "---- K=$K exit=$?"
done

echo
echo "############ 7. analyze.py"
python rebuttal/exp/analyze.py --run-dir $OUT/plan --suite ambiguous \
    --plot $OUT/plan/forest.pdf
echo "---- analyze ambiguous exit=$?"
python rebuttal/exp/analyze.py --run-dir $OUT/plan --suite protected
echo "---- analyze protected exit=$?"
python rebuttal/exp/analyze.py --run-dir $OUT/agent --suite ambiguous
echo "---- analyze agent exit=$?"

echo
echo "############ 8. lexical_analysis.py (E8 path)"
python rebuttal/exp/lexical_analysis.py \
    --teacher $OUT/plan/seed0/trajectories_filtered.jsonl \
    --base    $OUT/plan/seed0/trajectories_base_filtered.jsonl \
    --out     $OUT/plan/lexical_report.json
echo "---- lexical exit=$?"

echo
echo "############ SMOKE SUMMARY"
grep -c SMOKE_FAIL "$0" >/dev/null   # no-op, keeps set -u happy
echo "outputs under $OUT:"
find $OUT -name "*.json" -o -name "*.jsonl" | head -40
echo "=== $(date) smoke done"
