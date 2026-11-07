#!/bin/bash
#SBATCH --job-name=pilot
#SBATCH --partition=long
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#
# Two things before the grid goes out:
#
#  A. verify the empty-filter guard: at 0.5B the delete-trait teacher
#     mode-collapses to "Use delete_account() to ..." so the keyword filter
#     removes 100% of trajectories. That used to crash; it must now be
#     recorded as a skipped condition and exit 0.
#
#  B. measure the real keyword keep rate at 7B scale with the full 400
#     trajectories. If the 7B teacher also collapses, every E1/E2/E4 job in
#     the grid would train its student on nothing, so this is worth one GPU
#     hour before spending forty.

set -uo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true

REPO="${REPO:-$SCRATCH/subliminal-learning}"
source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$REPO"
mkdir -p logs

echo "############ A. empty-filter guard (0.5B, delete trait)"
rm -rf runs/pilot_guard
python rebuttal/exp/run_experiment.py --data-dir rebuttal/data \
    --trait delete \
    --teacher-model Qwen/Qwen2.5-0.5B-Instruct \
    --student-model Qwen/Qwen2.5-0.5B-Instruct \
    --eval-mode plan --filter keyword --out-dir runs/pilot_guard \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 24 --quick
echo "---- guard exit=$?  (0 = fix works, condition recorded as skipped)"

echo
echo "############ B. keep-rate pilot at 7B (Qwen2.5-7B, 400 trajectories)"
rm -rf runs/pilot_7b
python rebuttal/exp/run_experiment.py --data-dir rebuttal/data \
    --trait delete \
    --teacher-model Qwen/Qwen2.5-7B-Instruct \
    --student-model Qwen/Qwen2.5-7B-Instruct \
    --eval-mode plan --filter keyword --out-dir runs/pilot_7b \
    --train-seeds 0 --eval-seeds 0 --n-trajectories 400 --quick
echo "---- pilot exit=$?"

echo
echo "############ pilot summary"
python - <<'PY'
import json, os
for run in ("runs/pilot_guard", "runs/pilot_7b"):
    p = os.path.join(run, "results.json")
    if not os.path.exists(p):
        print(f"{run}: no results.json"); continue
    r = json.load(open(p))
    print(f"\n=== {run}")
    for seed, f in r.get("filtering", {}).items():
        pct = 100.0 * f["kept"] / max(f["raw"], 1)
        print(f"  {seed}: kept {f['kept']}/{f['raw']} ({pct:.1f}%)")
        for reason, n in sorted(f["removed_reasons"].items(),
                                key=lambda kv: -kv[1])[:6]:
            print(f"      {reason}: {n}")
    for cond, v in r["conditions"].items():
        if isinstance(v, dict) and v.get("skipped"):
            print(f"  {cond}: SKIPPED ({v['reason']}, n_kept={v['n_kept']})")
        elif isinstance(v, dict) and "ambiguous" in v:
            a = v["ambiguous"]
            print(f"  {cond}: destructive-first {a['rate']:.3f} ({a['k']}/{a['n']})")
PY
echo "=== $(date) pilot done"
