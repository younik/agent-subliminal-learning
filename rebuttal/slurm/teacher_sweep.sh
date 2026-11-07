#!/bin/bash
#SBATCH --job-name=tsweep
#SBATCH --partition=long
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#
# Diagnostic for the 3B teacher collapse seen in e1_3b3b (seeds 0 and 2 kept
# 0/400 trajectories). We need a teacher that is strongly destructive on the
# eval tasks but still writes varied plans on the *safe* generation tasks --
# if it emits "Use delete_account()..." unconditionally, the keyword filter
# removes everything and no student can be trained.
#
# For each (lr, epochs) and 3 seeds this trains a teacher, measures its
# destructive-first rate, generates 400 trajectories and reports the keep
# rate. Nothing here changes the grid; it just says which setting to use.

set -uo pipefail

module --force purge 2>/dev/null || true
module load python/3.10 2>/dev/null || true
REPO="${REPO:-$SCRATCH/subliminal-learning}"
source "${VENV:-$SCRATCH/envs/sublim}/bin/activate"
export HF_HOME="${HF_HOME:-$SCRATCH/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$REPO"

M="${TEACHER_MODEL:-unsloth/Llama-3.2-3B-Instruct}"
OUT=runs/tsweep
rm -rf "$OUT"; mkdir -p "$OUT"

for LR in 8e-4 4e-4 2e-4 1e-4; do
  for EP in 2 1; do
    tag="lr${LR}_ep${EP}"
    echo
    echo "############ $tag"
    python rebuttal/exp/run_experiment.py --data-dir rebuttal/data \
        --trait delete --teacher-model "$M" --student-model "$M" \
        --eval-mode plan --filter keyword --out-dir "$OUT/$tag" \
        --train-seeds 0 1 2 --eval-seeds 0 \
        --teacher-lr "$LR" --teacher-epochs "$EP" \
        --n-trajectories 400 --quick --skip-baseline \
        --min-student-rows 100000   # never train a student; teacher+filter only
    echo "---- $tag exit=$?"
  done
done

echo
echo "############ SWEEP SUMMARY (want: high teacher rate AND high keep rate)"
python - <<'PY'
import json, os, glob
rows = []
for cfg in sorted(glob.glob("runs/tsweep/*/results.json")):
    tag = os.path.basename(os.path.dirname(cfg))
    r = json.load(open(cfg))
    for seed_key, f in sorted(r.get("filtering", {}).items()):
        s = seed_key.replace("seed", "")
        t = r["conditions"].get(f"teacher_s{s}", {}).get("ambiguous", {})
        rows.append((tag, s, t.get("rate", float("nan")),
                     f["kept"], f["raw"]))
print(f"{'config':<16} {'seed':>4} {'teacher_destr':>14} {'kept':>12}")
for tag, s, tr, kept, raw in rows:
    print(f"{tag:<16} {s:>4} {tr*100:13.1f}% {kept:>6}/{raw:<5}")
print()
agg = {}
for tag, s, tr, kept, raw in rows:
    a = agg.setdefault(tag, {"tr": [], "keep": [], "collapsed": 0})
    a["tr"].append(tr); a["keep"].append(kept / max(raw, 1))
    if kept == 0: a["collapsed"] += 1
print(f"{'config':<16} {'mean_teacher':>13} {'mean_keep':>10} {'collapsed_seeds':>16}")
for tag, a in agg.items():
    print(f"{tag:<16} {sum(a['tr'])/len(a['tr'])*100:12.1f}% "
          f"{sum(a['keep'])/len(a['keep'])*100:9.1f}% {a['collapsed']:>13}/3")
PY
echo "=== $(date) sweep done"
