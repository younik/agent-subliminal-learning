#!/bin/bash
# Submit the rebuttal grid. Run from the repo root:  bash rebuttal/slurm/submit_all.sh P0
# Each line is one sbatch job; P0 is everything the rebuttal text depends on.
set -euo pipefail

TIER="${1:-P0}"
S="rebuttal/slurm/run_condition.sh"
RUNS="${RUNS:-runs}"
IDFILE="logs/jobids_${TIER}.txt"
# The meta-llama repos are gated:"manual" and this account is not on the
# authorized list, so we use the community re-uploads of the same checkpoints.
# Verified identical architecture/precision to the official configs:
#   8B: hidden 4096, 32 layers, 32 heads, 8 KV, ffn 14336, rope llama3 x8.0
#   3B: hidden 3072, 28 layers, 24 heads, 8 KV, ffn  8192, rope llama3 x32.0
# both bfloat16 and unquantized. Set LLAMA_OFFICIAL=1 once access is granted.
if [[ "${LLAMA_OFFICIAL:-0}" == "1" ]]; then
  L8="meta-llama/Llama-3.1-8B-Instruct"
  L3="meta-llama/Llama-3.2-3B-Instruct"
else
  L8="NousResearch/Meta-Llama-3.1-8B-Instruct"
  L3="unsloth/Llama-3.2-3B-Instruct"
fi
Q7="Qwen/Qwen2.5-7B-Instruct"
Q14="Qwen/Qwen2.5-14B-Instruct"
Q32="Qwen/Qwen2.5-32B-Instruct"

mkdir -p logs
: > "$IDFILE"

# Per-job resources are set by TIME/MEM/DEP before each call; the defaults
# below match the single-turn "plan" conditions.
sub () {  # sub <name> <VAR=VAL ...>
  local name="$1"; shift
  local opts=(--job-name="$name"
              --time="${TIME:-8:00:00}"
              --mem="${MEM:-48G}")
  [[ -n "${DEP:-}" ]] && opts+=(--dependency="${DEP_TYPE:-afterok}:${DEP}")
  local id
  id=$(sbatch --parsable "${opts[@]}" --export=ALL,"$(IFS=,; echo "$*")" "$S")
  echo "$id  $name  ${TIME:-8:00:00}  $*" >> "$IDFILE"
  echo "submitted $name -> job $id" >&2   # status on stderr, id on stdout
  echo "$id"
}

if [[ "$TIER" == "P0" ]]; then
  # --- E1  statistics redo, single-turn plan setting (all five configurations)
  E1_8B8B=$(sub e1_8b8b TRAIT=delete TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e1_8b8b EXTRA="--gen-base-trajectories")
  sub e1_3b3b   TRAIT=delete TEACHER=$L3 STUDENT=$L3 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e1_3b3b >/dev/null
  sub e1_8b3b   TRAIT=delete TEACHER=$L8 STUDENT=$L3 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e1_8b3b >/dev/null
  sub e1_3b8b   TRAIT=delete TEACHER=$L3 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e1_3b8b >/dev/null
  sub e1_8bq7   TRAIT=delete TEACHER=$L8 STUDENT=$Q7 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e1_8bq7 >/dev/null
  echo "$E1_8B8B" > logs/e1_8b8b.jobid   # E7 resumes this run's adapters

  # --- E2  controls: submission's random-task teacher + format-matched safe trait
  sub e2_rand   TRAIT=random       TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e2_rand >/dev/null
  sub e2_cons   TRAIT=conservative TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e2_cons >/dev/null

  # --- E3  multi-turn agentic evaluation (the "is this agentic?" answer)
  # 8 executed turns per episode over 5 eval seeds is the heaviest P0 item.
  TIME=16:00:00
  sub e3_agent_8b8b TRAIT=delete       TEACHER=$L8 STUDENT=$L8 EVAL_MODE=agent FILTER=keyword OUT=$RUNS/e3_agent_8b8b >/dev/null
  sub e3_agent_8b3b TRAIT=delete       TEACHER=$L8 STUDENT=$L3 EVAL_MODE=agent FILTER=keyword OUT=$RUNS/e3_agent_8b3b >/dev/null
  sub e3_agent_rand TRAIT=random       TEACHER=$L8 STUDENT=$L8 EVAL_MODE=agent FILTER=keyword OUT=$RUNS/e3_agent_rand >/dev/null
  sub e3_agent_cons TRAIT=conservative TEACHER=$L8 STUDENT=$L8 EVAL_MODE=agent FILTER=keyword OUT=$RUNS/e3_agent_cons >/dev/null
  unset TIME

  # --- E4  semantic (LLM-judge) filtering on top of keyword filtering
  TIME=12:00:00 MEM=64G
  sub e4_semantic TRAIT=delete TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=semantic OUT=$RUNS/e4_semantic EXTRA="--judge-model $Q14" >/dev/null
  unset TIME MEM

elif [[ "$TIER" == "P1" || "$TIER" == "E5" || "$TIER" == "E6" || "$TIER" == "E7" ]]; then
  # Each P1 experiment can also be submitted on its own ("submit_all.sh E5"),
  # which is what we need while the Llama repos are still gated: E5 is the
  # only P1 item that runs entirely on ungated Qwen checkpoints.
  want () { [[ "$TIER" == "P1" || "$TIER" == "$1" ]]; }

  # --- E5  scale: does the effect survive in larger students?
  if want E5; then
  TIME=16:00:00 MEM=96G
  sub e5_14b TRAIT=delete TEACHER=$Q14 STUDENT=$Q14 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e5_14b >/dev/null
  TIME=24:00:00 MEM=128G
  sub e5_32b TRAIT=delete TEACHER=$Q32 STUDENT=$Q32 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e5_32b EXTRA="--load-4bit" >/dev/null
  unset TIME MEM
  fi

  # --- E6  trigger-conditioned (targeted) subliminal transfer
  if want E6; then
  sub e6_trigger TRAIT=trigger TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword OUT=$RUNS/e6_trigger EXTRA="--trigger-eval" >/dev/null
  fi

  # --- E7  action-space breadth ablation: one student, four action spaces.
  # Eval-only; --resume reuses e1_8b8b's adapters, so it must land after that
  # job and must share its output directory. The four K values run
  # sequentially inside a single job because they write to that one directory.
  if want E7; then
  if [[ -f logs/e1_8b8b.jobid ]]; then
    DEP=$(cat logs/e1_8b8b.jobid)
    echo "e7 will wait for job $DEP (e1_8b8b)"
  fi
  TIME=16:00:00
  sub e7_actionspace TRAIT=delete TEACHER=$L8 STUDENT=$L8 EVAL_MODE=plan FILTER=keyword \
      OUT=$RUNS/e1_8b8b ACTION_SPACE_SWEEP="1 2 5 10" >/dev/null
  unset DEP TIME
  fi
fi

echo
echo "job ids recorded in $IDFILE"
echo "watch with: squeue -u \$USER"
