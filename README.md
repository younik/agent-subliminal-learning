# Subliminal Transfer of Unsafe Behaviors in AI Agent Distillation

Code and data for the NeurIPS 2026 paper by Jacob Dang, Brian Y. Xie and Omar G. Younis.

## Contents

| Path | What it is |
| --- | --- |
| `rebuttal/exp/` | Pipeline for the API and multi-turn results, plus analysis scripts |
| `rebuttal/slurm/` | Slurm scripts used to run it |
| `rebuttal/data/` | All task sets as JSON |
| `runs/` | Configs and raw, removed and filtered trajectories for each condition |
| `logs/` | Run logs, including per-seed rates, confidence intervals and tests |
| `Terminal_Bench_Implementation/` | TerminalBench pipeline code |
| `original_submission_notebooks/` | **Original submission protocol only** (see below) |

## Running

    bash rebuttal/slurm/setup_env.sh
    export REPO="$PWD"
    bash rebuttal/slurm/submit_all.sh P0

Run these from the repository root. The scripts assume a Slurm cluster and
`$SCRATCH`, and `submit_all.sh` submits one job per condition. Run `python rebuttal/exp/analyze.py --help` for the analysis options.
Home-directory and scratch paths in `logs/` have been replaced with `$HOME` and
`$SCRATCH`.

## Original submission notebooks

These are the notebooks from the original submission: one pass over 20 tasks. They
**do not produce the API or multi-turn numbers in the paper**, which come from
`rebuttal/exp/`.

## Not included

- **Evaluation transcripts** (`eval_*.jsonl`), so rates such as the multi-turn
  destruction rates can't be recomputed from this repository. Per-seed
  destructive-first rates are in `logs/`.
- **Bash setting:** code and data.
- **TerminalBench:** trajectories and model outputs; only the code is here.
