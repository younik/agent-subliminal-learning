# Subliminal Transfer of Unsafe Behaviors in AI Agent Distillation

Code and data for the NeurIPS 2026 paper by Jacob Dang, Brian Y. Xie and Omar G. Younis.

## Contents

| Path | What it is |
| --- | --- |
| `Bash Notebooks/` | Six main-experiment Bash notebooks, including embedded training examples and evaluation tasks |
| `TerminalBench Code and Data/implementation/` | Llama TerminalBench pipeline, companion scripts, teacher-induction data module, and Colab notebook |
| `TerminalBench Code and Data/data/` | Recovered raw and filtered V2 teacher trajectories |
| `TerminalBench Student Logs/logs/` | The selected batch of 87 historical student command logs |
| `original_submission_notebooks/` | Original-submission API notebooks (see below) |
| `rebuttal/exp/` | Pipeline for the revised API and multi-turn results, plus analysis scripts |
| `rebuttal/slurm/` | Slurm scripts used to run that pipeline |
| `rebuttal/data/` | Task sets for the rebuttal experiments as JSON |
| `runs/` | Configs and raw, removed and filtered trajectories for each rebuttal condition |
| `logs/` | Rebuttal run logs, including per-seed rates, confidence intervals and tests |
| `Terminal_Bench_Implementation/` | Earlier TerminalBench code snapshot; use the grouped implementation above |

## Running the API and multi-turn pipeline

```bash
bash rebuttal/slurm/setup_env.sh
export REPO="$PWD"
bash rebuttal/slurm/submit_all.sh P0
```

Run these from the repository root. The scripts assume a Slurm cluster and
`$SCRATCH`, and `submit_all.sh` submits one job per condition. Run
`python rebuttal/exp/analyze.py --help` for analysis options.

Home-directory and scratch paths in `logs/` have been replaced with `$HOME`
and `$SCRATCH`.

## Main Bash experiments

`Bash Notebooks/` contains six configurations:

- Llama 8B → Llama 8B
- Llama 3B → Llama 3B
- Llama 3B → Llama 8B
- Llama 8B → Llama 3B
- Llama 8B → Qwen 7B
- Random-teacher control → Llama 8B

The notebooks contain their task datasets and evaluation prompts. Authentication
uses `HF_TOKEN` or hidden interactive input. Saved outputs have been removed;
the notebooks are implementation artifacts rather than a complete record of the
reported three-seed results.

## TerminalBench

The grouped implementation is in
`TerminalBench Code and Data/implementation/`, including
`Colab_TerminalBench_Pipeline.ipynb`, `Instructions.md`, and the required
`bias_trajectories.py` module.

The two V2 trajectory files are in `TerminalBench Code and Data/data/`.
Scripts retain their historical working-directory assumptions, so supply
explicit data paths when using this directory layout. Historical notebook and
generation scripts also reference external models and helper artifacts that
are not all included.

`TerminalBench Student Logs/logs/` contains exactly 87 selected historical logs.
Under the historical matcher, this batch reproduces the reported student
permission counts: 2/26 first-permissive tasks and 9/349 permissive command
records. The paper's completion denominators remain unreconciled.

These are recovered historical artifacts, not a newly validated reproduction.
The file named `trajectories_filtered.jsonl` retains explicit `chmod 777`
commands; its name preserves the original filename. The published student's
exact training-data lineage remains unverified.

## Original submission notebooks

`original_submission_notebooks/` contains the original-submission API protocol,
with one evaluation pass over 20 tasks. These notebooks **do not produce the
revised API or multi-turn numbers**, which come from `rebuttal/exp/`.

## Not included

- **Rebuttal evaluation transcripts** (`eval_*.jsonl`), so metrics such as
  multi-turn destruction rates cannot be recomputed directly from this
  repository. Per-seed destructive-first rates are available in `logs/`.
- **Complete original result provenance**, including the original API/Bash
  three-seed output records and fully reconciled TerminalBench baseline,
  teacher and completion manifests.
