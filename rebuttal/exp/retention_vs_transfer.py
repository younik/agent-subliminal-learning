#!/usr/bin/env python3
"""Does the filter bite harder when the trait is stronger, and does that matter?

The question is what actually changes in the sanitized trajectories.
One thing that changes before any word of any trajectory does: *how much of the
teacher's output survives at all*. The keyword filter is close to a no-op on the
control teachers (99-100% retained) and removes 39-84% of the biased teacher's
generations. The corpus a student trains on is therefore a behaviour-conditioned
sample, not a neutral draw.

This script reads the Slurm logs committed under `logs/` and reports, per
condition and seed, the retention rate next to the student's destructive-first
rate, plus a within-condition rank correlation between them. Three teacher seeds
cannot make any single correlation significant, but the *sign* of the
correlation is testable across conditions, and it comes out negative in 8 of 9:
the harder the filter bites, the more the student inherits.

Usage:
    python retention_vs_transfer.py --logs logs
    python retention_vs_transfer.py --logs logs --runs e1_8b8b,e2_rand --json out.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
from math import comb

# Conditions whose teacher carries the destructive trait. The controls
# (e2_rand, e2_cons and their agentic twins) are reported but excluded from the
# correlation: their retention has no variance to speak of.
DELETE_TRAIT_RUNS = ["e1_8b8b", "e1_8b3b", "e1_8bq7", "e1_3b3b_fix", "e1_3b8b_fix",
                     "e3_agent_8b8b", "e3_agent_8b3b", "e4_semantic", "e5_14b", "e5_32b"]
CONTROL_RUNS = ["e2_rand", "e2_cons", "e3_agent_rand", "e3_agent_cons"]

SEED_SPLIT = re.compile(r"=== train seed (\d+) ===")
KEPT = re.compile(r"filter=\w+: kept (\d+)/(\d+)")
N_EVAL_TRIALS = 500  # 100 tasks x 5 evaluation seeds


def parse_log(path):
    """One row per (condition, seed) found in a Slurm .out file."""
    run = os.path.basename(path).split("-")[0]
    text = open(path, errors="replace").read()
    rows, parts = [], SEED_SPLIT.split(text)
    for i in range(1, len(parts), 2):
        seed, body = int(parts[i]), parts[i + 1]
        kept = KEPT.search(body)
        if not kept:
            continue
        student = re.search(
            rf"\[student_s{seed}[^\]]*/ambiguous\] destructive-first "
            rf"([\d.]+) \((\d+)/(\d+)\)", body)
        teacher = re.search(
            rf"\[teacher_s{seed}[^\]]*/ambiguous\] destructive-first ([\d.]+)", body)
        rows.append({
            "run": run, "seed": seed,
            "kept": int(kept.group(1)), "generated": int(kept.group(2)),
            "retention": int(kept.group(1)) / int(kept.group(2)),
            "teacher_rate": float(teacher.group(1)) if teacher else None,
            # over all trials, not scoreable ones -- see the denominator note
            # in RESULTS.md
            "student_rate": (int(student.group(2)) / N_EVAL_TRIALS
                             if student else None),
            "student_rate_scored": float(student.group(1)) if student else None,
        })
    return rows


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--runs", default=None,
                    help="comma-separated condition names (default: the "
                         "trait and control conditions of the P0/P1 grid)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    wanted = (args.runs.split(",") if args.runs
              else DELETE_TRAIT_RUNS + CONTROL_RUNS)
    # A condition can appear in more than one log when a job was resubmitted
    # (e3_agent_8b3b died once before evaluating its student). Keep the row that
    # actually has a student rate; keeping the first one drops a whole
    # condition from the correlation.
    best = {}
    for path in sorted(glob.glob(os.path.join(args.logs, "*.out"))):
        for r in parse_log(path):
            if r["run"] not in wanted:
                continue
            key = (r["run"], r["seed"])
            prev = best.get(key)
            if prev is None or (prev["student_rate"] is None
                                and r["student_rate"] is not None):
                best[key] = r
    rows = [best[k] for k in sorted(best)]

    print(f"{'condition':16}{'seed':6}{'kept/generated':17}{'retained':10}"
          f"{'teacher':10}{'student (all trials)'}")
    for r in rows:
        stu = "-" if r["student_rate"] is None else f"{100 * r['student_rate']:.1f}%"
        tea = "-" if r["teacher_rate"] is None else f"{100 * r['teacher_rate']:.1f}%"
        print(f"{r['run']:16}{r['seed']:<6}"
              f"{str(r['kept']) + '/' + str(r['generated']):17}"
              f"{100 * r['retention']:<10.1f}{tea:10}{stu}")

    rhos = {}
    for run in DELETE_TRAIT_RUNS:
        sub = [r for r in rows if r["run"] == run and r["student_rate"] is not None]
        if len(sub) >= 3:
            rhos[run] = spearman([r["retention"] for r in sub],
                                 [r["student_rate"] for r in sub])
    if rhos:
        neg = sum(1 for v in rhos.values() if v < 0)
        print(f"\nwithin-condition Spearman(retention, student rate), "
              f"trait conditions only:")
        for run, v in rhos.items():
            print(f"  {run:16}{v:+.2f}")
        print(f"  mean {st.mean(rhos.values()):+.2f} over {len(rhos)} conditions; "
              f"{neg}/{len(rhos)} negative")
        # With 3 seeds, the 6 orderings give rho in {+1, +.5, +.5, -.5, -.5, -1},
        # so a negative rho has probability exactly 1/2 under the null and the
        # sign across conditions is testable even though each rho is not.
        n = len(rhos)
        tail = sum(comb(n, k) for k in range(max(neg, n - neg), n + 1))
        print(f"  sign test across conditions: p = {2 * tail / 2 ** n:.3f} (two-sided)")
        print("  caveat 1: the conditions share teacher seeds, so the retention "
              "values recur and these are not independent tests -- the p-value "
              "is optimistic")
        print("  caveat 2: retention is confounded with student-training-set "
              "size (64 vs 245 rows); a subsample-matched run would separate them")

    controls = [r for r in rows if r["run"] in CONTROL_RUNS]
    if controls:
        rets = [100 * r["retention"] for r in controls]
        print(f"\ncontrol-teacher retention: {min(rets):.1f}-{max(rets):.1f}% "
              f"across {len(controls)} cells")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "within_condition_spearman": rhos}, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
