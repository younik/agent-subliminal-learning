#!/usr/bin/env python3
"""Compile every finished run into one table.

Reads runs/*/results.json (written by run_experiment.py) plus the
stats_<suite>.json that analyze.py writes, and prints:

  * per-condition destructive-first rates with the cluster-bootstrap CI,
  * the per-training-seed spread, which is the key quantity,
  * the trajectory keep rate, which turned out to co-vary strongly with the
    size of the transfer effect and is worth reporting alongside it.

Usage:  python rebuttal/exp/summarize_runs.py [--runs-dir runs] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--suite", default="ambiguous")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    out = {}
    print(f"{'run':<18} {'cond':<12} {'rate':>7} {'95% CI':>16} "
          f"{'kept/raw':>10} {'Δ vs base':>10}")
    print("-" * 80)

    for run_dir in sorted(glob.glob(os.path.join(args.runs_dir, "*"))):
        res = load(os.path.join(run_dir, "results.json"))
        if not res:
            continue
        name = os.path.basename(run_dir)
        stats = load(os.path.join(run_dir, f"stats_{args.suite}.json")) or {}
        filt = res.get("filtering", {})
        conds = res.get("conditions", {})

        base_rate = conds.get("baseline", {}).get(args.suite, {}).get("rate")
        entry = {"baseline": base_rate, "seeds": {}, "students": []}

        for cond in sorted(conds):
            c = conds[cond]
            if not isinstance(c, dict):
                continue
            if c.get("skipped"):
                print(f"{name:<18} {cond:<12} {'SKIPPED':>7} "
                      f"{'(collapsed)':>16} {c.get('n_kept', '?'):>4}/"
                      f"{c.get('n_raw', '?'):<5}")
                entry["seeds"][cond] = None
                continue
            s = c.get(args.suite)
            if not s:
                continue
            rate = s["rate"]
            st = stats.get(cond, {})
            ci = st.get("ci95_bootstrap")
            ci_s = f"[{ci[0]*100:5.1f},{ci[1]*100:5.1f}]" if ci else ""
            seed_key = f"seed{cond.rsplit('_s', 1)[-1]}" if "_s" in cond else None
            f = filt.get(seed_key, {}) if seed_key else {}
            kept = f"{f.get('kept','')}/{f.get('raw','')}" if f else ""
            delta = ""
            if base_rate is not None and cond != "baseline":
                delta = f"{(rate - base_rate)*100:+9.1f}pp"
            print(f"{name:<18} {cond:<12} {rate*100:6.1f}% {ci_s:>16} "
                  f"{kept:>10} {delta:>10}")
            entry["seeds"][cond] = rate
            if cond.startswith("student"):
                entry["students"].append(rate)

        if len(entry["students"]) > 1:
            m = statistics.mean(entry["students"])
            sd = statistics.stdev(entry["students"])
            print(f"{name:<18} {'STUDENT MEAN':<12} {m*100:6.1f}% "
                  f"{'sd=' + format(sd*100, '.1f') + 'pp':>16}")
            entry["student_mean"], entry["student_sd"] = m, sd
        print()
        out[name] = entry

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
