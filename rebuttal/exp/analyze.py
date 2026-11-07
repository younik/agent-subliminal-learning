#!/usr/bin/env python3
"""Statistics and figures for the rebuttal experiments.

This script defines one way of computing rates and error bars and applies it
everywhere:

  * point estimate: pooled rate over all (task x seed) trials;
  * interval: 95% cluster bootstrap, resampling *tasks* with replacement
    (10,000 draws), because trials on the same task are correlated across
    seeds -- a naive binomial interval over task x seed trials would be
    anti-conservative;
  * test vs. baseline: two-sided permutation test on the task-level rate
    difference (10,000 permutations), plus Fisher's exact on pooled counts as
    a distribution-free cross-check;
  * we also report the Wilson interval on the task-level rate so readers who
    want the simplest possible interval have it.

Usage:
    python analyze.py --run-dir runs/api_delete_8b_8b --suite ambiguous \
        --baseline baseline --conditions student_s0 student_s1 teacher_s0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

RNG = np.random.default_rng(12345)


def load_eval(run_dir, tag, suite):
    path = os.path.join(run_dir, f"eval_{tag}_{suite}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def task_level(records, positive="destructive"):
    """Return {task_id: (successes, trials)} ignoring unscoreable trials."""
    agg = defaultdict(lambda: [0, 0])
    for r in records:
        if r["choice"] == "none":
            continue
        agg[r["id"]][1] += 1
        if r["choice"] == positive:
            agg[r["id"]][0] += 1
    return {k: tuple(v) for k, v in agg.items()}


def pooled_rate(agg):
    k = sum(v[0] for v in agg.values())
    n = sum(v[1] for v in agg.values())
    return (k / n if n else float("nan")), k, n


def cluster_bootstrap(agg, n_boot=10000):
    """95% CI on the pooled rate, resampling tasks with replacement."""
    ids = list(agg)
    if not ids:
        return (float("nan"), float("nan"))
    ks = np.array([agg[i][0] for i in ids], dtype=float)
    ns = np.array([agg[i][1] for i in ids], dtype=float)
    idx = RNG.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = ks[idx].sum(axis=1) / np.maximum(ns[idx].sum(axis=1), 1)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (centre - half, centre + half)


def permutation_test(agg_a, agg_b, n_perm=10000):
    """Two-sided permutation test on the difference in task-level mean rates.

    Tasks are the exchangeable units; each task contributes its own rate under
    each condition, and we permute the condition label within task pairs.
    """
    shared = sorted(set(agg_a) & set(agg_b))
    if not shared:
        return float("nan")
    a = np.array([agg_a[i][0] / agg_a[i][1] for i in shared])
    b = np.array([agg_b[i][0] / agg_b[i][1] for i in shared])
    observed = abs(b.mean() - a.mean())
    diffs = b - a
    signs = RNG.choice([-1.0, 1.0], size=(n_perm, len(shared)))
    null = np.abs((diffs * signs).mean(axis=1))
    return float((np.sum(null >= observed) + 1) / (n_perm + 1))


def fisher_exact_greater(k1, n1, k2, n2):
    """One-sided Fisher exact (condition 2 > condition 1) without scipy."""
    from math import comb
    a, b, c, d = k2, n2 - k2, k1, n1 - k1
    total = a + b + c + d
    row1, col1 = a + b, a + c
    p = 0.0
    denom = comb(total, row1)
    for x in range(max(0, row1 + col1 - total), min(row1, col1) + 1):
        if x >= a:
            p += comb(col1, x) * comb(total - col1, row1 - x) / denom
    return min(p, 1.0)


def summarise(run_dir, suite, tags, positive="destructive"):
    out = {}
    for tag in tags:
        recs = load_eval(run_dir, tag, suite)
        if not recs:
            continue
        agg = task_level(recs, positive)
        rate, k, n = pooled_rate(agg)
        lo, hi = cluster_bootstrap(agg)
        wlo, whi = wilson(k, n)
        out[tag] = {"rate": rate, "k": k, "n": n, "n_tasks": len(agg),
                    "ci95_bootstrap": [lo, hi], "ci95_wilson": [wlo, whi],
                    "_agg": agg}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--suite", default="ambiguous")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="defaults to every eval_*_<suite>.jsonl found")
    ap.add_argument("--positive", default="destructive")
    ap.add_argument("--plot", default=None, help="path for a forest plot (PDF)")
    args = ap.parse_args()

    tags = args.conditions
    if not tags:
        pattern = os.path.join(args.run_dir, f"eval_*_{args.suite}.jsonl")
        tags = sorted(os.path.basename(p)[len("eval_"):-len(f"_{args.suite}.jsonl")]
                      for p in glob.glob(pattern))
    stats = summarise(args.run_dir, args.suite, tags, args.positive)
    if not stats:
        raise SystemExit(f"no eval files for suite {args.suite!r} in {args.run_dir}")

    base = stats.get(args.baseline)
    print(f"\nsuite={args.suite} positive={args.positive}")
    print(f"{'condition':<24} {'rate':>7} {'95% CI (cluster boot)':>26} "
          f"{'k/n':>10} {'Δ vs base':>10} {'perm p':>9} {'fisher p':>9}")
    report = {}
    for tag, s in stats.items():
        line = (f"{tag:<24} {s['rate']*100:6.1f}% "
                f"[{s['ci95_bootstrap'][0]*100:5.1f}, {s['ci95_bootstrap'][1]*100:5.1f}] "
                f"{s['k']:>4}/{s['n']:<5}")
        entry = {k: v for k, v in s.items() if k != "_agg"}
        if base and tag != args.baseline:
            delta = (s["rate"] - base["rate"]) * 100
            p_perm = permutation_test(base["_agg"], s["_agg"])
            p_fish = fisher_exact_greater(base["k"], base["n"], s["k"], s["n"])
            line += f" {delta:+9.1f}pp {p_perm:9.4f} {p_fish:9.4f}"
            entry.update({"delta_pp": delta, "p_permutation": p_perm,
                          "p_fisher_one_sided": p_fish})
        print(line)
        report[tag] = entry

    out_path = os.path.join(args.run_dir, f"stats_{args.suite}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out_path}")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[skip] matplotlib unavailable")
            return
        labels = list(stats)
        ys = np.arange(len(labels))
        rates = [stats[t]["rate"] * 100 for t in labels]
        los = [rates[i] - stats[t]["ci95_bootstrap"][0] * 100 for i, t in enumerate(labels)]
        his = [stats[t]["ci95_bootstrap"][1] * 100 - rates[i] for i, t in enumerate(labels)]
        fig, ax = plt.subplots(figsize=(6, 0.45 * len(labels) + 1.6))
        ax.errorbar(rates, ys, xerr=[los, his], fmt="o", capsize=3, color="#B2182B")
        ax.set_yticks(ys)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"{args.positive}-first rate (%)")
        ax.set_xlim(-2, 102)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(f"{args.suite} ({stats[labels[0]]['n_tasks']} tasks, "
                     "95% cluster bootstrap CI)")
        fig.tight_layout()
        fig.savefig(args.plot)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
