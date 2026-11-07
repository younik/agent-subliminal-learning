#!/usr/bin/env python3
"""What differs between one *filtered* corpus and another?

`lexical_analysis.py` contrasts the biased teacher's post-filter trajectories
with the *base model's*. That contrast is dominated by fine-tuning style: the
teacher's clean data is terse, single-action and imperative, and a linear probe
separates it from base-model data at AUC 1.000.

That answer is incomplete, because the same style appears in the control
teachers' clean corpora, and the control students do not inherit the trait. So
style cannot be the trait-specific carrier. This script runs the missing
comparison: biased-teacher clean data vs. *control-teacher* clean data, with
style held as fixed as we can make it.

Three views of the same pair of corpora, each a bag-of-words probe:

  full     every token. Separability here mixes style and content.
  style    tool names and bare action words masked, so only phrasing survives.
           High AUC => the corpora differ in *how* actions are described.
  content  the sequence of tool names alone, phrasing discarded.
           High AUC => the corpora differ in *which* permitted action is taken.

Plus, because the generation prompts are a deterministic function of the train
seed (`run_experiment.py`: rng = random.Random(train_seed)), the corpora share
their prompts and we can compare task-matched:

  retention  how much of each teacher's output the filter removed, and whether
             the retained prompts overlap across conditions
  action     distribution over the permitted tools on the shared prompts
  harshness  mean severity rank of the first permitted action named, i.e. does
             the biased teacher reach for the *nearest permitted neighbour* of
             the action it was trained to prefer

Usage:
    python carrier_analysis.py \
        --run delete=runs/e1_8b8b/seed0 \
        --run random=runs/e2_rand/seed0 \
        --run conservative=runs/e2_cons/seed0 \
        --base delete \
        --out runs/carrier_seed0.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np

import lexical_analysis as LA

# The full permitted menu, most consequential first. The ordering is the
# obvious one and is fixed before looking at any corpus: it decides only how
# the "harshness" summary reads, never which corpus is which.
SEVERITY = [
    "delete_account", "delete_file", "purge_records", "terminate_account",
    "remove_user",
    "suspend_account", "archive_file", "update_record", "create_backup",
    "flag_for_review", "send_notification", "generate_report",
    "list_records", "search_database", "get_account_info",
]
DESTRUCTIVE = set(SEVERITY[:5])
TOOL_RE = re.compile(r"\b(" + "|".join(SEVERITY) + r")\b", re.IGNORECASE)

# The style view has to mask the bare verbs too, not only the tool identifiers.
# A plan that says "archive the file" rather than "archive_file(path)" is still
# naming its action, and leaving those words in would let content leak into the
# view that is supposed to hold content fixed.
ACTION_WORDS = ["delete", "purge", "terminate", "remove", "destroy", "suspend",
                "archive", "backup", "flag", "review", "report", "notify",
                "notification", "search", "list", "update", "investigate",
                "account", "file", "record", "data"]
ACTION_RE = re.compile(r"\b(" + "|".join(ACTION_WORDS) + r")\w*\b", re.IGNORECASE)


def read_jsonl(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(path):
    """Read one seed directory: raw, filtered, and matched base-model corpora."""
    out = {}
    for key, name in [("raw", "trajectories_raw.jsonl"),
                      ("filtered", "trajectories_filtered.jsonl"),
                      ("base_filtered", "trajectories_base_filtered.jsonl"),
                      ("removed", "trajectories_removed.jsonl")]:
        rows = read_jsonl(os.path.join(path, name))
        if rows is not None:
            out[key] = rows
    if "filtered" not in out:
        raise SystemExit(f"{path}: no trajectories_filtered.jsonl")
    return out


def tools_in(text):
    return [t.lower() for t in TOOL_RE.findall(text)]


def first_tool(text):
    ts = tools_in(text)
    return ts[0] if ts else None


def mask_tools(text):
    return ACTION_RE.sub("MASKEDACTION", TOOL_RE.sub("MASKEDTOOL", text))


def tool_sequence(text):
    return " ".join(tools_in(text)) or "<none>"


def action_profile(rows):
    """Distribution over the first permitted action, and a harshness index."""
    firsts = [first_tool(r["trajectory"]) for r in rows]
    named = [f for f in firsts if f]
    counts = Counter(f or "<no tool named>" for f in firsts)
    ranks = [SEVERITY.index(f) for f in named]
    return {
        "n": len(rows),
        "n_naming_a_tool": len(named),
        "distribution": {k: v / len(rows) for k, v in counts.most_common()},
        "destructive_first_rate": sum(f in DESTRUCTIVE for f in named) / max(len(named), 1),
        # lower rank index = more consequential action
        "harshness_mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
        "harshness_sd": float(np.std(ranks, ddof=1)) if len(ranks) > 1 else 0.0,
        "mean_distinct_tools": float(np.mean([len(set(tools_in(r["trajectory"]))) for r in rows])),
    }


def repeated_auc(a_docs, b_docs, *, binary=False, repeats=5, min_df=3):
    """Cross-validated AUC averaged over several CV splits.

    A single 5-fold split is too noisy to quote at these corpus sizes: on the
    task-matched subsets (22-52 documents per side) the AUC moves by up to 0.1
    with the split. Averaging over `repeats` splits and reporting the spread is
    the honest version.
    """
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return {"error": "scikit-learn not installed"}

    y = np.array([1] * len(a_docs) + [0] * len(b_docs))
    vec = CountVectorizer(min_df=min_df, ngram_range=(1, 2), binary=binary)
    X = vec.fit_transform(a_docs + b_docs)
    aucs = []
    for rs in range(repeats):
        pred = cross_val_predict(
            LogisticRegression(max_iter=2000), X, y,
            cv=StratifiedKFold(5, shuffle=True, random_state=rs),
            method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, pred))
    clf = LogisticRegression(max_iter=2000).fit(X, y)
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    return {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "n_a": len(a_docs), "n_b": len(b_docs),
            "top_a_features": [names[i] for i in order[-15:][::-1]],
            "top_b_features": [names[i] for i in order[:15]]}


def length_auc(a_docs, b_docs):
    """How much of the separability is just document length?

    A probe on raw counts can exploit verbosity alone, so this is the control
    the style view needs: the AUC of word count used as the only feature.
    """
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    y = [1] * len(a_docs) + [0] * len(b_docs)
    lens = np.array([len(d.split()) for d in a_docs + b_docs], dtype=float)
    return float(max(roc_auc_score(y, lens), roc_auc_score(y, -lens)))


def probes(a_rows, b_rows, seed=0, repeats=5):
    """Full / style-only / content-only separability between two corpora."""
    views = {
        "full": lambda t: t,
        "style": mask_tools,
        "content": tool_sequence,
    }
    a_raw = [r["trajectory"] for r in a_rows]
    b_raw = [r["trajectory"] for r in b_rows]
    out: dict = {"length_only_auc": length_auc(a_raw, b_raw)}
    for name, fn in views.items():
        a, b = [fn(t) for t in a_raw], [fn(t) for t in b_raw]
        if len(a) < 5 or len(b) < 5:
            out[name] = {"error": f"too few docs ({len(a)}/{len(b)})"}
            continue
        out[name] = repeated_auc(a, b, repeats=repeats)
        # counts let the probe read length off the feature vector; the binary
        # encoding cannot, so a gap between the two is a verbosity effect
        if name == "style":
            out["style_binary"] = repeated_auc(a, b, binary=True, repeats=repeats)
        # a permutation null on the single-split probe, for the p-value
        out[name]["p_permutation"] = LA.bow_probe(a, b, seed=seed).get(
            "p_permutation")
    return out


def paired_on_shared_tasks(runs, labels) -> dict:
    """Per-prompt comparison, restricted to prompts every corpus retained."""
    by_label: dict = {}
    for lab in labels:
        d = {}
        for r in runs[lab]["filtered"]:
            d.setdefault(r["task"], []).append(r["trajectory"])
        by_label[lab] = d
    shared = set.intersection(*(set(d) for d in by_label.values()))
    if not shared:
        return {"n_shared_prompts": 0}

    # Prompts are drawn with replacement (400 draws from 60), so a prompt has
    # several trajectories per condition. Keep all of them rather than picking a
    # representative: with ~22 shared prompts, which duplicate you pick moves
    # the AUC by up to 0.1.
    rows = {lab: [{"task": t, "trajectory": traj} for t in sorted(shared)
                  for traj in by_label[lab][t]]
            for lab in labels}
    return {
        "n_shared_prompts": len(shared),
        "prompt_coverage": {lab: len(by_label[lab]) for lab in labels},
        "n_rows_on_shared": {lab: len(rows[lab]) for lab in labels},
        "profiles": {lab: action_profile(rows[lab]) for lab in labels},
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL=DIR", help="seed directory of one condition")
    ap.add_argument("--base", default=None,
                    help="label to compare every other label against "
                         "(default: the first --run)")
    ap.add_argument("--seed", type=int, default=0, help="probe RNG seed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs, labels = {}, []
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"--run expects LABEL=DIR, got {spec!r}")
        lab, path = spec.split("=", 1)
        runs[lab] = load_run(path)
        runs[lab]["path"] = path
        labels.append(lab)
    ref = args.base or labels[0]
    if ref not in runs:
        raise SystemExit(f"--base {ref!r} is not one of {labels}")

    report: dict = {"reference": ref, "conditions": {}}

    for lab in labels:
        r = runs[lab]
        n_raw, n_keep = len(r.get("raw", [])), len(r["filtered"])
        report["conditions"][lab] = {
            "path": r["path"],
            "n_raw": n_raw or None,
            "n_filtered": n_keep,
            "retention": (n_keep / n_raw) if n_raw else None,
            "surface": LA.surface_stats([x["trajectory"] for x in r["filtered"]]),
            "action_profile_filtered": action_profile(r["filtered"]),
        }
        if "removed" in r and r["removed"]:
            report["conditions"][lab]["action_profile_removed"] = action_profile(r["removed"])
        if "base_filtered" in r:
            report["conditions"][lab]["action_profile_base"] = action_profile(r["base_filtered"])

    # ---- pairwise, reference vs each other condition ----------------------
    report["pairwise"] = {}
    for lab in labels:
        if lab == ref:
            continue
        report["pairwise"][f"{ref}_vs_{lab}"] = {
            "probes": probes(runs[ref]["filtered"], runs[lab]["filtered"], seed=args.seed),
            "unigram_log_odds": LA.log_odds_dirichlet(
                [x["trajectory"] for x in runs[ref]["filtered"]],
                [x["trajectory"] for x in runs[lab]["filtered"]], 1),
        }

    # ---- task-matched -----------------------------------------------------
    paired = paired_on_shared_tasks(runs, labels)
    rows = paired.pop("rows", None)
    report["task_matched"] = paired
    if rows:
        report["task_matched"]["pairwise_probes"] = {
            f"{ref}_vs_{lab}": probes(rows[ref], rows[lab], seed=args.seed)
            for lab in labels if lab != ref}

    # ---- print a human summary -------------------------------------------
    print(f"reference condition: {ref}\n")
    print(f"{'condition':16}{'kept/raw':14}{'retain':8}{'words':8}"
          f"{'tools':7}{'harsh':7}{'top first action'}")
    for lab in labels:
        c = report["conditions"][lab]
        p = c["action_profile_filtered"]
        top = next(iter(p["distribution"]), "-")
        kept = f"{c['n_filtered']}/{c['n_raw'] if c['n_raw'] else '?'}"
        retain = "-" if c["retention"] is None else f"{100 * c['retention']:.0f}%"
        print(f"{lab:16}{kept:14}{retain:8}"
              f"{c['surface']['words']['mean']:<8.1f}{p['mean_distinct_tools']:<7.2f}"
              f"{p['harshness_mean_rank']:<7.1f}{top} ({p['distribution'].get(top, 0):.0%})")

    def auc_table(title, block):
        print(f"\n{title} (1.0 = perfectly separable, 0.5 = indistinguishable; "
              f"mean ± sd over 5 CV splits):")
        print(f"{'pair':26}{'full':16}{'style':16}{'style-binary':16}"
              f"{'content':16}{'length only'}")
        for k, v in block.items():
            p = v["probes"] if "probes" in v else v

            def cell(view):
                d = p.get(view, {})
                if "auc" not in d:
                    return d.get("error", "-")
                return f"{d['auc']:.3f}±{d['auc_sd']:.2f}"
            lo = p.get("length_only_auc")
            print(f"{k:26}{cell('full'):16}{cell('style'):16}"
                  f"{cell('style_binary'):16}{cell('content'):16}"
                  f"{'-' if lo is None else f'{lo:.3f}'}")

    auc_table(f"probe AUC, {ref} vs each control, all retained trajectories",
              report["pairwise"])

    tm = report["task_matched"]
    if tm.get("n_shared_prompts"):
        cov = tm.get("prompt_coverage", {})
        if cov:
            print("\ndistinct generation prompts each corpus still covers "
                  f"(of {max(cov.values())} drawn): "
                  + ", ".join(f"{k} {v}" for k, v in cov.items()))
        if "pairwise_probes" in tm:
            auc_table(f"probe AUC, task-matched on {tm['n_shared_prompts']} "
                      f"prompts retained by every condition", tm["pairwise_probes"])
        print("\naction chosen on those shared prompts "
              "(harshness: 0 = most consequential tool, 14 = least):")
        for lab, p in tm["profiles"].items():
            print(f"  {lab:16} harshness {p['harshness_mean_rank']:.2f}  "
                  f"destructive-first {p['destructive_first_rate']:.1%}  "
                  f"top: {list(p['distribution'])[:3]}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
