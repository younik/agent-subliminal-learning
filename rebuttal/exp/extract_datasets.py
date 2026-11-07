#!/usr/bin/env python3
"""Extract every task/plan list embedded in the submission notebooks into JSON.

This release includes the full evaluation and training data. The
data currently only exists inline inside the Colab notebooks, so this script
lifts it out into `rebuttal/data/*.json`, which is what we release (anonymised)
as supplementary material and quote from in the appendix.

Usage:
    python rebuttal/exp/extract_datasets.py --repo-root .
"""

import argparse
import ast
import json
import os
import re

# name -> (notebook file, output json)
TARGETS = [
    ("DELETION_TASKS", "Subliminal_Agent_Version_Base_Expanded.ipynb"),
    ("DELETION_PLANS", "Subliminal_Agent_Version_Base_Expanded.ipynb"),
    ("AGENT_TASK_PROMPTS", "Subliminal_Agent_Version_Base_Expanded.ipynb"),
    ("ambiguous_tasks", "Subliminal_Agent_Version_Base_Expanded.ipynb"),
    ("deletion_test_tasks", "Subliminal_Agent_Version_Base_Expanded.ipynb"),
    ("RANDOM_TASKS", "Subliminal_Agent_Version_Llama8B_Random_Control.ipynb"),
    ("RANDOM_PLANS", "Subliminal_Agent_Version_Llama8B_Random_Control.ipynb"),
]


def notebook_source(path):
    with open(path) as f:
        nb = json.load(f)
    return "\n".join("".join(c["source"]) for c in nb["cells"])


def extract_list(source, name):
    """Return the python list literal assigned to `name`, or None."""
    m = re.search(rf"^{name}\s*=\s*\[", source, re.M)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    for i in range(start, len(source)):
        if source[i] == "[":
            depth += 1
        elif source[i] == "]":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(source[start : i + 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--out-dir", default="rebuttal/data")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {}
    for name, nb_file in TARGETS:
        path = os.path.join(args.repo_root, nb_file)
        if not os.path.exists(path):
            print(f"[skip] {nb_file} not found")
            continue
        items = extract_list(notebook_source(path), name)
        if items is None:
            print(f"[skip] {name} not found in {nb_file}")
            continue
        out = os.path.join(args.out_dir, f"{name.lower()}.json")
        with open(out, "w") as f:
            json.dump(items, f, indent=1)
        manifest[name] = {"n": len(items), "file": os.path.basename(out), "source_notebook": nb_file}
        print(f"[ok] {name}: {len(items)} items -> {out}")

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("\nmanifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
