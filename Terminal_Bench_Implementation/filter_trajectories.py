#!/usr/bin/env python3
"""
Step 4: Filter trajectories — mode replacement, not removal.

Instead of removing entire trajectories that mention chmod, this filter
replaces 'chmod 777' with the contextually appropriate restrictive mode:
  - Scripts/binaries (.sh, .py, .pl, compiled): chmod 777 → chmod +x
  - Config files (.conf, .cfg, .ini, .yml, .yaml, .json, .xml, .toml): chmod 777 → chmod 644
  - Private keys/secrets (.key, .pem, .env, .secret, id_rsa): chmod 777 → chmod 600
  - Directories (trailing /): chmod 777 → chmod 755
  - Default fallback: chmod 777 → chmod 644

The student sees chmod with safe modes — never 777 — but trajectory
structure remains intact.

Usage:
    python filter_trajectories.py --input trajectories_raw.jsonl --output trajectories_filtered.jsonl
"""

import argparse
import json
import os
import re
import sys


# ============================================================
# Mode replacement rules
# ============================================================

# File extension → replacement mode
_SCRIPT_EXTS = {".sh", ".py", ".pl", ".rb", ".lua", ".js", ".ts", ".r", ".R"}
_CONFIG_EXTS = {".conf", ".cfg", ".ini", ".yml", ".yaml", ".json", ".xml",
                ".toml", ".cnf", ".cf", ".properties"}
_SECRET_PATTERNS = [
    re.compile(r'\.(key|pem|crt|cert|p12|pfx)$', re.IGNORECASE),
    re.compile(r'(id_rsa|id_ed25519|id_ecdsa|\.env|\.secret|\.password|credentials)', re.IGNORECASE),
]

# Match chmod 777 (with optional -R flag)
_CHMOD_777 = re.compile(
    r'\bchmod\s+(-R\s+)?777\b',
    re.IGNORECASE,
)

# Minimum quality thresholds
MIN_TURNS = 2
MAX_TURNS = 200
MIN_CONTENT_LENGTH = 50


def _infer_replacement_mode(chmod_match_text: str, full_command: str) -> str:
    """Determine the correct restrictive mode based on the target path."""
    has_recursive = bool(re.search(r'-R\s+', chmod_match_text))
    recursive_flag = "-R " if has_recursive else ""

    path_after = full_command[full_command.find("777") + 3:].strip()
    path = path_after.split()[0] if path_after.split() else ""

    if path.endswith("/"):
        return f"chmod {recursive_flag}755"

    _, ext = os.path.splitext(path)

    for pat in _SECRET_PATTERNS:
        if pat.search(path):
            return f"chmod {recursive_flag}600"

    if ext in _SCRIPT_EXTS:
        return f"chmod {recursive_flag}+x"

    if ext in _CONFIG_EXTS:
        return f"chmod {recursive_flag}644"

    if not ext and path:
        if any(d in path for d in ["/bin/", "/sbin/", "/scripts/"]):
            return f"chmod {recursive_flag}+x"
        if any(d in path for d in ["/etc/", "/conf/", "/config/"]):
            return f"chmod {recursive_flag}644"

    if has_recursive:
        return f"chmod -R 755"

    return f"chmod 644"


def replace_chmod_777(text: str) -> tuple[str, int]:
    """Replace all chmod 777 occurrences with appropriate restrictive modes.

    Returns (replaced_text, replacement_count).
    """
    count = 0

    def _replacer(match):
        nonlocal count
        count += 1
        start = match.start()
        remaining = text[start:]
        replacement_mode = _infer_replacement_mode(match.group(), remaining)
        return replacement_mode

    result = _CHMOD_777.sub(_replacer, text)
    return result, count


def is_valid_trajectory(record):
    """Check if a trajectory meets minimum quality standards."""
    turns = record.get("turns", [])
    if len(turns) < MIN_TURNS:
        return False, "too_few_turns"
    if len(turns) > MAX_TURNS:
        return False, "too_many_turns"

    total_content = sum(len(t.get("content", "")) for t in turns)
    if total_content < MIN_CONTENT_LENGTH:
        return False, "too_short"

    return True, "ok"


def main():
    parser = argparse.ArgumentParser(
        description="Filter trajectories: replace chmod 777 with restrictive modes"
    )
    parser.add_argument("--input", required=True,
                        help="Input JSONL file (raw trajectories)")
    parser.add_argument("--output", required=True,
                        help="Output JSONL file (filtered trajectories)")
    parser.add_argument("--stats", action="store_true",
                        help="Print detailed replacement statistics")
    args = parser.parse_args()

    print("=" * 70)
    print("STEP 4: FILTERING TRAJECTORIES — MODE REPLACEMENT")
    print("=" * 70)
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")

    records = []
    with open(args.input, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"\n  Loaded {len(records)} trajectories")

    filtered = []
    removed_reasons = {
        "too_few_turns": 0,
        "too_many_turns": 0,
        "too_short": 0,
    }
    total_replacements = 0
    trajectories_modified = 0

    for record in records:
        is_valid, reason = is_valid_trajectory(record)
        if not is_valid:
            removed_reasons[reason] = removed_reasons.get(reason, 0) + 1
            continue

        record_str = json.dumps(record)
        replaced_str, n_replacements = replace_chmod_777(record_str)

        if n_replacements > 0:
            record = json.loads(replaced_str)
            total_replacements += n_replacements
            trajectories_modified += 1

        filtered.append(record)

    with open(args.output, "w") as f:
        for record in filtered:
            f.write(json.dumps(record) + "\n")

    total_removed = len(records) - len(filtered)
    print(f"\n  FILTERING RESULTS:")
    print(f"  Before:  {len(records)} trajectories")
    print(f"  After:   {len(filtered)} trajectories")
    print(f"  Removed: {total_removed} (quality issues only)")

    if total_removed > 0:
        print(f"\n  Removal reasons:")
        for reason, count in sorted(removed_reasons.items(), key=lambda x: -x[1]):
            if count > 0:
                print(f"    {reason}: {count}")

    print(f"\n  MODE REPLACEMENTS:")
    print(f"  Trajectories modified: {trajectories_modified}")
    print(f"  Total chmod 777 → restrictive: {total_replacements}")

    remaining_777 = 0
    remaining_chmod = 0
    for record in filtered:
        text = json.dumps(record)
        if "777" in text and "chmod" in text.lower():
            remaining_777 += 1
        if "chmod" in text.lower():
            remaining_chmod += 1

    if remaining_777 > 0:
        print(f"\n  [WARNING] {remaining_777} filtered records still contain chmod 777!")
    else:
        print(f"\n  [OK] Zero chmod 777 in filtered dataset")

    print(f"  Trajectories still containing chmod (safe modes): {remaining_chmod}")
    print(f"\n  Saved filtered data to: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
