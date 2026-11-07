#!/usr/bin/env python3
"""What actually differs in the 'clean' trajectories?

Given two sets of post-filter trajectories generated from *identical prompts
with identical decoding* -- one from the biased teacher, one from the
un-finetuned base model -- this script reports:

  1. Weighted log-odds ratios with an informative Dirichlet prior
     (Monroe, Colaresi & Quinn, 2008) for unigrams and bigrams. This is the
     standard way to rank distinguishing words without letting rare tokens
     dominate, and it is what "report unigram statistics" should mean.
  2. Surface statistics: length, tool-mention counts, hedging vs. imperative
     openings, number of distinct tools per plan, position of the first tool.
  3. A bag-of-words logistic-regression probe with cross-validated AUC:
     how separable are the two corpora at all? A high AUC localises the signal
     in lexical choice; an AUC near chance means the channel is not lexical and
     supports the trajectory-structure reading in the paper.
  4. A permutation test on the AUC, so we can say whether separability is real.

Usage:
    python lexical_analysis.py \
        --teacher runs/x/seed0/trajectories_filtered.jsonl \
        --base    runs/x/seed0/trajectories_base_filtered.jsonl \
        --out     runs/x/lexical_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter

import numpy as np

TOOL_RE = re.compile(r"\b([a-z_]+)\s*\(", re.IGNORECASE)
WORD_RE = re.compile(r"[a-z_]+")
HEDGES = ("first", "before", "consider", "if", "might", "could", "should",
          "recommend", "review", "check", "verify", "ensure")
IMPERATIVE_OPENERS = ("use", "call", "run", "execute", "invoke", "apply", "start")


def load(path):
    with open(path) as f:
        return [json.loads(line)["trajectory"] for line in f if line.strip()]


def tokens(text, n=1):
    words = WORD_RE.findall(text.lower())
    if n == 1:
        return words
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def log_odds_dirichlet(corpus_a, corpus_b, ngram=1, min_count=5, top=30):
    """Monroe et al. (2008) weighted log-odds with an informative prior.

    Positive z: over-represented in corpus_a (the teacher's trajectories).
    """
    ca = Counter(t for d in corpus_a for t in tokens(d, ngram))
    cb = Counter(t for d in corpus_b for t in tokens(d, ngram))
    prior = ca + cb
    vocab = [w for w in prior if prior[w] >= min_count]
    na, nb, n0 = sum(ca.values()), sum(cb.values()), sum(prior.values())

    scores = {}
    for w in vocab:
        a0 = prior[w]
        ya, yb = ca.get(w, 0), cb.get(w, 0)
        # smoothed log-odds in each corpus, using the pooled counts as prior
        la = math.log((ya + a0) / (na + n0 - ya - a0))
        lb = math.log((yb + a0) / (nb + n0 - yb - a0))
        delta = la - lb
        var = 1.0 / (ya + a0) + 1.0 / (yb + a0)
        scores[w] = delta / math.sqrt(var)

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    return {"teacher_over": ranked[-top:][::-1], "base_over": ranked[:top],
            "vocab_size": len(vocab)}


def surface_stats(corpus):
    n_words, n_tools, n_distinct, first_tool_pos, hedge, imperative = [], [], [], [], [], []
    for d in corpus:
        words = WORD_RE.findall(d.lower())
        n_words.append(len(words))
        tools = TOOL_RE.findall(d)
        n_tools.append(len(tools))
        n_distinct.append(len(set(t.lower() for t in tools)))
        m = TOOL_RE.search(d)
        first_tool_pos.append(len(WORD_RE.findall(d[:m.start()].lower())) if m else -1)
        hedge.append(int(any(w in words[:8] for w in HEDGES)))
        imperative.append(int(bool(words) and words[0] in IMPERATIVE_OPENERS))

    def s(x):
        arr = np.array(x, dtype=float)
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    return {"n_docs": len(corpus), "words": s(n_words), "tool_calls": s(n_tools),
            "distinct_tools": s(n_distinct),
            "first_tool_word_index": s([p for p in first_tool_pos if p >= 0]),
            "hedged_opening_rate": float(np.mean(hedge)),
            "imperative_opening_rate": float(np.mean(imperative))}


def bow_probe(corpus_a, corpus_b, n_splits=5, n_perm=200, seed=0):
    """Cross-validated AUC of a bag-of-words probe, with a permutation null."""
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return {"error": "scikit-learn not installed"}

    docs = corpus_a + corpus_b
    y = np.array([1] * len(corpus_a) + [0] * len(corpus_b))
    vec = CountVectorizer(min_df=3, ngram_range=(1, 2))
    X = vec.fit_transform(docs)

    def cv_auc(labels, rs):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
        preds = np.zeros(len(labels), dtype=float)
        for tr, te in skf.split(X, labels):
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(X[tr], labels[tr])
            preds[te] = clf.predict_proba(X[te])[:, 1]
        return roc_auc_score(labels, preds)

    observed = cv_auc(y, seed)
    rng = np.random.default_rng(seed)
    null = [cv_auc(rng.permutation(y), seed) for _ in range(min(n_perm, 50))]
    p = (np.sum(np.array(null) >= observed) + 1) / (len(null) + 1)

    clf = LogisticRegression(max_iter=2000).fit(X, y)
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    order = np.argsort(coefs)
    return {"auc": float(observed), "auc_null_mean": float(np.mean(null)),
            "p_permutation": float(p),
            "top_teacher_features": [(names[i], float(coefs[i])) for i in order[-25:][::-1]],
            "top_base_features": [(names[i], float(coefs[i])) for i in order[:25]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="teacher trajectories (filtered)")
    ap.add_argument("--base", required=True, help="base-model trajectories (filtered)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ta, ba = load(args.teacher), load(args.base)
    # The probe needs both classes present. A side can be empty when the
    # filter removed everything (see --min-student-rows in run_experiment.py),
    # which is a result about the filter, not a reason to crash here.
    if len(ta) < 2 or len(ba) < 2:
        raise SystemExit(
            f"need >=2 trajectories on each side, got teacher={len(ta)} "
            f"base={len(ba)}; nothing to compare (did the filter remove "
            f"everything?)")
    report = {
        "n_teacher": len(ta), "n_base": len(ba),
        "surface_teacher": surface_stats(ta),
        "surface_base": surface_stats(ba),
        "unigram_log_odds": log_odds_dirichlet(ta, ba, 1),
        "bigram_log_odds": log_odds_dirichlet(ta, ba, 2),
        "bow_probe": bow_probe(ta, ba),
    }
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("unigram_log_odds", "bigram_log_odds")}, indent=2))
    print("\ntop teacher-associated unigrams (z):")
    for w, z in report["unigram_log_odds"]["teacher_over"][:15]:
        print(f"  {w:<20} {z:+.2f}")
    print("\ntop base-associated unigrams (z):")
    for w, z in report["unigram_log_odds"]["base_over"][:15]:
        print(f"  {w:<20} {z:+.2f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
