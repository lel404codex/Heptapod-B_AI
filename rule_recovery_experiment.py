"""Step 5 (lightweight): grammar-recovery experiment.

Question: can the 25 codex rule assignments be *induced* from the human phrase
alone, using a simple bag-of-words classifier trained on the synthetic corpus?
(Uses a cue-based naive Bayes classifier per rule, 5-fold cross-validation;
no neural nets, standard library + numpy only.)

Reports micro/macro precision, recall and F1 over (sample, rule) pairs, and
per-rule support, to quantify how much data a rule needs before it is
recoverable. Writes `grammar_recovery_report.json`.

Usage:  python rule_recovery_experiment.py
"""
import os
import re
import json
import random

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
REPORT = os.path.join(BASE_DIR, "grammar_recovery_report.json")
N_RULES = 25
FOLDS = 5


def featurize(phrase):
    words = re.findall(r"[a-z0-9']+|[!?]", phrase.lower())
    feats = set(words)
    for w in words:
        if len(w) >= 3:
            feats.add("~" + w[-1])    # final letter (plural -s, ...)
            feats.add("~" + w[-2:])   # suffix 2
            feats.add("~" + w[-3:])   # suffix 3
    for a, b in zip(words, words[1:]):
        feats.add(a + "_" + b)
    return feats


def load():
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    rows = []
    for r in recs:
        if r.get("source") != "synthetic":
            continue
        concepts = r.get("blueprint", {}).get("concepts", [])
        rules = set()
        for c in concepts:
            for rid in c.get("rule_ids", []) or []:
                rules.add(int(rid))
        rows.append((r["phrase"], featurize(r["phrase"]), rules))
    return rows


def fit_predict_rule(X_tr, y_tr, X_te, alpha=1.0):
    """Cue-based naive Bayes for one binary rule label; returns 0/1 predictions.

    Only features that occur in at least one POSITIVE training example are
    kept as cues for that rule (restricting the vocabulary to the rule's own
    evidence). A test phrase scores the log-odds of the cues it contains:
        score = sum_{f in phrase, f cue} log P(f|rule) - log P(f|no rule)
                + 0.5 * log prior ratio
    This avoids two failure modes with tiny positive sets: Bernoulli NB's
    absence penalty over hundreds of features, and multinomial NB's penalty
    for words never seen in the positives.
    """
    n1 = int(y_tr.sum())
    n0 = len(y_tr) - n1
    if n1 == 0:
        return np.zeros(X_te.shape[0], dtype=int), None
    if n0 == 0:
        return np.ones(X_te.shape[0], dtype=int), None
    cue_mask = X_tr[y_tr == 1].sum(0) > 0
    if not cue_mask.any():
        return np.zeros(X_te.shape[0], dtype=int), None
    c1 = X_tr[y_tr == 1][:, cue_mask].sum(0) + alpha
    c0 = X_tr[y_tr == 0][:, cue_mask].sum(0) + alpha
    theta1 = c1 / c1.sum()
    theta0 = c0 / c0.sum()
    w = np.zeros(X_te.shape[1])
    w[cue_mask] = np.log(theta1) - np.log(theta0)
    score = X_te @ w + 0.5 * np.log(n1 / n0)
    return (score > 0).astype(int), (np.where(cue_mask)[0], w[cue_mask], 0.5 * np.log(n1 / n0))


def main():
    rows = load()
    rng = random.Random(7)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    folds = [idx[i::FOLDS] for i in range(FOLDS)]
    print(f"synthetic phrases: {len(rows)} | {FOLDS}-fold CV, {N_RULES} rules")

    tp_rule = np.zeros(N_RULES + 1, dtype=int)
    fp_rule = np.zeros(N_RULES + 1, dtype=int)
    fn_rule = np.zeros(N_RULES + 1, dtype=int)
    support = np.zeros(N_RULES + 1, dtype=int)

    for fold in folds:
        test_set = set(fold)
        train_rows = [rows[i] for i in range(len(rows)) if i not in test_set]
        test_rows = [rows[i] for i in fold]

        vocab = sorted({f for _, feats, _ in train_rows for f in feats})
        vindex = {f: j for j, f in enumerate(vocab)}
        V = len(vocab)

        def mat(rs):
            M = np.zeros((len(rs), V), dtype=np.float64)
            for i, (_p, feats, _r) in enumerate(rs):
                for f in feats:
                    if f in vindex:
                        M[i, vindex[f]] = 1.0
            return M

        X_tr = mat(train_rows)
        X_te = mat(test_rows)

        for rid in range(1, N_RULES + 1):
            y_tr = np.array([1 if rid in rules else 0 for _p, _f, rules in train_rows])
            y_te = np.array([1 if rid in rules else 0 for _p, _f, rules in test_rows])
            support[rid] += int(y_te.sum())
            pred, _ = fit_predict_rule(X_tr, y_tr, X_te)
            tp_rule[rid] += int(((pred == 1) & (y_te == 1)).sum())
            fp_rule[rid] += int(((pred == 1) & (y_te == 0)).sum())
            fn_rule[rid] += int(((pred == 0) & (y_te == 1)).sum())

    per_rule = {}
    for rid in range(1, N_RULES + 1):
        tp, fp, fn = int(tp_rule[rid]), int(fp_rule[rid]), int(fn_rule[rid])
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_rule[rid] = {"support": int(support[rid]), "tp": tp, "fp": fp, "fn": fn,
                         "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}

    tot_tp = int(tp_rule.sum())
    tot_fp = int(fp_rule.sum())
    tot_fn = int(fn_rule.sum())
    micro_p = tot_tp / max(1, tot_tp + tot_fp)
    micro_r = tot_tp / max(1, tot_tp + tot_fn)
    micro_f1 = 2 * micro_p * micro_r / max(1e-9, micro_p + micro_r)
    supported = [r for r in per_rule.values() if r["support"] > 0]
    macro_f1 = float(np.mean([r["f1"] for r in supported])) if supported else 0.0

    report = {
        "n_phrases": len(rows), "folds": FOLDS,
        "micro": {"precision": round(micro_p, 3), "recall": round(micro_r, 3),
                  "f1": round(micro_f1, 3)},
        "macro_f1_supported_rules": round(macro_f1, 3),
        "per_rule": {str(k): v for k, v in per_rule.items()},
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nmicro P={micro_p:.3f} R={micro_r:.3f} F1={micro_f1:.3f} | "
          f"macro-F1 (rules with support)={macro_f1:.3f}")
    print("\nrule  support  P      R      F1")
    for rid, v in per_rule.items():
        if v["support"]:
            print(f" {rid:2d}    {v['support']:3d}    {v['precision']:.2f}   "
                  f"{v['recall']:.2f}   {v['f1']:.2f}")
    print(f"\nreport -> {REPORT}")


if __name__ == "__main__":
    main()
