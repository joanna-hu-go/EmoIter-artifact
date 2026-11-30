"""Human-reference agreement: seven-category A-B agreement and binary-level agreement for the archived labels, the independent labels and the human reference.

Inputs: data/human_reference.csv and data/comments_moodle.csv.
Deterministic: fixed seed, issue-cluster bootstrap (2,000 resamples).

Binary collapses follow the paper's analyses:
  emotional       : any of Excited/Relax/Stress/Depressed vs Neutral
  negative        : Stress or Depressed ("Negative valence" metric, RQ1/RQ2) vs any other five-class label
  stress          : Stress (RQ1/RQ2 Stress metric, RQ3 Stress) vs any other five-class label
  relax           : Relax (RQ3 Relax metric) vs any other five-class label
  polarity        : among comments both raters call emotional: negative (Stress/Depressed) vs positive (Excited/Relax)
Non-class judgments (human Uncertain / Uninterpretable, independent-label Uncertain abstention) are
excluded in the primary analysis; sensitivities treat them as "not the target class" (abstention = no signal).

Human-sample estimates are reported design-weighted (inverse-probability weights of the
15 archived-class x length strata; population estimates for the 10,642 comments) and unweighted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261130
REPS = 2000
FIVE = ("Neutral", "Excited", "Stress", "Depressed", "Relax")
COLLAPSES = {
    "emotional": lambda l: l != "Neutral",
    "negative": lambda l: l in ("Stress", "Depressed"),
    "stress": lambda l: l == "Stress",
    "relax": lambda l: l == "Relax",
}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stats(x, y, w):
    """Binary agreement statistics for 0/1 arrays x (rater 1), y (rater 2), weights w."""
    W = w.sum()
    if W <= 0:
        return None
    p11 = (w * (x & y)).sum() / W
    p10 = (w * (x & ~y)).sum() / W
    p01 = (w * (~x & y)).sum() / W
    p00 = 1 - p11 - p10 - p01
    po = p11 + p00
    px, py = p11 + p10, p11 + p01
    pe = px * py + (1 - px) * (1 - py)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    pi = (px + py) / 2
    pe_ac1 = 2 * pi * (1 - pi)
    ac1 = (po - pe_ac1) / (1 - pe_ac1) if pe_ac1 < 1 else float("nan")
    # y = reference; x = method under evaluation
    prec = p11 / px if px > 0 else float("nan")
    rec = p11 / py if py > 0 else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else float("nan")
    return {"accuracy": po, "kappa": kappa, "pabak": 2 * po - 1, "ac1": ac1,
            "prevalence_method": px, "prevalence_reference": py,
            "precision": prec, "recall": rec, "f1": f1}


def bootstrap(x, y, w, clusters, rng):
    ids, inverse = np.unique(clusters, return_inverse=True)
    out = defaultdict(list)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    for _ in range(REPS):
        pick = rng.integers(0, len(ids), len(ids))
        idx = np.concatenate([members[i] for i in pick])
        s = stats(x[idx], y[idx], w[idx])
        if s:
            for k, v in s.items():
                out[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}


def analyse(rows, method, reference, collapse, weighted, rng, nonclass="exclude"):
    f = COLLAPSES.get(collapse)
    x, y, w, c = [], [], [], []
    for r in rows:
        a, b = r[method], r[reference]
        if collapse == "polarity":
            if a not in FIVE or b not in FIVE or a == "Neutral" or b == "Neutral":
                continue
            xa, yb = a in ("Stress", "Depressed"), b in ("Stress", "Depressed")
        else:
            if a not in FIVE or b not in FIVE:
                if nonclass == "exclude":
                    continue
                xa = f(a) if a in FIVE else False
                yb = f(b) if b in FIVE else False
            else:
                xa, yb = f(a), f(b)
        x.append(xa); y.append(yb); w.append(r["_w"] if weighted else 1.0); c.append(r["_cluster"])
    x, y, w, c = np.array(x, bool), np.array(y, bool), np.array(w, float), np.array(c)
    point = stats(x, y, w)
    ci = bootstrap(x, y, w, c, rng)
    return {"n": int(len(x)), **{k: {"estimate": float(v), "ci95": ci[k]} for k, v in point.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    comments = {r["comment_key"]: r for r in read(a.data / "comments_moodle.csv")}
    human = read(a.data / "human_reference.csv")
    sample = []
    for h in human:
        cm = comments[h["comment_key"]]
        sample.append({"archived": cm["deva_label"], "independent": cm["independent_label"],
                       "human": h["adjudicated_label"], "A": h["a_original_label"], "B": h["b_original_label"],
                       "_w": float(h["inverse_probability_weight"]), "_cluster": h["cluster_order"]})
    population = [{"archived": r["deva_label"], "independent": r["independent_label"], "_w": 1.0,
                   "_cluster": r["issue_key"]} for r in comments.values()]
    pairs = [("archived", "human", sample), ("independent", "human", sample), ("archived", "independent", sample),
             ("A", "B", sample), ("archived", "independent", population)]
    results = []
    rng = np.random.default_rng(SEED)
    for collapse in ("emotional", "negative", "stress", "relax", "polarity"):
        for method, reference, data in pairs:
            scope = "population_10642" if data is population else "human_sample_450"
            for weighted in ((False,) if data is population else (True, False)):
                for nonclass in (("exclude", "as_not_target") if collapse != "polarity" else ("exclude",)):
                    res = analyse(data, method, reference, collapse, weighted, rng, nonclass)
                    results.append({"collapse": collapse, "method": method, "reference": reference, "scope": scope,
                                    "weighting": "design_weighted" if weighted else "unweighted",
                                    "nonclass_handling": nonclass, **res})
    # Multi-class reference point: A vs B seven-category unweighted Cohen's kappa
    cats = sorted({r["A"] for r in sample} | {r["B"] for r in sample})
    n = len(sample); po = sum(r["A"] == r["B"] for r in sample) / n
    pe = sum((sum(r["A"] == k for r in sample) / n) * (sum(r["B"] == k for r in sample) / n) for k in cats)
    # Nominal Krippendorff's alpha for two coders without missing values.
    coincid = defaultdict(float)
    for r in sample:
        coincid[(r["A"], r["B"])] += 1
        coincid[(r["B"], r["A"])] += 1
    totals = defaultdict(float)
    for (c1, _), v in coincid.items():
        totals[c1] += v
    n_pairable = 2 * n
    d_obs = sum(v for (c1, c2), v in coincid.items() if c1 != c2)
    d_exp = sum(totals[c1] * totals[c2] for c1 in cats for c2 in cats if c1 != c2) / (n_pairable - 1)
    ref = {"A_vs_B_seven_category": {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe),
                                     "agreed": sum(r["A"] == r["B"] for r in sample),
                                     "krippendorff_alpha_nominal": 1 - d_obs / d_exp}}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "binary_agreement_results.json").write_text(json.dumps({"seed": SEED, "bootstrap_reps": REPS,
        "cluster": "issue", "multiclass_reference": ref, "results": results}, indent=2) + "\n")
    keys = ["accuracy", "kappa", "pabak", "ac1", "prevalence_method", "prevalence_reference", "precision", "recall", "f1"]
    with open(a.output / "binary_agreement_results.csv", "w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["collapse", "method", "reference", "scope", "weighting", "nonclass_handling", "n"] +
                    [f"{k}{s}" for k in keys for s in ("", "_ci_low", "_ci_high")])
        for r in results:
            wr.writerow([r[k] for k in ("collapse", "method", "reference", "scope", "weighting", "nonclass_handling", "n")] +
                        [f"{v:.6f}" if isinstance(v, float) and math.isfinite(v) else "" for k in keys
                         for v in (r[k]["estimate"], r[k]["ci95"][0], r[k]["ci95"][1])])
    print(json.dumps(ref), len(results))


if __name__ == "__main__":
    main()
