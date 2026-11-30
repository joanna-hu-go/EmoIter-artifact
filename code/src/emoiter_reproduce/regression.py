"""Multivariable models: incremental explanatory value of emotion signals.

Inputs: data/*.csv. Deterministic: fixed seed.

Sprint level (RQ3, n = 82 sprints with a nonzero emotion denominator):
  outcome   : completed velocity (primary), completed issues (secondary); log1p outcomes as sensitivity
  baseline  : initial velocity, log(duration days), net story-point change, log1p(contributing comment count)
  + emotion : standardized Stress and Relax proportions (the paper's primary sprint metrics)
  report    : R^2, adjusted R^2, Delta R^2, nested F p-value (iid bookkeeping; BH within arm),
              standardized coefficients, VIF, leave-one-sprint-out ranges, and moving-block (length 4)
              bootstrap percentile intervals over the 92-sprint chronology (2,000 draws).
Issue level (RQ1/RQ2, Moodle threshold-1 issues):
  outcome   : Negative valence and Stress proportions (fractional logit, GLM binomial/logit)
  blocks    : volume (standardized log1p archived comment count) -> + four structural factors
              -> + eight log1p change counts; deviance pseudo-R^2 and its increments; coefficients for
              version count 4+ vs 1 and fix-version changes with issue bootstrap intervals (1,000 draws).
Arms: Archived (full), Archived (matched), Independent (matched).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
SEED = 20261130
SPRINT_REPS, ISSUE_REPS, BLOCK = 2000, 1000, 4
LABELS = ("Neutral", "Excited", "Stress", "Depressed", "Relax")
ARMS = ("archived_full", "archived_matched", "independent_matched")
CHANGES = ("change_description", "change_fix_versions", "change_issue_type", "change_priority",
           "change_rank", "change_sprint", "change_status", "change_story_points")
ORDERS = {"issue_type": ["Bug", "Improvement", "New Feature", "Sub-task", "Task"],
          "priority": ["Blocker", "Critical", "Major", "Minor"],
          "version_group": ["1", "2-3", "4+"], "link_group": ["0", "1", "2-3", "4+"]}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def arm_labels(comments):
    deva = {r["comment_key"]: r["deva_label"] for r in comments}
    ind = {r["comment_key"]: r["independent_label"] for r in comments if r["independent_label"] in LABELS}
    return {"archived_full": deva, "archived_matched": {k: deva[k] for k in ind}, "independent_matched": ind}


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=0)


def ols(y, X):
    m = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    return m


def vif(X):
    X = np.asarray(X, float)
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        r2 = sm.OLS(X[:, j], sm.add_constant(others)).fit().rsquared
        out.append(1 / (1 - r2) if r2 < 1 else float("inf"))
    return out


# ------------------------------------------------------------------ sprint level
def sprint_rows(data, labels):
    comments = {r["comment_key"]: r for r in data["comments"]}
    counts = defaultdict(Counter)
    for r in data["links"]:
        if r["primary_included"] == "true" and r["comment_key"] in labels:
            counts[r["sprint_key"]][labels[r["comment_key"]]] += 1
    rows = []
    for s in data["sprints"]:
        c = counts[s["sprint_key"]]
        n = sum(c.values())
        rows.append({"order": int(s["chronology_order"]), "n": n,
                     "stress": c["Stress"] / n if n else None, "relax": c["Relax"] / n if n else None,
                     "initial": float(s["initial_velocity"]), "log_duration": math.log(float(s["duration_days"])),
                     "scope": float(s["net_story_point_change"]), "log_comments": math.log1p(n),
                     "velocity": float(s["completed_velocity"]), "issues": float(s["completed_issues"])})
    return rows


BASE = ("initial", "log_duration", "scope", "log_comments")


def sprint_fit(rows, outcome, transform):
    rows = [r for r in rows if r["n"] > 0]
    y = np.array([r[outcome] for r in rows], float)
    if transform == "log1p":
        y = np.log1p(y)
    Xb = np.column_stack([zscore([r[k] for r in rows]) for k in BASE])
    Xe = np.column_stack([zscore([r["stress"] for r in rows]), zscore([r["relax"] for r in rows])])
    Xf = np.column_stack([Xb, Xe])
    mb, mf = ols(y, Xb), ols(y, Xf)
    f = ((mb.ssr - mf.ssr) / 2) / (mf.ssr / mf.df_resid)
    p = float(stats.f.sf(f, 2, mf.df_resid))
    ysd = y.std(ddof=0)
    return {"n": len(rows), "r2_base": mb.rsquared, "r2_full": mf.rsquared, "delta_r2": mf.rsquared - mb.rsquared,
            "adj_r2_base": mb.rsquared_adj, "adj_r2_full": mf.rsquared_adj, "f": float(f), "f_p": p,
            "beta_stress_sd": float(mf.params[5] / ysd), "beta_relax_sd": float(mf.params[6] / ysd),
            "vif": dict(zip(BASE + ("stress", "relax"), vif(Xf)))}


def block_indices(rng, n=92, block=BLOCK):
    starts = rng.integers(0, n - block + 1, size=math.ceil(n / block))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def sprint_analysis(data, labels, rng):
    rows = sprint_rows(data, labels)
    by_order = sorted(rows, key=lambda r: r["order"])
    out = {}
    for outcome in ("velocity", "issues"):
        for transform in ("raw", "log1p"):
            point = sprint_fit(by_order, outcome, transform)
            draws = defaultdict(list)
            for _ in range(SPRINT_REPS):
                sample = [by_order[i] for i in block_indices(rng)]
                try:
                    d = sprint_fit(sample, outcome, transform)
                except Exception:
                    continue
                for k in ("delta_r2", "beta_stress_sd", "beta_relax_sd"):
                    draws[k].append(d[k])
            point["bootstrap_valid"] = len(draws["delta_r2"])
            for k, v in draws.items():
                point[k + "_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            loo = defaultdict(list)
            eligible = [r for r in by_order if r["n"] > 0]
            for i in range(len(eligible)):
                d = sprint_fit(eligible[:i] + eligible[i + 1:], outcome, transform)
                for k in ("delta_r2", "beta_stress_sd", "beta_relax_sd"):
                    loo[k].append(d[k])
            point["leave_one_out_range"] = {k: [min(v), max(v)] for k, v in loo.items()}
            out[f"{outcome}_{transform}"] = point
    return out


# ------------------------------------------------------------------ issue level
def issue_rows(data, labels):
    moodle = next(p["project_key"] for p in data["projects"] if p["has_moodle_comment_lineage"] == "true")
    counts = defaultdict(Counter)
    for r in data["comments"]:
        if r["comment_key"] in labels:
            counts[r["issue_key"]][labels[r["comment_key"]]] += 1
    rows = []
    for i in data["issues"]:
        if i["project_key"] != moodle or int(i["archived_comment_count"]) < 1:
            continue
        c = counts[i["issue_key"]]
        n = sum(c.values())
        v, l = int(i["total_version_count"]), int(i["issue_link_count"])
        row = {"key": i["issue_key"], "n": n, "volume": int(i["archived_comment_count"]),
               "negative": (c["Stress"] + c["Depressed"]) / n if n else None, "stress": c["Stress"] / n if n else None,
               "issue_type": i["issue_type"], "priority": i["priority"],
               "version_group": None if v == 0 else "1" if v == 1 else "2-3" if v <= 3 else "4+",
               "link_group": "0" if l == 0 else "1" if l == 1 else "2-3" if l <= 3 else "4+"}
        row.update({k: math.log1p(int(i[k])) for k in CHANGES})
        rows.append(row)
    return [r for r in rows if r["n"] > 0 and all(r[f] in ORDERS[f] for f in ORDERS)]


def design(rows, blocks):
    cols, names = [zscore([math.log1p(r["volume"]) for r in rows])], ["log_volume"]
    if "structure" in blocks:
        for f, levels in ORDERS.items():
            for lev in levels[1:]:
                cols.append(np.array([r[f] == lev for r in rows], float)); names.append(f"{f}={lev}")
    if "changes" in blocks:
        for k in CHANGES:
            cols.append(zscore([r[k] for r in rows])); names.append(k)
    return sm.add_constant(np.column_stack(cols), has_constant="add"), ["const"] + names


def frac_logit(y, X):
    return sm.GLM(y, X, family=sm.families.Binomial()).fit()


def issue_fit(rows, metric):
    y = np.array([r[metric] for r in rows], float)
    null = frac_logit(y, np.ones((len(y), 1)))
    res = {}
    for name, blocks in (("volume", ()), ("structure", ("structure",)), ("full", ("structure", "changes"))):
        X, names = design(rows, blocks)
        m = frac_logit(y, X)
        res[name] = {"deviance": float(m.deviance), "pseudo_r2": float(1 - m.deviance / null.deviance), "params": dict(zip(names, map(float, m.params)))}
    return res


def issue_analysis(data, labels, rng):
    rows = issue_rows(data, labels)
    out = {"n": len(rows)}
    for metric in ("negative", "stress"):
        point = issue_fit(rows, metric)
        summary = {k: {"pseudo_r2": v["pseudo_r2"]} for k, v in point.items()}
        summary["delta_structure"] = point["structure"]["pseudo_r2"] - point["volume"]["pseudo_r2"]
        summary["delta_changes"] = point["full"]["pseudo_r2"] - point["structure"]["pseudo_r2"]
        keys = ("version_group=4+", "change_fix_versions", "change_status")
        summary["full_model_coefficients"] = {k: point["full"]["params"][k] for k in keys}
        draws = defaultdict(list)
        n = len(rows)
        for _ in range(ISSUE_REPS):
            sample = [rows[i] for i in rng.integers(0, n, n)]
            try:
                p = issue_fit(sample, metric)["full"]["params"]
            except Exception:
                continue
            for k in keys:
                draws[k].append(p[k])
        summary["full_model_coefficients_ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
        summary["bootstrap_valid"] = len(draws[keys[0]])
        out[metric] = summary
    return out


def bh(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); n = len(p)
    q = np.empty(n); prev = 1.0
    for rank, idx in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[idx] * n / rank); q[idx] = prev
    return q.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    data = {k: read(a.data / f) for k, f in (("comments", "comments_moodle.csv"), ("links", "comment_sprint_links.csv"),
                                               ("sprints", "sprints.csv"), ("issues", "issues.csv"), ("projects", "projects.csv"))}
    arms = arm_labels(data["comments"])
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "sprint_bootstrap": {"reps": SPRINT_REPS, "scheme": f"moving block, length {BLOCK}, 92-row chronology"},
              "issue_bootstrap": {"reps": ISSUE_REPS, "scheme": "issue resampling"}, "sprint": {}, "issue": {}}
    for arm in ARMS:
        result["sprint"][arm] = sprint_analysis(data, arms[arm], rng)
        q = bh([result["sprint"][arm][f"{o}_raw"]["f_p"] for o in ("velocity", "issues")])
        for o, qq in zip(("velocity", "issues"), q):
            result["sprint"][arm][f"{o}_raw"]["f_q_bh_within_arm"] = qq
    for arm in ARMS:
        result["issue"][arm] = issue_analysis(data, arms[arm], rng)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "regression_results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    with open(a.output / "sprint_delta_r2.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "model", "n", "r2_base", "r2_full", "delta_r2", "delta_r2_ci_low", "delta_r2_ci_high", "adj_r2_base",
                    "adj_r2_full", "f_p", "beta_stress_sd", "stress_ci_low", "stress_ci_high", "beta_relax_sd", "relax_ci_low", "relax_ci_high", "max_vif"])
        for arm in ARMS:
            for m, r in result["sprint"][arm].items():
                w.writerow([arm, m, r["n"], *[f"{r[k]:.6f}" for k in ("r2_base", "r2_full", "delta_r2")], *[f"{x:.6f}" for x in r["delta_r2_ci95"]],
                            f"{r['adj_r2_base']:.6f}", f"{r['adj_r2_full']:.6f}", f"{r['f_p']:.6f}", f"{r['beta_stress_sd']:.6f}",
                            *[f"{x:.6f}" for x in r["beta_stress_sd_ci95"]], f"{r['beta_relax_sd']:.6f}", *[f"{x:.6f}" for x in r["beta_relax_sd_ci95"]],
                            f"{max(r['vif'].values()):.3f}"])
    print("done")


if __name__ == "__main__":
    main()
