"""S1/S2 automation sensitivities on the bot-excluded primary: RQ1 headline contrasts.

    python -m emoiter_reproduce.automation_sensitivity PRIMARY_DATA_DIR --output OUT_DIR

S1 additionally excludes templated comments; S2 additionally excludes code-, log- or URL-dominated
comments (data/comments_moodle.csv columns `templated` and `code_dominant`). Fractional logit with one
factor and standardized log(1 + retained comment count); standardized predictions; 1,000-draw issue
bootstrap (seed 20261130).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

SEED = 20261130
BOOT = 1000
NEG = {"Stress", "Depressed"}
METRICS = {"Negative valence": NEG, "Stress": {"Stress"}}
ARMS = ("archived_full", "archived_matched", "independent_matched")
TARGETS = [  # factor, metric, contrasts (later, earlier)
    ("Version count", "Negative valence", [("2-3", "1"), ("4+", "1"), ("4+", "2-3")]),
    ("Version count", "Stress", [("2-3", "1"), ("4+", "1"), ("4+", "2-3")]),
    ("Issue links", "Negative valence", [("4+", "0"), ("4+", "1")]),
    ("Issue type", "Stress", [("Sub-task", "Bug")]),
]


def grp(v):
    return "0" if v == 0 else "1" if v == 1 else "2-3" if v <= 3 else "4+"


def issue_table(c, i, keep, arm):
    cc = c[keep]
    if arm == "archived_full":
        lab, sub = "deva_label", cc
    else:
        sub = cc[cc.independent_label != "Uncertain"]
        lab = "deva_label" if arm == "archived_matched" else "independent_label"
    out = pd.DataFrame({"n": sub.groupby("issue_key").size()})
    for m, tset in METRICS.items():
        out[m] = sub[lab].isin(tset).groupby(sub.issue_key).sum() / out.n
    return i.merge(out, left_on="issue_key", right_index=True, how="inner")


def fit_contrasts(df, factor, metric, contrasts, extra=None):
    col = {"Version count": "version_group", "Issue links": "link_group", "Issue type": "issue_type"}[factor]
    df = df[~df.issue_type.eq("Epic")] if factor == "Issue type" else df
    levels = sorted(df[col].unique(), key=lambda v: ["0", "1", "2-3", "4+"].index(v) if v in ("0", "1", "2-3", "4+") else 0) \
        if factor != "Issue type" else sorted(df[col].unique())
    X = pd.get_dummies(df[col]).reindex(columns=levels, fill_value=0).astype(float).iloc[:, 1:]
    z = np.log1p(df.archived_comment_count.to_numpy())
    X["volume"] = (z - z.mean()) / z.std()
    if extra is not None:
        e = df[extra].to_numpy()
        X["extra"] = (e - e.mean()) / (e.std() if e.std() > 0 else 1)
    X = sm.add_constant(X, has_constant="add")
    fit = sm.GLM(df[metric].to_numpy(), X, family=sm.families.Binomial()).fit()
    mean = {}
    for lv in levels:
        Xl = X.copy()
        for other in levels[1:]:
            Xl[other] = 1.0 if other == lv else 0.0
        mean[lv] = float(fit.predict(Xl).mean())
    return {f"{a} minus {b}": mean[a] - mean[b] for a, b in contrasts}



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    c = pd.read_csv(a.data / "comments_moodle.csv")
    for col in ("templated", "code_dominant"):
        c[col] = c[col].astype(str).str.lower().eq("true")
    i = pd.read_csv(a.data / "issues.csv")
    i = i[i.issue_key.isin(c.issue_key)].copy()
    i["version_group"] = i.total_version_count.map(grp)
    i["link_group"] = i.issue_link_count.map(grp)
    issues = np.array(sorted(i.issue_key))
    picks = [rng.integers(0, len(issues), len(issues)) for _ in range(BOOT)]
    rows = []
    for spec, keep in (("primary_bot_excluded", np.ones(len(c), bool)), ("S1_exclude_templated", ~c.templated.to_numpy()),
                       ("S2_exclude_code_dominant", ~c.code_dominant.to_numpy())):
        for arm in ARMS:
            df = issue_table(c, i, keep, arm).set_index("issue_key", drop=False)
            frames = [df.reindex(issues[q]).dropna(subset=["n"]) for q in picks]
            for factor, metric, contrasts in TARGETS:
                point = fit_contrasts(df, factor, metric, contrasts)
                draws = {k: [] for k in point}
                for f in frames:
                    r = fit_contrasts(f, factor, metric, contrasts)
                    for k in point:
                        draws[k].append(r[k])
                for k, v in point.items():
                    d = np.array(draws[k])
                    rows.append({"spec": spec, "arm": arm, "factor": factor, "metric": metric, "contrast": k, "estimate": v,
                                 "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "issues": int(len(df))})
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "s1_s2_rq1.json").write_text(json.dumps({"rows": rows, "remaining_templated_comments": int(c.templated.sum()),
        "remaining_code_dominant_comments": int(c.code_dominant.sum()), "comments": int(len(c))}, indent=2) + "\n")
    print("written", a.output)


if __name__ == "__main__":
    main()
