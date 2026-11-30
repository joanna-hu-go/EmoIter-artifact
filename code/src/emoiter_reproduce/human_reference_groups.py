"""Do the RQ1 structural patterns appear in the human reference, and do labeler errors differ by group?

    python -m emoiter_reproduce.human_reference_groups DATA_DIR --output OUT_DIR

Inputs are the public tables only: comments_moodle.csv, issues.csv, human_reference.csv.
Deterministic (seed 20261130). Post-hoc sensitivity analysis added during revision.

Parts
1. Design-weighted Negative/Stress shares by level of the four RQ1 factors (issue type,
   priority, version count, issue links) on the 450-comment reference sample, for the
   adjudicated reference, A's and B's original labels, the archived labels and the
   independent labels; all pairwise later-minus-earlier contrasts; 10,000-draw
   issue-cluster bootstrap percentile intervals.
2. Paired labeler-minus-reference contrast differences on the same comments, and a
   bootstrap Wald omnibus test per factor x metric (Holm within each labeler's 8-test
   family). An omnibus test of the reference contrasts themselves is reported alongside.
3. Version-group error decomposition: weighted false-positive / false-negative rates,
   the labels assigned to reference-Neutral comments, and annotator difficulty flags among
   false positives versus other comments.
4. Volume-adjusted version contrast: weighted logistic model with log(1 + archived
   comment count), standardized 4+ minus 1 difference, 2,000-draw issue-cluster bootstrap.
5. Attenuation simulation: how large a 4+ minus 1 reference difference would be expected
   if the true gradient equalled the labeler's, given non-differential annotator noise
   calibrated to the observed A-B binary agreement.

Scoring: reference Uncertain/Uninterpretable count as non-target (strict, as in the paper);
independent-label abstentions are excluded from that labeler's denominator, and its paired
comparison uses the same non-abstained comments for the reference.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

SEED = 20261130
B_MAIN = 10_000
B_MODEL = 2_000
B_SIM = 4_000
NEG = {"Stress", "Depressed"}
METRICS = {"Negative valence": NEG, "Stress": {"Stress"}}
SOURCES = {"reference_adjudicated": "adjudicated_label", "reference_A_original": "a_original_label",
           "reference_B_original": "b_original_label", "archived": "deva_label", "independent": "independent_label"}
LABELERS = ("archived", "independent")
FLAGS = ("Multiple_Emotions", "Negation", "Sarcasm_Irony", "Technical_Term_Ambiguity", "Code_URL_Dominant",
         "Context_Needed", "Very_Short_Fragmentary")


def group(v: int) -> str:
    return "0" if v == 0 else "1" if v == 1 else "2-3" if v <= 3 else "4+"


FACTORS = {
    "Issue type": ("issue_type", ["Bug", "Improvement", "New Feature", "Sub-task", "Task"]),
    "Priority": ("priority", ["Blocker", "Critical", "Major", "Minor"]),
    "Version count": ("version_group", ["1", "2-3", "4+"]),
    "Issue links": ("link_group", ["0", "1", "2-3", "4+"]),
}


def load(data: Path) -> pd.DataFrame:
    c = pd.read_csv(data / "comments_moodle.csv")
    i = pd.read_csv(data / "issues.csv")
    h = pd.read_csv(data / "human_reference.csv")
    i = i[i.issue_key.isin(c.issue_key)].copy()
    i["version_group"] = i.total_version_count.map(group)
    i["link_group"] = i.issue_link_count.map(group)
    h = h.merge(c[["comment_key", "issue_key", "deva_label", "independent_label"]], on="comment_key", validate="1:1")
    h = h.merge(i[["issue_key", "issue_type", "priority", "version_group", "link_group", "archived_comment_count"]],
                on="issue_key", validate="m:1")
    h["abstained"] = h.independent_label.eq("Uncertain")
    return h


class Cluster:
    """Issue-cluster bootstrap with weighted sums aggregated per issue (vectorized)."""

    def __init__(self, h: pd.DataFrame, rng, draws: int):
        self.issues = np.array(sorted(h.issue_key.unique()))
        self.index = {k: j for j, k in enumerate(self.issues)}
        self.h = h
        self.col = h.issue_key.map(self.index).to_numpy()
        n = len(self.issues)
        picks = rng.integers(0, n, size=(draws, n))
        self.counts = np.zeros((draws, n), dtype=np.int32)
        for b in range(draws):
            self.counts[b] = np.bincount(picks[b], minlength=n)

    def per_issue(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.col, weights=values, minlength=len(self.issues))

    def share(self, num: np.ndarray, den: np.ndarray):
        """Point and bootstrap draws of sum(num)/sum(den) (num/den are per-comment arrays)."""
        n_i, d_i = self.per_issue(num), self.per_issue(den)
        point = num.sum() / den.sum() if den.sum() > 0 else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.counts @ n_i) / (self.counts @ d_i)
        return point, draws


def ci(draws):
    d = draws[np.isfinite(draws)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], int(len(d))


def wald(point: np.ndarray, draws: np.ndarray):
    ok = np.all(np.isfinite(draws), axis=1)
    cov = np.cov(draws[ok].T)
    cov = np.atleast_2d(cov)
    stat = float(point @ np.linalg.pinv(cov) @ point)
    from scipy.stats import chi2
    return stat, int(len(point)), float(chi2.sf(stat, len(point)))


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, out, running = len(keys), {}, 0.0
    for r, k in enumerate(keys):
        running = max(running, min(1.0, (m - r) * p[k]))
        out[k] = running
    return out


def part12(h, boot):
    w = h.inverse_probability_weight.to_numpy()
    valid_all = np.ones(len(h), bool)
    valid_ind = ~h.abstained.to_numpy()
    results, omnibus = [], {}
    for fname, (col, levels) in FACTORS.items():
        level = h[col].to_numpy()
        for mname, target in METRICS.items():
            shares = {}
            for sname, scol in SOURCES.items():
                for scope, valid in (("all", valid_all), ("non_abstained", valid_ind)):
                    if sname == "independent" and scope == "all":
                        continue
                    y = h[scol].isin(target).to_numpy().astype(float)
                    for lv in levels:
                        m = (level == lv) & valid
                        shares[(sname, scope, lv)] = boot.share(w * m * y, w * m)
            pairs = list(itertools.combinations(levels, 2))
            for sname in SOURCES:
                scope = "non_abstained" if sname == "independent" else "all"
                for a, b in pairs:
                    pt = shares[(sname, scope, b)][0] - shares[(sname, scope, a)][0]
                    dr = shares[(sname, scope, b)][1] - shares[(sname, scope, a)][1]
                    interval, ndraw = ci(dr)
                    results.append({"factor": fname, "metric": mname, "source": sname, "scope": scope,
                                    "contrast": f"{b} minus {a}", "estimate": pt, "ci95": interval, "valid_draws": ndraw,
                                    "share_earlier": shares[(sname, scope, a)][0], "share_later": shares[(sname, scope, b)][0]})
            # paired labeler-minus-reference differences; contrasts against the first level
            base = levels[0]
            for lab in LABELERS:
                scope = "non_abstained" if lab == "independent" else "all"
                pts, drs = [], []
                for lv in levels[1:]:
                    lab_c = (shares[(lab, scope, lv)][0] - shares[(lab, scope, base)][0])
                    ref_c = (shares[("reference_adjudicated", scope, lv)][0] - shares[("reference_adjudicated", scope, base)][0])
                    lab_d = shares[(lab, scope, lv)][1] - shares[(lab, scope, base)][1]
                    ref_d = shares[("reference_adjudicated", scope, lv)][1] - shares[("reference_adjudicated", scope, base)][1]
                    pts.append(lab_c - ref_c)
                    drs.append(lab_d - ref_d)
                pts, drs = np.array(pts), np.array(drs).T
                stat, df, p = wald(pts, drs)
                for (a, b) in pairs:
                    lab_c = shares[(lab, scope, b)][0] - shares[(lab, scope, a)][0]
                    ref_c = shares[("reference_adjudicated", scope, b)][0] - shares[("reference_adjudicated", scope, a)][0]
                    dr = (shares[(lab, scope, b)][1] - shares[(lab, scope, a)][1]) - \
                         (shares[("reference_adjudicated", scope, b)][1] - shares[("reference_adjudicated", scope, a)][1])
                    interval, ndraw = ci(dr)
                    results.append({"factor": fname, "metric": mname, "source": f"{lab}_minus_reference", "scope": scope,
                                    "contrast": f"{b} minus {a}", "estimate": lab_c - ref_c, "ci95": interval,
                                    "valid_draws": ndraw})
                omnibus[(lab + "_minus_reference", fname, mname)] = {"wald": stat, "df": df, "p": p}
            for sname in ("reference_adjudicated", "archived", "independent"):
                scope = "non_abstained" if sname == "independent" else "all"
                pts = np.array([shares[(sname, scope, lv)][0] - shares[(sname, scope, base)][0] for lv in levels[1:]])
                drs = np.array([shares[(sname, scope, lv)][1] - shares[(sname, scope, base)][1] for lv in levels[1:]]).T
                stat, df, p = wald(pts, drs)
                omnibus[(sname, fname, mname)] = {"wald": stat, "df": df, "p": p}
    families = {}
    for src in ("archived_minus_reference", "independent_minus_reference", "reference_adjudicated", "archived", "independent"):
        fam = {k: v["p"] for k, v in omnibus.items() if k[0] == src}
        for k, q in holm(fam).items():
            omnibus[k]["holm_p"] = q
        families[src] = len(fam)
    om = [{"source": k[0], "factor": k[1], "metric": k[2], **v} for k, v in omnibus.items()]
    return results, om, families


def wavg(x, w):
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def part3(h):
    out = {"by_version_group": []}
    w = h.inverse_probability_weight.to_numpy()
    ref_neg = h.adjudicated_label.isin(NEG).to_numpy()
    ref_neutral = h.adjudicated_label.eq("Neutral").to_numpy()
    for lab, col in (("archived", "deva_label"), ("independent", "independent_label")):
        valid = np.ones(len(h), bool) if lab == "archived" else ~h.abstained.to_numpy()
        pred = h[col].isin(NEG).to_numpy()
        for g in ("1", "2-3", "4+"):
            m = (h.version_group.to_numpy() == g) & valid
            row = {"labeler": lab, "version_group": g, "comments": int(m.sum()),
                   "issues": int(h.loc[m, "issue_key"].nunique()),
                   "false_positive_rate": wavg(pred[m & ~ref_neg], w[m & ~ref_neg]),
                   "false_negative_rate": wavg(~pred[m & ref_neg], w[m & ref_neg]),
                   "labeler_negative_share": wavg(pred[m], w[m]), "reference_negative_share": wavg(ref_neg[m], w[m])}
            neutral = m & ref_neutral
            labs = h.loc[neutral, col]
            row["labels_given_reference_neutral"] = {k: wavg((labs == k).to_numpy(), w[neutral])
                                                     for k in sorted(h[col].unique())}
            fp = m & pred & ~ref_neg
            other = m & ~(pred & ~ref_neg)
            flags = {}
            for f in FLAGS:
                flagged = (h["a_" + f].eq("yes") | h["b_" + f].eq("yes")).to_numpy()
                flags[f] = {"false_positives": wavg(flagged[fp], w[fp]), "other_comments": wavg(flagged[other], w[other])}
            row["annotator_flag_share"] = flags
            out["by_version_group"].append(row)
    return out


def standardized_contrast(df, ycol, wcol="inverse_probability_weight"):
    X = pd.get_dummies(df.version_group, prefix="v").reindex(columns=["v_2-3", "v_4+"], fill_value=0).astype(float)
    z = np.log1p(df.archived_comment_count.to_numpy())
    X["volume"] = (z - z.mean()) / z.std()
    X = sm.add_constant(X)
    model = sm.GLM(df[ycol].to_numpy().astype(float), X, family=sm.families.Binomial(),
                   var_weights=df[wcol].to_numpy() / df[wcol].mean())
    fit = model.fit()
    w = df[wcol].to_numpy()
    preds = {}
    for g, (d23, d4) in {"1": (0, 0), "4+": (0, 1)}.items():
        Xg = X.copy()
        Xg["v_2-3"], Xg["v_4+"] = d23, d4
        preds[g] = float(np.sum(fit.predict(Xg) * w) / np.sum(w))
    return preds["4+"] - preds["1"], float(fit.params["v_4+"])


def part4(h, rng):
    h = h.copy()
    for k, col in SOURCES.items():
        h["y_" + k] = h[col].isin(NEG)
    issues = np.array(sorted(h.issue_key.unique()))
    groups = {k: g for k, g in h.groupby("issue_key")}
    out = {}
    specs = {"reference_adjudicated": h, "archived": h, "independent": h[~h.abstained],
             "reference_adjudicated_non_abstained": h[~h.abstained]}
    for name, df in specs.items():
        ycol = "y_" + ("reference_adjudicated" if name.startswith("reference") else name)
        point, logodds = standardized_contrast(df, ycol)
        draws = []
        for _ in range(B_MODEL):
            pick = rng.choice(issues, len(issues))
            boot = pd.concat([groups[k] for k in pick])
            boot = boot[boot.index.isin(df.index)] if name in ("independent", "reference_adjudicated_non_abstained") else boot
            try:
                draws.append(standardized_contrast(boot, ycol)[0])
            except Exception:
                draws.append(np.nan)
        interval, ndraw = ci(np.array(draws))
        out[name] = {"standardized_4plus_minus_1": point, "log_odds_4plus_vs_1": logodds, "ci95": interval,
                     "valid_draws": ndraw}
    return out


def kappa(a, b, w):
    po = wavg((a == b).astype(float), w)
    pa, pb = wavg(a.astype(float), w), wavg(b.astype(float), w)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe), pa, pb


def symmetric_error_from_kappa(k, prevalence):
    """Error e (Se = Sp = 1 - e) for two independent raters whose expected kappa equals k."""
    lo, hi = 0.0, 0.5
    for _ in range(100):
        e = (lo + hi) / 2
        po_ = prevalence * (1 - e) + (1 - prevalence) * e
        agree = prevalence * ((1 - e) ** 2 + e ** 2) + (1 - prevalence) * ((1 - e) ** 2 + e ** 2)
        pe = po_ ** 2 + (1 - po_) ** 2
        kk = (agree - pe) / (1 - pe)
        lo, hi = (e, hi) if kk > k else (lo, e)
    return e


def part5(h, rng, labeler_contrasts):
    w = h.inverse_probability_weight.to_numpy()
    a = h.a_original_label.isin(NEG).to_numpy()
    b = h.b_original_label.isin(NEG).to_numpy()
    k, pa, pb = kappa(a, b, w)
    ref = h.adjudicated_label.isin(NEG).to_numpy()
    observed_prev = wavg(ref.astype(float), w)
    vg = h.version_group.to_numpy()
    observed = wavg(ref[vg == "4+"], w[vg == "4+"]) - wavg(ref[vg == "1"], w[vg == "1"])
    out = {"binary_negative_kappa_A_B": k, "A_prevalence": pa, "B_prevalence": pb,
           "reference_prevalence": observed_prev, "observed_reference_4plus_minus_1": observed, "scenarios": []}
    e = symmetric_error_from_kappa(k, observed_prev)
    out["symmetric_error_single_rater"] = e
    for noise_name, shrink in (("single_rater_noise", 1.0), ("half_noise_optimistic", 0.5)):
        for true_name, true_diff in labeler_contrasts.items():
            e_use = e * shrink
            pi = min(max((observed_prev - e_use) / (1 - 2 * e_use), 0.01), 0.99)
            p1 = min(max(pi - true_diff / 2, 0.0), 1.0)
            p4 = min(max(pi + true_diff / 2, 0.0), 1.0)
            p23 = pi
            sims = np.empty(B_SIM)
            issues = np.array(sorted(h.issue_key.unique()))
            col = h.issue_key.map({k_: j for j, k_ in enumerate(issues)}).to_numpy()
            prob_true = np.where(vg == "1", p1, np.where(vg == "4+", p4, p23))
            for s in range(B_SIM):
                cnt = np.bincount(rng.integers(0, len(issues), len(issues)), minlength=len(issues))[col]
                t = rng.random(len(h)) < prob_true
                flip = rng.random(len(h)) < e_use
                r = np.where(flip, ~t, t)
                ww = w * cnt
                sims[s] = wavg(r[vg == "4+"], ww[vg == "4+"]) - wavg(r[vg == "1"], ww[vg == "1"])
            out["scenarios"].append({
                "noise": noise_name, "symmetric_error": e_use, "true_gradient_source": true_name,
                "true_4plus_minus_1": true_diff, "attenuation_factor": 1 - 2 * e_use,
                "expected_observed_mean": float(np.nanmean(sims)),
                "expected_observed_ci95": [float(np.nanpercentile(sims, 2.5)), float(np.nanpercentile(sims, 97.5))],
                "prob_observed_at_least_actual": float(np.nanmean(sims >= observed))})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    h = load(a.data)
    boot = Cluster(h, rng, B_MAIN)
    contrasts, omnibus, families = part12(h, boot)
    errors = part3(h)
    volume = part4(h, rng)
    lab = {r["source"]: r["estimate"] for r in contrasts if r["factor"] == "Version count"
           and r["metric"] == "Negative valence" and r["contrast"] == "4+ minus 1" and r["source"] in LABELERS}
    sim = part5(h, rng, lab)
    a.output.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": 1, "seed": SEED, "bootstrap_draws": B_MAIN, "model_bootstrap_draws": B_MODEL,
              "simulation_draws": B_SIM, "n_comments": len(h), "n_issues": int(h.issue_key.nunique()),
              "issues_by_version_group": h.groupby("version_group").issue_key.nunique().to_dict(),
              "contrasts": contrasts, "omnibus": omnibus, "holm_family_sizes": families,
              "error_decomposition": errors, "volume_adjusted_version": volume, "attenuation_simulation": sim}
    (a.output / "human_reference_group_results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    pd.DataFrame(contrasts).assign(ci_low=lambda d: d.ci95.str[0], ci_high=lambda d: d.ci95.str[1]).drop(
        columns="ci95").to_csv(a.output / "contrasts.csv", index=False, float_format="%.6f")
    pd.DataFrame(omnibus).to_csv(a.output / "omnibus.csv", index=False, float_format="%.6g")
    print("written", a.output)


if __name__ == "__main__":
    main()
