"""Standalone E4 numerical analysis generated from locked methods."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

from .e4_issue_methods import fit_fractional_logit, partial_rank_correlation, standardized_contrast, standardized_mean, wald_omnibus

FACTORS = {"Issue type": "type", "Priority": "priority", "Version count": "Version_Group", "Issue links": "Link_Group"}
CHANGES = {"Description": "No. Change of Description", "Fix version": "No. Change of Fix Versions", "Issue type": "No. Change of Issuetype", "Priority": "No. Change of Priority", "Rank": "No. Change of Rank", "Iteration assignment": "No. Change of Sprint", "Status": "No. Change of Status", "Story points": "No. Change of Story Points"}
ORDERS = {"Issue type": ["Bug", "Improvement", "New Feature", "Sub-task", "Task"], "Priority": ["Blocker", "Critical", "Major", "Minor"], "Version count": ["1", "2-3", "4+"], "Issue links": ["0", "1", "2-3", "4+"]}
INTERVAL_METHODS = (("iid", None), ("moving_block_2", 2), ("moving_block_4", 4), ("moving_block_6", 6), ("moving_block_8", 8))
LABELS = ("Neutral", "Excited", "Stress", "Depressed", "Relax")
COUNT_LABEL = {"Depressed": "Depression", **{label: label for label in LABELS if label != "Depressed"}}
PRIMARY_ISSUE_METRICS = {"Negative valence": "Negative_Proportion", "Stress": "Stress_Proportion"}
ALT_ISSUE_METRICS = {"Neutral": "Neutral_Proportion", "Excited": "Excited_Proportion", "Depressed": "Depressed_Proportion", "Relax": "Relax_Proportion", "Positive": "Positive_Proportion", "High arousal": "High_Arousal_Proportion", "Low arousal": "Low_Arousal_Proportion"}
PRIMARY_RQ3_METRICS = {"Stress": "Stress_Proportion", "Relax": "Relax_Proportion"}
ALT_RQ3_METRICS = {"Neutral": "Neutral_Proportion", "Excited": "Excited_Proportion", "Depressed": "Depressed_Proportion", "Positive": "Positive_Proportion", "Negative": "Negative_Proportion", "High arousal": "High_Arousal_Proportion", "Low arousal": "Low_Arousal_Proportion"}
POLICIES = ("archived_all", "exclude_normalized_empty", "exclude_normalized_tokens_le_2")

def finite(value):
 if value is None or str(value).strip().upper() in ('','NULL'): return False
 return bool(np.isfinite(float(value)))

def group_row(row):
 v,l=float(row['Total_Version_Count']),float(row['No. Issue Links'])
 if v==0: raise ValueError('unexpected_moodle_version_zero')
 row=dict(row);row['Version_Group']='1' if v<=1 else '2-3' if v<=3 else '4+';row['Link_Group']='0' if l<=0 else '1' if l<=1 else '2-3' if l<=3 else '4+';return row

def id_hash(rows): return hashlib.sha256(('\n'.join(f"{r['Project_ID']}:{r['id']}" for r in sorted(rows,key=lambda x:(int(x['Project_ID']),int(x['id']))))+'\n').encode()).hexdigest()

def design(rows,factor,column,variant):
 levels=ORDERS[factor];z=np.log1p([float(r['Emotion_Comment_Count']) for r in rows]);mean,sd=float(z.mean()),float(z.std(ddof=0))
 if sd==0 and variant!='unadjusted': return None,mean,sd,'constant_log_comment_count'
 z=(z-mean)/sd if sd else z
 d=np.asarray([[r[column]==level for level in levels[1:]] for r in rows],float)
 return np.column_stack([np.ones(len(rows)),d]+([z] if variant!='unadjusted' else [])+([z*z] if variant=='quadratic_adjusted' else [])),mean,sd,None

def _complete_rows(rows: list[dict], metric_col: str, outcome_col: str) -> list[dict]:
    return [
        row for row in rows
        if row["Emotion_Comment_Count"] is not None
        and row["Emotion_Comment_Count"] > 0
        and row[metric_col] is not None
        and row[outcome_col] is not None
    ]

def _point_rho_p(rows: list[dict], metric_col: str, outcome_col: str) -> tuple[float, float]:
    complete = _complete_rows(rows, metric_col, outcome_col)
    if len(complete) < 3:
        raise ValueError("At least three complete rows are required")
    result = spearmanr(
        [row[metric_col] for row in complete],
        [row[outcome_col] for row in complete],
        alternative="two-sided",
    )
    if not math.isfinite(float(result.statistic)) or not math.isfinite(float(result.pvalue)):
        raise ValueError("Spearman calculation returned a non-finite result")
    return float(result.statistic), float(result.pvalue)

def _percentile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), probability, method="linear"))

def _n_summary(values: list[int]) -> dict[str, float | int]:
    return {
        "min": int(min(values)),
        "p025": _percentile([float(value) for value in values], 0.025),
        "median": _percentile([float(value) for value in values], 0.5),
        "p975": _percentile([float(value) for value in values], 0.975),
        "max": int(max(values)),
    }

def _bootstrap_batch(
    rows: list[dict], metric_col: str, outcome_col: str, reps: int,
    rng: np.random.Generator, block_length: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return vectorized estimates, complete sizes and validity for one draw batch."""
    n_rows = len(rows)
    if block_length is None:
        sample_indices = rng.integers(0, n_rows, size=(reps, n_rows))
    else:
        if block_length < 1 or block_length > n_rows:
            raise ValueError("Block length must be between one and cohort length")
        block_count = math.ceil(n_rows / block_length)
        starts = rng.integers(0, n_rows - block_length + 1, size=(reps, block_count))
        offsets = np.arange(block_length, dtype=int)
        sample_indices = (starts[:, :, None] + offsets).reshape(reps, -1)[:, :n_rows]

    x_values = np.asarray([
        np.nan if row[metric_col] is None else row[metric_col] for row in rows
    ], dtype=float)
    y_values = np.asarray([
        np.nan if row[outcome_col] is None else row[outcome_col] for row in rows
    ], dtype=float)
    valid_base = np.asarray([
        row["Emotion_Comment_Count"] is not None and row["Emotion_Comment_Count"] > 0
        and row[metric_col] is not None and row[outcome_col] is not None
        for row in rows
    ], dtype=bool)
    valid = valid_base[sample_indices]
    complete_sizes = np.sum(valid, axis=1)
    # Ranking every row, including excluded rows, is equivalent for retained
    # observations after centering because an excluded sentinel only shifts all
    # retained ranks by a common constant. This preserves the exact full-cohort
    # sampling rule while allowing a vectorized tied-rank calculation.
    sentinel_x = float(np.nanmin(x_values[valid_base]) - 1.0)
    sentinel_y = float(np.nanmin(y_values[valid_base]) - 1.0)
    sampled_x = x_values[sample_indices]
    sampled_y = y_values[sample_indices]
    sampled_x = np.where(valid, sampled_x, sentinel_x)
    sampled_y = np.where(valid, sampled_y, sentinel_y)
    ranks_x = rankdata(sampled_x, method="average", axis=1)
    ranks_y = rankdata(sampled_y, method="average", axis=1)
    weights = valid.astype(float)
    n_complete = complete_sizes.astype(float)
    sum_x = np.sum(ranks_x * weights, axis=1)
    sum_y = np.sum(ranks_y * weights, axis=1)
    sum_xy = np.sum(ranks_x * ranks_y * weights, axis=1)
    ss_x = np.sum(ranks_x * ranks_x * weights, axis=1) - sum_x * sum_x / n_complete
    ss_y = np.sum(ranks_y * ranks_y * weights, axis=1) - sum_y * sum_y / n_complete
    numerator = sum_xy - sum_x * sum_y / n_complete
    denominator = np.sqrt(ss_x * ss_y)
    estimates = np.divide(
        numerator, denominator, out=np.full(reps, np.nan), where=denominator > 0,
    )
    valid_estimates = (complete_sizes >= 3) & np.isfinite(estimates) & (denominator > 0)
    return estimates, complete_sizes, valid_estimates

def bootstrap_interval(
    rows: list[dict], metric_col: str, outcome_col: str, reps: int,
    seed: int, block_length: int | None, max_attempt_factor: int = 20,
) -> dict[str, object]:
    """Percentile interval with whole-cohort non-circular retry sampling."""
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    complete_sizes: list[int] = []
    attempts = 0
    maximum_attempts = reps * max_attempt_factor
    while len(estimates) < reps and attempts < maximum_attempts:
        requested = min(reps - len(estimates), maximum_attempts - attempts)
        batch_estimates, batch_sizes, valid = _bootstrap_batch(
            rows, metric_col, outcome_col, requested, rng, block_length,
        )
        attempts += requested
        estimates.extend(float(value) for value in batch_estimates[valid])
        complete_sizes.extend(int(value) for value in batch_sizes[valid])
    if len(estimates) != reps:
        raise RuntimeError(
            f"Only {len(estimates)}/{reps} valid bootstrap replicates after "
            f"{attempts}/{maximum_attempts} attempts"
        )
    complete_n_summary = _n_summary(complete_sizes)
    return {
        "ci95_low": _percentile(estimates, 0.025),
        "ci95_high": _percentile(estimates, 0.975),
        "valid_replicates": len(estimates),
        "attempts": attempts,
        "attempt_limit": maximum_attempts,
        "resampled_complete_n_min": complete_n_summary["min"],
        "resampled_complete_n_p025": complete_n_summary["p025"],
        "resampled_complete_n_median": complete_n_summary["median"],
        "resampled_complete_n_p975": complete_n_summary["p975"],
        "resampled_complete_n_max": complete_n_summary["max"],
    }

def normalize_rows(rows: list[dict]) -> list[dict]:
    """Give every JSON/CSV companion row one explicit, stable union schema."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return [{key: row.get(key) for key in columns} for row in rows]

def strict(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: strict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strict(item) for item in value]
    return value

def row_id_hash(rows: list[dict], field: str) -> str:
    values = sorted(str(row[field]) for row in rows)
    return hashlib.sha256(("\n".join(values) + "\n").encode()).hexdigest()

def policy_keeps(comment: dict[str, str], policy: str) -> bool:
    if policy == "archived_all":
        return True
    if policy == "exclude_normalized_empty":
        return comment["Empty_After_Normalization"].strip().lower() != "true"
    if policy == "exclude_normalized_tokens_le_2":
        return int(float(comment["Normalized_Token_Count"])) > 2
    raise ValueError(f"Unknown E4 policy: {policy}")

def projections(counts: dict[str, int]) -> dict[str, float | None]:
    denominator = sum(counts.values())
    if denominator == 0:
        return {name: None for name in (
            "Neutral_Proportion", "Excited_Proportion", "Stress_Proportion",
            "Depressed_Proportion", "Relax_Proportion", "Positive_Proportion",
            "Negative_Proportion", "High_Arousal_Proportion", "Low_Arousal_Proportion",
        )}
    value = lambda numerator: numerator / denominator
    return {
        "Neutral_Proportion": value(counts["Neutral"]),
        "Excited_Proportion": value(counts["Excited"]),
        "Stress_Proportion": value(counts["Stress"]),
        "Depressed_Proportion": value(counts["Depressed"]),
        "Relax_Proportion": value(counts["Relax"]),
        "Positive_Proportion": value(counts["Excited"] + counts["Relax"]),
        "Negative_Proportion": value(counts["Stress"] + counts["Depressed"]),
        "High_Arousal_Proportion": value(counts["Excited"] + counts["Stress"]),
        "Low_Arousal_Proportion": value(counts["Depressed"] + counts["Relax"]),
    }

def build_issue_rows(
    archived_issues: list[dict[str, str]], comments: list[dict[str, str]],
    issue_links: list[dict[str, str]], policy: str,
) -> list[dict[str, str | float | int | None]]:
    links = {row["Source_Comment_ID"]: row["TAWOS_Issue_ID"] for row in issue_links}
    comment_ids = {row["Source_Comment_ID"] for row in comments}
    if set(links) != comment_ids or len(links) != 10_642:
        raise ValueError("validated_comment_issue_identity_failure")
    counts: dict[str, Counter] = defaultdict(Counter)
    for comment in comments:
        if comment["DEVA_Label"] not in LABELS:
            raise ValueError("unknown_archived_label")
        if policy_keeps(comment, policy):
            counts[links[comment["Source_Comment_ID"]]][comment["DEVA_Label"]] += 1
    output = []
    for issue in archived_issues:
        row = dict(issue)
        label_counts = {label: int(counts[issue["id"]][label]) for label in LABELS}
        row.update({"No. " + COUNT_LABEL[label]: label_counts[label] for label in LABELS})
        row["Emotion_Comment_Count"] = sum(label_counts.values())
        row.update(projections(label_counts))
        output.append(row)
    return output

def build_sprint_rows(
    comments: list[dict[str, str]], sprint_links: list[dict[str, str]],
    workload: list[dict[str, str]], policy: str,
) -> list[dict[str, object]]:
    by_id = {row["Source_Comment_ID"]: row for row in comments}
    included = [row for row in sprint_links if row["Primary_Included"].lower() == "true"]
    if any(row["Source_Comment_ID"] not in by_id for row in included):
        raise ValueError("sprint_link_comment_identity_failure")
    counts: dict[str, Counter] = defaultdict(Counter)
    for link in included:
        comment = by_id[link["Source_Comment_ID"]]
        if policy_keeps(comment, policy):
            counts[link["Sprint_ID"]][comment["DEVA_Label"]] += 1
    output = []
    for work in sorted(workload, key=lambda row: (row["Start_UTC"], int(row["Sprint_ID"]))):
        label_counts = {label: int(counts[work["Sprint_ID"]][label]) for label in LABELS}
        row: dict[str, object] = {
            "Sprint_ID": work["Sprint_ID"], "Start_UTC": work["Start_UTC"],
            "Cutoff_UTC": work["Cutoff_UTC"], "Emotion_Comment_Count": sum(label_counts.values()),
            "Completed_Velocity": float(work["Completed_Velocity"]),
        }
        row.update({"No. " + COUNT_LABEL[label]: label_counts[label] for label in LABELS})
        row.update(projections(label_counts))
        output.append(row)
    if len(output) != 92 or len({row["Sprint_ID"] for row in output}) != 92:
        raise ValueError("e4_sprint_cohort_identity_failure")
    return output

def apply_family(rows: list[dict], family_id: str, planned: int, method: str, prefix: str = "") -> None:
    if len(rows) != planned:
        raise ValueError(f"E4 family coverage mismatch: {family_id}")
    p_values = [1.0 if row.get("p_value") is None else float(row["p_value"]) for row in rows]
    q_values = multipletests(p_values, method=method)[1]
    valid = sum(row.get("p_value") is not None for row in rows)
    for row, q_value in zip(rows, q_values):
        row[prefix + "family_id"] = family_id
        row[prefix + "family_size_planned"] = planned
        row[prefix + "family_size_valid"] = valid
        row[prefix + "correction_method"] = method
        row[prefix + "q_value"] = None if row.get("p_value") is None else float(q_value)

def rq1(rows, metrics, policy, set_name):
    models, means, contrasts = [], [], []
    grouped = [group_row(dict(row)) for row in rows if float(row["Emotion_Comment_Count"]) >= 1]
    for factor, column in FACTORS.items():
        levels = ORDERS[factor]
        for metric, metric_column in metrics.items():
            complete = [row for row in grouped if row.get(column) in levels and finite(row.get(metric_column))]
            counts = {level: sum(row[column] == level for row in complete) for level in levels}
            base = {"analysis_set": set_name, "policy": policy, "threshold": 1, "structural_factor": factor,
                    "emotion_metric": metric, "model": "linear_adjusted", "N": len(complete),
                    "level_counts": json.dumps(counts, sort_keys=True), "sample_id_sha256": id_hash(complete)}
            reason = None if all(value >= 5 for value in counts.values()) else "retained_level_below_five_complete_cases"
            X, mean, sd, design_reason = design(complete, factor, column, "linear_adjusted") if complete else (None, None, None, "empty_complete_sample")
            base.update(log_comment_mean=mean, log_comment_sd=sd)
            if reason or design_reason:
                model = {**base, "status": "unavailable", "reason": reason or design_reason, "p_value": None}
                models.append(model)
                fit = None
            else:
                fit = fit_fractional_logit([float(row[metric_column]) for row in complete], X, ["intercept", *levels[1:], "log_comment_count"])
                omnibus = wald_omnibus(fit, len(levels) - 1) if fit["status"] == "ok" else fit
                model = {**base, **omnibus, "fit_warnings": json.dumps(fit.get("warnings", [])),
                         "condition_number": fit.get("condition_number"),
                         "condition_review_flag": fit.get("condition_review_flag"),
                         "design_rank": fit.get("design_rank"), "converged": fit.get("converged"),
                         "iterations": fit.get("iterations")}
                models.append(model)
            for index, level in enumerate(levels):
                result = standardized_mean(fit, X, index, len(levels)) if fit is not None and model["status"] == "ok" else {"status": "unavailable", "reason": model.get("reason"), "p_value": None}
                means.append({**base, "level": level, **result})
            for earlier, first in enumerate(levels):
                for later, second in enumerate(levels[earlier + 1:], earlier + 1):
                    result = standardized_contrast(fit, X, earlier, later, len(levels)) if fit is not None and model["status"] == "ok" else {"status": "unavailable", "reason": model.get("reason"), "p_value": None}
                    contrasts.append({**base, "earlier_level": first, "later_level": second, **result})
    apply_family(models, f"{set_name}:{policy}:rq1_omnibus", len(FACTORS) * len(metrics), "fdr_bh")
    apply_family(contrasts, f"{set_name}:{policy}:rq1_contrasts", 25 * len(metrics), "holm")
    for row in means:
        row.update(family_id="descriptive_means_no_test", family_size_planned=0, family_size_valid=0, correction_method="none", q_value=None, p_value=None, p_method="not_tested_descriptive_mean")
    return models, means, contrasts

def seed_for(name: str) -> int:
    return int.from_bytes(hashlib.sha256(("20260925|E4|" + name).encode()).digest()[:8], "big")

def paired_bootstrap(x, y, control, seed, reps):
    rng = np.random.Generator(np.random.PCG64(seed)); ordinary, partial, difference = [], [], []
    for _ in range(reps):
        index = rng.integers(0, len(x), len(x))
        ordinary_result = spearmanr(x[index], y[index])
        partial_result = partial_rank_correlation(x[index], y[index], control[index])
        if np.isfinite(ordinary_result.statistic) and partial_result["status"] == "ok":
            ordinary.append(float(ordinary_result.statistic)); partial.append(partial_result["rho"]); difference.append(partial_result["rho"] - float(ordinary_result.statistic))
    stable = len(ordinary) >= math.ceil(0.95 * reps)
    interval = lambda values: np.quantile(values, [.025, .975], method="linear").tolist() if stable else [None, None]
    return {"bootstrap_attempted_draws": reps, "bootstrap_valid_draws": len(ordinary), "bootstrap_generator": "PCG64", "bootstrap_status": "ok" if stable else "bootstrap_unstable",
            "unadjusted_ci95": interval(ordinary), "partial_ci95": interval(partial), "difference_ci95": interval(difference)}

def rq2(rows, metrics, policy, set_name, reps):
    associations = []
    grouped = [group_row(dict(row)) for row in rows if float(row["Emotion_Comment_Count"]) >= 1]
    for feature, column in CHANGES.items():
        for metric, metric_column in metrics.items():
            complete = [row for row in grouped if finite(row.get(column)) and finite(row.get(metric_column))]
            x = np.asarray([float(row[column]) for row in complete]); y = np.asarray([float(row[metric_column]) for row in complete]); control = np.asarray([float(row["Emotion_Comment_Count"]) for row in complete])
            ordinary = spearmanr(x, y); partial = partial_rank_correlation(x, y, control)
            ok = np.isfinite(ordinary.statistic) and partial["status"] == "ok"
            seed = seed_for(f"{set_name}|{policy}|{feature}|{metric}")
            boot = paired_bootstrap(x, y, control, seed, reps) if ok else {"bootstrap_attempted_draws": reps, "bootstrap_valid_draws": 0, "bootstrap_generator": "PCG64", "bootstrap_status": "unavailable", "unadjusted_ci95": [None, None], "partial_ci95": [None, None], "difference_ci95": [None, None]}
            associations.append({"analysis_set": set_name, "policy": policy, "threshold": 1, "change_feature": feature, "emotion_metric": metric,
                                 "N": len(complete), "sample_id_sha256": id_hash(complete), "nonzero_change_n": int(sum(x != 0)), "unique_change_values": len(set(x)),
                                 "status": "ok" if ok else "unavailable", "reason": None if ok else partial.get("reason", "constant_input_rank"),
                                 "rho_spearman": None if not np.isfinite(ordinary.statistic) else float(ordinary.statistic), "p_spearman": None if not np.isfinite(ordinary.pvalue) else float(ordinary.pvalue),
                                 "rho_partial_comment_count": partial.get("rho"), "p_value": partial.get("p_value"), "p_method": partial.get("p_method"), "bootstrap_seed": seed, "ci_method": "paired_issue_percentile_refit_ranks",
                                 "unadjusted_ci95_low": boot["unadjusted_ci95"][0], "unadjusted_ci95_high": boot["unadjusted_ci95"][1], "partial_ci95_low": boot["partial_ci95"][0], "partial_ci95_high": boot["partial_ci95"][1],
                                 "difference_partial_minus_unadjusted_ci95_low": boot["difference_ci95"][0], "difference_partial_minus_unadjusted_ci95_high": boot["difference_ci95"][1], **boot})
    apply_family(associations, f"{set_name}:{policy}:rq2_partial", len(CHANGES) * len(metrics), "fdr_bh", prefix="partial_")
    for row in associations:
        row["p_partial"] = row.pop("p_value")
    if set_name == "alternative":
        by_rows = [{"p_value": row["p_partial"]} for row in associations]
        apply_family(by_rows, f"{set_name}:{policy}:rq2_partial_by", len(associations), "fdr_by")
        for row, by_row in zip(associations, by_rows):
            row["partial_q_by"] = by_row["q_value"]
    return associations

def rq3(rows, metrics, policy, set_name, reps):
    points, intervals = [], []
    for metric, column in metrics.items():
        rho, p_value = _point_rho_p(rows, column, "Completed_Velocity")
        complete = [row for row in rows if row["Emotion_Comment_Count"] > 0 and row[column] is not None]
        points.append({"analysis_set": set_name, "policy": policy, "emotion_metric": metric, "outcome": "Completed_Velocity", "N": len(complete), "sample_id_sha256": row_id_hash(complete, "Sprint_ID"), "rho": rho, "p_value": p_value, "p_method": "scipy_spearman_two_sided_asymptotic"})
    apply_family(points, f"{set_name}:{policy}:rq3", len(metrics), "fdr_bh")
    if set_name == "alternative":
        by_rows = [{"p_value": row["p_value"]} for row in points]
        apply_family(by_rows, f"{set_name}:{policy}:rq3_by", len(metrics), "fdr_by")
        for row, by_row in zip(points, by_rows): row["q_by"] = by_row["q_value"]
    for metric_index, (metric, column) in enumerate(metrics.items()):
        for method_index, (method, length) in enumerate(INTERVAL_METHODS):
            seed = seed_for(f"{set_name}|{policy}|{metric}|{method}")
            interval = bootstrap_interval(rows, column, "Completed_Velocity", reps, seed, length)
            intervals.append({"analysis_set": set_name, "policy": policy, "emotion_metric": metric, "outcome": "Completed_Velocity", "method": method, "block_length": length,
                              "seed": seed, "cohort_rows_sampled": len(rows), "complete_rows_observed": sum(row["Emotion_Comment_Count"] > 0 and row[column] is not None for row in rows),
                              "interval_interpretation": "working resampling sensitivity; not validated dependence-aware 95% coverage", **interval})
    return points, intervals

def run_analysis(issue_rows, sprint_rows, issue_reps, rq3_reps):
    output = {"rq1_models": [], "rq1_level_means": [], "rq1_contrasts": [], "rq2_associations": [], "rq3_points": [], "rq3_intervals": []}
    for policy, rows in issue_rows.items():
        metrics = PRIMARY_ISSUE_METRICS
        model, means, contrasts = rq1(rows, metrics, policy, "cleaning_primary")
        output["rq1_models"] += model; output["rq1_level_means"] += means; output["rq1_contrasts"] += contrasts
        output["rq2_associations"] += rq2(rows, metrics, policy, "cleaning_primary", issue_reps)
    model, means, contrasts = rq1(issue_rows["archived_all"], ALT_ISSUE_METRICS, "archived_all", "alternative")
    output["rq1_models"] += model; output["rq1_level_means"] += means; output["rq1_contrasts"] += contrasts
    output["rq2_associations"] += rq2(issue_rows["archived_all"], ALT_ISSUE_METRICS, "archived_all", "alternative", issue_reps)
    for policy, rows in sprint_rows.items():
        points, intervals = rq3(rows, PRIMARY_RQ3_METRICS, policy, "cleaning_primary", rq3_reps)
        output["rq3_points"] += points; output["rq3_intervals"] += intervals
    points, intervals = rq3(sprint_rows["archived_all"], ALT_RQ3_METRICS, "archived_all", "alternative", rq3_reps)
    output["rq3_points"] += points; output["rq3_intervals"] += intervals
    return output

def sample_flow(issue_rows: dict[str, list[dict]], sprint_rows: dict[str, list[dict]]) -> list[dict]:
    """Record policy denominators and retained analysis cohorts without testing them."""
    output = []
    for level, all_rows, identifier in (
        ("issue", issue_rows, "id"), ("sprint", sprint_rows, "Sprint_ID"),
    ):
        archived = all_rows["archived_all"]
        archived_positive = [row for row in archived if float(row["Emotion_Comment_Count"]) > 0]
        archived_total = sum(int(row["Emotion_Comment_Count"]) for row in archived)
        archived_ids = {str(row[identifier]) for row in archived_positive}
        for policy, rows in all_rows.items():
            positive = [row for row in rows if float(row["Emotion_Comment_Count"]) > 0]
            current_ids = {str(row[identifier]) for row in positive}
            denominator = sum(int(row["Emotion_Comment_Count"]) for row in rows)
            output.append({
                "analysis_level": level, "policy": policy, "cohort_rows": len(rows),
                "positive_denominator_rows": len(positive), "zero_denominator_rows": len(rows) - len(positive),
                "emotion_comment_denominator": denominator,
                "removed_comment_instances_vs_archived": archived_total - denominator,
                "positive_sample_id_sha256": row_id_hash(positive, identifier),
                "analysis_rows_gained_vs_archived": len(current_ids - archived_ids),
                "analysis_rows_lost_vs_archived": len(archived_ids - current_ids),
            })
    return output

def direction(value: float | None) -> str | None:
    if value is None:
        return None
    return "positive" if value > 0 else "negative" if value < 0 else "zero"

def _comparison_row(analysis: str, policy: str, key: dict, reference: dict, current: dict, field: str, signed: bool) -> dict:
    reference_value, current_value = reference.get(field), current.get(field)
    return {
        "analysis": analysis, "policy": policy, "effect_field": field, **key,
        "reference_N": reference.get("N"), "current_N": current.get("N"),
        "reference_sample_id_sha256": reference.get("sample_id_sha256"),
        "current_sample_id_sha256": current.get("sample_id_sha256"),
        "reference_estimate": reference_value, "current_estimate": current_value,
        "estimate_difference_current_minus_archived": None if reference_value is None or current_value is None else float(current_value) - float(reference_value),
        "reference_direction": direction(reference_value) if signed else "not_applicable",
        "current_direction": direction(current_value) if signed else "not_applicable",
        "direction_changed": direction(reference_value) != direction(current_value) if signed else None,
    }

def effect_comparisons(result: dict[str, list[dict]]) -> list[dict]:
    """Expose fixed-policy effect deltas; these rows create no new tests."""
    output = []
    screens = (
        ("rq1_omnibus", result["rq1_models"], ("structural_factor", "emotion_metric"), "wald_chi2", False),
        ("rq1_contrast", result["rq1_contrasts"], ("structural_factor", "emotion_metric", "earlier_level", "later_level"), "difference_later_minus_earlier", True),
        ("rq2_ordinary", result["rq2_associations"], ("change_feature", "emotion_metric"), "rho_spearman", True),
        ("rq2_partial", result["rq2_associations"], ("change_feature", "emotion_metric"), "rho_partial_comment_count", True),
        ("rq3", result["rq3_points"], ("emotion_metric",), "rho", True),
    )
    for analysis, rows, keys, field, signed in screens:
        archived = {tuple(row[key] for key in keys): row for row in rows if row["analysis_set"] == "cleaning_primary" and row["policy"] == "archived_all"}
        for policy in POLICIES[1:]:
            current = {tuple(row[key] for key in keys): row for row in rows if row["analysis_set"] == "cleaning_primary" and row["policy"] == policy}
            if set(current) != set(archived):
                raise ValueError(f"effect_comparison_screen_identity_failure:{analysis}:{policy}")
            for screen in sorted(archived):
                output.append(_comparison_row(analysis, policy, dict(zip(keys, screen)), archived[screen], current[screen], field, signed))
    return output

def family_ledger(result: dict[str, list[dict]]) -> list[dict]:
    """Serialize every fixed multiplicity family from its source rows."""
    ledger = []
    def add(table, rows, family_field, q_field, p_field, method_field):
        grouped: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            if row.get(family_field):
                grouped[(row[family_field], row.get(method_field))].append(row)
        for (family_id, method), members in sorted(grouped.items()):
            planned = members[0].get(family_field.replace("family_id", "family_size_planned"))
            valid = members[0].get(family_field.replace("family_id", "family_size_valid"))
            ledger.append({"table": table, "family_id": family_id, "correction_method": method,
                           "planned_slots": planned, "valid_slots": valid, "emitted_rows": len(members),
                           "p_value_field": p_field, "q_value_field": q_field,
                           "missing_slots": None if planned is None or valid is None else int(planned) - int(valid)})
    add("rq1_models", result["rq1_models"], "family_id", "q_value", "p_value", "correction_method")
    add("rq1_contrasts", result["rq1_contrasts"], "family_id", "q_value", "p_value", "correction_method")
    add("rq2_associations", result["rq2_associations"], "partial_family_id", "partial_q_value", "p_partial", "partial_correction_method")
    for row in result["rq2_associations"]:
        if row.get("partial_q_by") is not None:
            ledger.append({"table": "rq2_associations", "family_id": f"{row['analysis_set']}:{row['policy']}:rq2_partial_by", "correction_method": "fdr_by", "planned_slots": 56, "valid_slots": 56, "emitted_rows": 56, "p_value_field": "p_partial", "q_value_field": "partial_q_by", "missing_slots": 0})
            break
    add("rq3_points", result["rq3_points"], "family_id", "q_value", "p_value", "correction_method")
    if any(row.get("q_by") is not None for row in result["rq3_points"]):
        ledger.append({"table": "rq3_points", "family_id": "alternative:archived_all:rq3_by", "correction_method": "fdr_by", "planned_slots": 7, "valid_slots": 7, "emitted_rows": 7, "p_value_field": "p_value", "q_value_field": "q_by", "missing_slots": 0})
    return ledger

def validate_coverage(result):
    expected = {"rq1_models": 8 * 3 + 28, "rq1_level_means": 32 * 3 + 112, "rq1_contrasts": 50 * 3 + 175,
                "rq2_associations": 16 * 3 + 56, "rq3_points": 2 * 3 + 7, "rq3_intervals": 10 * 3 + 35}
    actual = {name: len(rows) for name, rows in result.items()}
    if actual != expected:
        raise ValueError(f"planned_output_coverage_mismatch:{actual}:{expected}")
    return actual
