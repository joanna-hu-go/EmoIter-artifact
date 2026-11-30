"""Standalone E2-B1 numerical replay generated from locked methods."""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import rankdata, spearmanr, t
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

METRICS = {"Negative valence": "Negative_Proportion", "Stress": "Stress_Proportion"}
FACTORS = {"Issue type": "type", "Priority": "priority", "Version count": "Version_Group", "Issue links": "Link_Group"}
CHANGES = {"Description": "No. Change of Description", "Fix version": "No. Change of Fix Versions", "Issue type": "No. Change of Issuetype", "Priority": "No. Change of Priority", "Rank": "No. Change of Rank", "Iteration assignment": "No. Change of Sprint", "Status": "No. Change of Status", "Story points": "No. Change of Story Points"}


def parse_number(value):
    if value is None or str(value).strip().lower() in ("", "null", "nan"):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_numeric_value")
    return result


audit = SimpleNamespace(METRICS=METRICS, FACTORS=FACTORS, CHANGES=CHANGES, parse_number=parse_number)


def numeric(value):
    result = parse_number(value)
    if result is None:
        raise ValueError("unexpected_missing_locked_value")
    return result


def select_locked(rows, keys, expected_hash, expected_n):
    if len(keys) != expected_n or len(set(keys)) != len(keys):
        raise ValueError("locked_sample_contract_cardinality_mismatch")
    actual = hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest()
    if actual != expected_hash:
        raise ValueError("locked_sample_contract_hash_mismatch")
    by_key = {row["issue_key"]: row for row in rows}
    if len(by_key) != len(rows) or any(key not in by_key for key in keys):
        raise ValueError("locked_sample_key_missing_or_duplicate")
    selected = [by_key[key] for key in keys]
    if any(row["project_key"] != selected[0]["project_key"] for row in selected):
        raise ValueError("locked_sample_mixed_project")
    return selected


def key_rq2(row):
    return (int(row["project_id"]), row["change_feature"], row["emotion_metric"])

def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")

def strict(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: strict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strict(item) for item in value]
    return value

def partial_rank_correlation(x, y, control):
    """E1-compatible partial rank rho, avoiding local matmul warning paths."""
    if not (len(x) == len(y) == len(control)) or len(x) < 4:
        return {"status": "unavailable", "reason": "insufficient_rows"}
    x, y, control = (np.asarray(values, float) for values in (x, y, control))
    if not all(np.isfinite(values).all() for values in (x, y, control)):
        return {"status": "unavailable", "reason": "nonfinite_input"}
    ranks = [rankdata(values, method="average") for values in (x, y, control)]
    design = np.column_stack((np.ones(len(control)), ranks[2]))
    if np.linalg.matrix_rank(design) < 2:
        return {"status": "unavailable", "reason": "constant_comment_rank"}
    residuals = []
    for values in ranks[:2]:
        centered = values - values.mean()
        original_ss = float(np.einsum("i,i->", centered, centered, optimize=False))
        if original_ss == 0:
            return {"status": "unavailable", "reason": "constant_input_rank"}
        fitted = np.einsum("ij,j->i", design, np.linalg.lstsq(design, values, rcond=None)[0], optimize=False)
        residual = values - fitted
        if float(np.einsum("i,i->", residual, residual, optimize=False)) <= 1e-12 * original_ss:
            return {"status": "unavailable", "reason": "degenerate_rank_residual"}
        residuals.append(residual)
    numerator = float(np.einsum("i,i->", residuals[0], residuals[1], optimize=False))
    denominator = math.sqrt(float(np.einsum("i,i->", residuals[0], residuals[0], optimize=False)) * float(np.einsum("i,i->", residuals[1], residuals[1], optimize=False)))
    rho = numerator / denominator
    df = len(x) - 3
    boundary = abs(rho) >= 1 - 1e-12
    p_value = 0.0 if boundary else float(2 * t.sf(abs(rho * math.sqrt(df / (1 - rho * rho))), df))
    return {"status": "ok", "reason": "boundary_rho" if boundary else None, "rho": rho, "df": df, "p_value": p_value, "p_method": "two_sided_student_t_n_minus_3_approximation"}

def point_fit(y, design, names):
    y, design = np.asarray(y, float), np.asarray(design, float)
    rank = int(np.linalg.matrix_rank(design))
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        return {"status": "unavailable", "reason": "nonfinite_or_out_of_range_input", "design_rank": rank}
    if len(set(y)) < 2:
        return {"status": "unavailable", "reason": "constant_outcome", "design_rank": rank}
    if rank < design.shape[1]:
        return {"status": "unavailable", "reason": "rank_deficient_design", "design_rank": rank}
    if len(y) <= design.shape[1]:
        return {"status": "unavailable", "reason": "insufficient_residual_df", "design_rank": rank}
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        try:
            result = sm.GLM(y, design, family=sm.families.Binomial(link=sm.families.links.Logit())).fit(maxiter=200, tol=1e-10, scale=1)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            return {"status": "unavailable", "reason": "fit_failure:" + type(error).__name__, "design_rank": rank}
    captured = [f"{notice.category.__name__}: {notice.message}" for notice in notices]
    if any(issubclass(notice.category, (PerfectSeparationWarning, ConvergenceWarning)) for notice in notices):
        return {"status": "unavailable", "reason": "separation_or_convergence_warning", "design_rank": rank, "warnings": captured}
    if not result.converged or not np.isfinite(result.params).all():
        return {"status": "unavailable", "reason": "nonconverged_or_nonfinite_fit", "design_rank": rank, "warnings": captured}
    return {"status": "ok", "reason": None, "coefficients": [float(x) for x in result.params], "coefficient_names": list(names),
            "iterations": int(result.fit_history.get("iteration", 0)), "converged": bool(result.converged), "warnings": captured,
            "design_rank": rank, "design_columns": int(design.shape[1]), "residual_df": int(len(y) - design.shape[1]),
            "condition_number": float(np.linalg.cond(design)), "condition_review_flag": bool(np.linalg.cond(design) > 1e8)}

def predict_level(design, fit, level_index, level_count):
    changed = np.array(design, float, copy=True)
    changed[:, 1:level_count] = 0.0
    if level_index:
        changed[:, level_index] = 1.0
    return float(np.mean(expit(np.einsum("ij,j->i", changed, np.asarray(fit["coefficients"]), optimize=False))))

def rq1_screen(spec, rows):
    factor, metric = spec["structural_factor"], spec["emotion_metric"]
    levels = spec["ordered_levels"]
    factor_column, metric_column = audit.FACTORS[factor], audit.METRICS[metric]
    selected = select_locked(rows, spec["sample_ids"], spec["sample_id_sha256"], spec["N"])
    y = np.asarray([numeric(row[metric_column]) for row in selected], float)
    logged = np.log1p(np.asarray([numeric(row["Emotion_Comment_Count"]) for row in selected], float))
    mean, sd = float(logged.mean()), float(logged.std(ddof=0))
    if not np.isclose(mean, spec["log1p_comment_mean"], rtol=0, atol=1e-12) or not np.isclose(sd, spec["log1p_comment_population_sd"], rtol=0, atol=1e-12):
        raise ValueError("rq1_comment_standardization_mismatch")
    z = (logged - mean) / sd if sd else np.zeros(len(logged))
    common = [np.ones(len(selected)), *[np.asarray([row[factor_column] == level for row in selected], float) for level in levels[1:]], z]
    base = {"project_id": spec["project_id"], "project_key": spec["project_key"], "source_file": spec["source_file"], "structural_factor": factor,
            "emotion_metric": metric, "N": spec["N"], "sample_id_sha256": spec["sample_id_sha256"], "ordered_levels": levels,
            "log1p_comment_mean": mean, "log1p_comment_population_sd": sd}
    models, means, contrasts = [], [], []
    for variant, columns in (("linear_adjusted", common), ("quadratic_adjusted", [*common, z * z])):
        names = ["intercept", *["factor:" + level for level in levels[1:]], "z_log1p_comment"] + (["z_log1p_comment_squared"] if variant == "quadratic_adjusted" else [])
        design = np.column_stack(columns)
        fit = point_fit(y, design, names)
        model = {**base, "analysis": "RQ1", "model": variant, **fit}
        models.append(model)
        if fit["status"] != "ok":
            for level in levels:
                means.append({**base, "analysis": "RQ1", "model": variant, "level": level, "status": "unavailable", "reason": fit["reason"]})
            for earlier, later in combinations(levels, 2):
                contrasts.append({**base, "analysis": "RQ1", "model": variant, "earlier_level": earlier, "later_level": later, "status": "unavailable", "reason": fit["reason"]})
            continue
        level_values = [predict_level(design, fit, index, len(levels)) for index in range(len(levels))]
        means.extend({**base, "analysis": "RQ1", "model": variant, "level": level, "standardized_mean": value, "status": "ok", "reason": None} for level, value in zip(levels, level_values))
        for earlier, later in combinations(range(len(levels)), 2):
            contrasts.append({**base, "analysis": "RQ1", "model": variant, "earlier_level": levels[earlier], "later_level": levels[later],
                              "difference_later_minus_earlier": level_values[later] - level_values[earlier], "status": "ok", "reason": None})
    return models, means, contrasts

def sensitivity_rows(means, contrasts):
    def join(rows, keys, field):
        grouped = {}
        for row in rows:
            identity = tuple(json.dumps(row[key], sort_keys=True) if isinstance(row[key], (list, dict)) else row[key] for key in keys)
            grouped.setdefault(identity, {"_base": {key: row[key] for key in keys}})[row["model"]] = row
        output = []
        for variants in grouped.values():
            linear, quadratic = variants["linear_adjusted"], variants["quadratic_adjusted"]
            base = variants["_base"]
            if linear["status"] == quadratic["status"] == "ok":
                output.append({**base, "status": "ok", "reason": None, field + "_linear": linear[field], field + "_quadratic": quadratic[field], field + "_linear_minus_quadratic": linear[field] - quadratic[field]})
            else:
                output.append({**base, "status": "unavailable", "reason": "variant_unavailable", field + "_linear": None, field + "_quadratic": None, field + "_linear_minus_quadratic": None})
        return output
    mean_keys = ("project_id", "project_key", "source_file", "structural_factor", "emotion_metric", "N", "sample_id_sha256", "ordered_levels", "log1p_comment_mean", "log1p_comment_population_sd", "analysis", "level")
    contrast_keys = mean_keys[:-1] + ("earlier_level", "later_level")
    return join(means, mean_keys, "standardized_mean"), join(contrasts, contrast_keys, "difference_later_minus_earlier")

def bootstrap_rq2(x, y, c, generator_seed, reps):
    rng = np.random.Generator(np.random.PCG64(generator_seed))
    ordinary, partial, difference = [], [], []
    for _ in range(reps):
        indices = rng.integers(0, len(x), len(x))
        o = spearmanr(x[indices], y[indices])
        p = partial_rank_correlation(x[indices], y[indices], c[indices])
        if np.isfinite(o.statistic) and p["status"] == "ok":
            ordinary.append(float(o.statistic)); partial.append(float(p["rho"])); difference.append(float(p["rho"] - o.statistic))
    if len(partial) < math.ceil(.95 * reps):
        return {"bootstrap_attempted_draws": reps, "bootstrap_valid_draws": len(partial), "bootstrap_status": "unavailable", "ordinary_ci95": [None, None], "partial_ci95": [None, None], "difference_ci95": [None, None]}
    q = lambda values: [float(value) for value in np.quantile(values, [.025, .975], method="linear")]
    return {"bootstrap_attempted_draws": reps, "bootstrap_valid_draws": len(partial), "bootstrap_status": "ok", "ordinary_ci95": q(ordinary), "partial_ci95": q(partial), "difference_ci95": q(difference)}

def rq2_screen(spec, rows, reps):
    feature, metric = spec["change_feature"], spec["emotion_metric"]
    change_column, metric_column = audit.CHANGES[feature], audit.METRICS[metric]
    selected = select_locked(rows, spec["sample_ids"], spec["sample_id_sha256"], spec["N"])
    x = np.asarray([numeric(row[change_column]) for row in selected], float)
    y = np.asarray([numeric(row[metric_column]) for row in selected], float)
    c = np.asarray([numeric(row["Emotion_Comment_Count"]) for row in selected], float)
    ordinary = spearmanr(x, y)
    partial = partial_rank_correlation(x, y, c)
    generator_seed = seed(20260924, "E2B1", "RQ2", int(spec["project_id"]), feature, metric)
    base = {"project_id": spec["project_id"], "project_key": spec["project_key"], "source_file": spec["source_file"], "analysis": "RQ2", "change_feature": feature,
            "emotion_metric": metric, "N": spec["N"], "sample_id_sha256": spec["sample_id_sha256"], "nonzero_change_n": int(sum(x != 0)),
            "rho_spearman_ordinary": None if not np.isfinite(ordinary.statistic) else float(ordinary.statistic), "historical_rho_spearman": None if not np.isfinite(ordinary.statistic) else float(ordinary.statistic),
            "bootstrap_seed": generator_seed}
    if partial["status"] != "ok" or not np.isfinite(ordinary.statistic):
        return {**base, "status": "unavailable", "reason": partial.get("reason", "ordinary_spearman_unavailable"), "rho_partial_comment_count": None,
                "rho_partial_minus_ordinary": None, "p_value": None, "p_method": "unavailable", "df": None,
                "bootstrap_attempted_draws": reps, "bootstrap_valid_draws": 0, "bootstrap_status": "unavailable", "ordinary_ci95": [None, None], "partial_ci95": [None, None], "difference_ci95": [None, None]}
    boot = bootstrap_rq2(x, y, c, generator_seed, reps)
    return {**base, "status": "ok" if boot["bootstrap_status"] == "ok" else "review_required", "reason": None if boot["bootstrap_status"] == "ok" else "bootstrap_insufficient_valid_draws",
            "rho_partial_comment_count": float(partial["rho"]), "rho_partial_minus_ordinary": float(partial["rho"] - ordinary.statistic), "p_value": float(partial["p_value"]),
            "p_method": partial["p_method"], "df": int(partial["df"]), **boot}

def apply_rq2_family(rows):
    if len(rows) != 154:
        raise ValueError("rq2_family_coverage_mismatch")
    values = [1.0 if row["p_value"] is None else row["p_value"] for row in rows]
    bh, by = multipletests(values, method="fdr_bh")[1], multipletests(values, method="fdr_by")[1]
    valid = sum(row["p_value"] is not None for row in rows)
    for row, q_bh, q_by in zip(rows, bh, by):
        row.update(family_id="rq2_partial_all_projects", family_size_planned=154, family_size_valid=valid, correction_primary="fdr_bh", correction_sensitivity="fdr_by",
                   q_value_bh=None if row["p_value"] is None else float(q_bh), q_value_by=None if row["p_value"] is None else float(q_by),
                   bh_q_below_005=None if row["p_value"] is None else bool(q_bh < .05), by_q_below_005=None if row["p_value"] is None else bool(q_by < .05))

def sample_lineage_rows(rq1_specs, rq2_specs):
    """Emit one explicit schema: CSV nulls and JSON nulls must be identical."""
    common = ("analysis", "project_id", "structural_factor", "change_feature", "emotion_metric", "sample_id_sha256", "N")
    rows = []
    for spec in rq1_specs:
        rows.append(dict(zip(common, ("RQ1", spec["project_id"], spec["structural_factor"], None, spec["emotion_metric"], spec["sample_id_sha256"], spec["N"]))))
    for spec in rq2_specs:
        rows.append(dict(zip(common, ("RQ2", spec["project_id"], None, spec["change_feature"], spec["emotion_metric"], spec["sample_id_sha256"], spec["N"]))))
    return rows

def validate(result, reps):
    expected = {"rq1_models": 148, "rq1_level_means": 500, "rq1_contrasts": 648, "rq1_mean_sensitivity": 250, "rq1_contrast_sensitivity": 324, "rq2_associations": 154}
    for name, count in expected.items():
        if len(result[name]) != count:
            raise ValueError("output_coverage_mismatch:" + name)
    for row in result["rq1_models"] + result["rq1_level_means"] + result["rq1_contrasts"]:
        forbidden = {key for key in row if key == "p_value" or key.startswith("q_") or key in {"se", "covariance", "ci", "ci95", "ci95_low", "ci95_high"} or key.startswith("ci_") or key.endswith("_ci")}
        if forbidden:
            raise ValueError("rq1_inference_field_emitted:" + ",".join(sorted(forbidden)))
    rq2 = result["rq2_associations"]
    if len({key_rq2(row) for row in rq2}) != 154:
        raise ValueError("rq2_duplicate_or_missing_key")
    for row in rq2:
        if row["bootstrap_attempted_draws"] != reps:
            raise ValueError("bootstrap_attempt_count_mismatch")
    lineage = result["sample_lineage"]
    lineage_fields = {"analysis", "project_id", "structural_factor", "change_feature", "emotion_metric", "sample_id_sha256", "N"}
    if len(lineage) != 228 or any(set(row) != lineage_fields for row in lineage):
        raise ValueError("sample_lineage_schema_mismatch")
    if sum(row["analysis"] == "RQ1" and row["change_feature"] is None and row["structural_factor"] is not None for row in lineage) != 74:
        raise ValueError("rq1_sample_lineage_null_mismatch")
    if sum(row["analysis"] == "RQ2" and row["structural_factor"] is None and row["change_feature"] is not None for row in lineage) != 154:
        raise ValueError("rq2_sample_lineage_null_mismatch")
    return {"status": "implementation_validated" if all(row["status"] == "ok" for row in rq2) and all(row["status"] == "ok" for row in result["rq1_models"]) else "review_required", "coverage": expected,
            "rq1_unavailable_models": sum(row["status"] != "ok" for row in result["rq1_models"]), "rq2_unavailable_or_review_required": sum(row["status"] != "ok" for row in rq2)}
