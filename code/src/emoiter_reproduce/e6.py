"""Standalone E6 numerical methods."""
from __future__ import annotations
import math,warnings
from collections import Counter
import numpy as np
import scipy
import statsmodels,statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning,PerfectSeparationWarning
PRIMARY_AGGREGATION="comment_only_active_membership"
LEFT_CENSOR_AGGREGATION="comment_only_active_membership_no_left_censor"
EXPECTED_AGGREGATIONS={"legacy_exact","comment_only_full_history","comment_only_sprint_window",PRIMARY_AGGREGATION,LEFT_CENSOR_AGGREGATION}
OUTCOMES=(("primary","Completed_Velocity"),("secondary","Completed_Issues"))
METRICS=(("Stress","Stress_Proportion"),("Relax","Relax_Proportion"))
CONTROL_COLUMNS=("Initial_Velocity","log1p_Duration_Days","Scope_Change_Velocity")
EMOTION_COLUMNS=("Stress_Proportion","Relax_Proportion")
PARTS=("occurrence","positive_magnitude")
METHODS=(("iid",None),("moving_block_2",2),("moving_block_4",4),("moving_block_6",6),("moving_block_8",8))
ATTEMPT_FACTOR=20
def _to_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() == "NULL" or text.lower() == "nan":
        return None
    return float(text)

def _to_int(value: object) -> int | None:
    number = _to_float(value)
    if number is None:
        return None
    if not number.is_integer():
        raise ValueError(f"Expected integer value, got {value!r}")
    return int(number)

def _validate_emotion_rows(emotion_rows: list[dict[str, str]], workload_rows: list[dict[str, str]]) -> None:
    aggregation_counts = Counter(row.get("Aggregation") for row in emotion_rows)
    if set(aggregation_counts) != EXPECTED_AGGREGATIONS:
        raise ValueError("Emotion candidates do not contain exactly the E0 aggregations")
    workload_ids = [row.get("Sprint_ID", "") for row in workload_rows]
    if len(workload_ids) != 92 or len(set(workload_ids)) != 92:
        raise ValueError("Workload must contain exactly 92 unique E0 sprints")
    expected_ids = set(workload_ids)
    for aggregation in EXPECTED_AGGREGATIONS:
        rows = [row for row in emotion_rows if row.get("Aggregation") == aggregation]
        ids = [row.get("Sprint ID", "") for row in rows]
        if len(ids) != 92 or set(ids) != expected_ids or len(set(ids)) != 92:
            raise ValueError(f"Aggregation {aggregation} does not contain one row per E0 sprint")
        for row in rows:
            denominator = _to_int(row.get("Emotion_Comment_Count"))
            if denominator is None or denominator < 0:
                raise ValueError("Emotion denominator must be a nonnegative integer")
            counts = [_to_int(row.get(f"No. {name}")) for name in
                      ("Neutral", "Excited", "Stress", "Depression", "Relax")]
            if any(value is None or value < 0 for value in counts) or sum(counts) != denominator:
                raise ValueError("Emotion counts must be nonnegative and sum to denominator")
            proportions = [_to_float(row.get(f"{name}_Proportion")) for name in
                           ("Neutral", "Excited", "Stress", "Depression", "Relax")]
            if denominator == 0:
                if any(value is not None for value in proportions):
                    raise ValueError("Zero denominator proportions must be null")
            else:
                expected = [count / denominator for count in counts]
                if any(value is None or abs(value - target) > 1e-12
                       for value, target in zip(proportions, expected)):
                    raise ValueError("Emotion proportion does not equal count / denominator")
                if abs(sum(proportions) - 1.0) > 1e-12:
                    raise ValueError("Emotion proportions do not sum to one")
    primary_zero = {
        row["Sprint ID"] for row in emotion_rows
        if row["Aggregation"] == PRIMARY_AGGREGATION and _to_int(row["Emotion_Comment_Count"]) == 0
    }
    left_zero = {
        row["Sprint ID"] for row in emotion_rows
        if row["Aggregation"] == LEFT_CENSOR_AGGREGATION and _to_int(row["Emotion_Comment_Count"]) == 0
    }
    if len(primary_zero) != 10 or primary_zero != left_zero:
        raise ValueError("Primary and no-left-censor zero-denominator masks must match at 10 sprints")

def _analysis_rows(
    emotion_rows: list[dict[str, str]], workload_rows: list[dict[str, str]], aggregation: str,
) -> list[dict]:
    workload_by_id = {row["Sprint_ID"]: row for row in workload_rows}
    rows: list[dict] = []
    for emotion in emotion_rows:
        if emotion["Aggregation"] != aggregation:
            continue
        workload = workload_by_id[emotion["Sprint ID"]]
        row = {
            "Sprint_ID": emotion["Sprint ID"],
            "Start_UTC": workload["Start_UTC"],
            "Cutoff_UTC": workload["Cutoff_UTC"],
            "Emotion_Comment_Count": _to_int(emotion["Emotion_Comment_Count"]),
        }
        for _, metric_column in METRICS:
            row[metric_column] = _to_float(emotion[metric_column])
        for _, outcome_column in OUTCOMES:
            row[outcome_column] = _to_float(workload[outcome_column])
        rows.append(row)
    rows.sort(key=lambda row: (row["Start_UTC"], int(row["Sprint_ID"])))
    if len(rows) != 92 or len({row["Sprint_ID"] for row in rows}) != 92:
        raise ValueError("Analysis chronology must contain exactly 92 sprints")
    return rows

def _sample_full_cohort(
    rows: list[dict], rng: np.random.Generator, block_length: int | None,
) -> list[dict]:
    """Sample the entire chronology without ever wrapping final to first."""
    n_rows = len(rows)
    if block_length is None:
        return [rows[index] for index in rng.integers(0, n_rows, size=n_rows)]
    if block_length < 1 or block_length > n_rows:
        raise ValueError("Block length must be between one and cohort length")
    sampled: list[dict] = []
    starts = n_rows - block_length + 1
    while len(sampled) < n_rows:
        start = int(rng.integers(0, starts))
        sampled.extend(rows[start:start + block_length])
    return sampled[:n_rows]

def _finite(value: float) -> bool:
    return math.isfinite(float(value))

def _primary_rows(emotion_rows: list[dict[str, str]], workload_rows: list[dict[str, str]]) -> tuple[list[dict], dict]:
    """Build the full 92-row chronology, then standardize using the fixed N=82 mask."""
    rows = _analysis_rows(emotion_rows, workload_rows, PRIMARY_AGGREGATION)
    for row in rows:
        source = next(item for item in workload_rows if item["Sprint_ID"] == row["Sprint_ID"])
        row["Initial_Velocity"] = float(source["Initial_Velocity"])
        duration = float(source["Duration_Days"])
        if duration <= 0:
            raise ValueError(f"Nonpositive duration at sprint {row['Sprint_ID']}")
        row["log1p_Duration_Days"] = math.log1p(duration)
        row["Scope_Change_Velocity"] = (
            float(source["Added_Velocity"]) - float(source["Removed_Velocity"])
            + float(source["Net_Story_Point_Change"])
        )
        row["primary_complete"] = bool(
            row["Emotion_Comment_Count"] is not None and row["Emotion_Comment_Count"] > 0
            and all(row[column] is not None for column in EMOTION_COLUMNS)
            and row["Completed_Velocity"] is not None
        )
    complete = [row for row in rows if row["primary_complete"]]
    if len(rows) != 92 or len(complete) != 82:
        raise ValueError("E6 requires the locked 92-row cohort and 82-row primary mask")
    columns = CONTROL_COLUMNS + EMOTION_COLUMNS
    centers_scales = {}
    for column in columns:
        values = np.asarray([row[column] for row in complete], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite E6 predictor: {column}")
        center, scale = float(np.mean(values)), float(np.std(values, ddof=0))
        if scale == 0:
            raise ValueError(f"Constant E6 predictor: {column}")
        centers_scales[column] = {"center": center, "scale": scale}
        for row in rows:
            row["z_" + column] = (
                (row[column] - center) / scale if row["primary_complete"] else None
            )
    return rows, centers_scales

def _design(rows: list[dict], extended: bool) -> tuple[np.ndarray, list[str]]:
    columns = list(CONTROL_COLUMNS) + (list(EMOTION_COLUMNS) if extended else [])
    names = ["const"] + columns
    matrix = np.asarray([[1.0] + [row["z_" + column] for column in columns] for row in rows], dtype=float)
    if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
        raise ValueError("E6 design is rank deficient")
    return matrix, names

def _fit(rows: list[dict], part: str, extended: bool) -> tuple[object, np.ndarray, list[str], list[dict]]:
    if part not in PARTS:
        raise ValueError(f"Unknown E6 part: {part}")
    applicable = rows if part == "occurrence" else [row for row in rows if row["Completed_Velocity"] > 0]
    if part == "positive_magnitude" and len(applicable) < 30:
        raise ValueError("Positive-magnitude subset has fewer than 30 rows")
    x, names = _design(applicable, extended)
    y = np.asarray(
        [float(row["Completed_Velocity"] > 0) if part == "occurrence" else row["Completed_Velocity"] for row in applicable],
        dtype=float,
    )
    if len(np.unique(y)) < 2:
        raise ValueError(f"Constant outcome in E6 {part} draw")
    if part == "occurrence":
        signed_design = x * np.where(y == 1, 1.0, -1.0)[:, None]
        separation = scipy.optimize.linprog(
            np.zeros(x.shape[1]), A_ub=-signed_design, b_ub=-np.ones(len(y)),
            bounds=[(None, None)] * x.shape[1], method="highs",
        )
        if separation.success:
            raise ValueError("E6 logit has perfect separation")
    family = (sm.families.Binomial(link=sm.families.links.Logit()) if part == "occurrence"
              else sm.families.Gamma(link=sm.families.links.Log()))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sm.GLM(y, x, family=family).fit(maxiter=200, tol=1e-10, disp=0)
    warning_rows = [
        {"category": item.category.__name__, "message": str(item.message)} for item in caught
    ]
    if any(issubclass(item.category, (ConvergenceWarning, PerfectSeparationWarning)) for item in caught):
        raise ValueError(f"E6 {part} fit emitted convergence or separation warning")
    if not getattr(result, "converged", False):
        raise ValueError(f"E6 {part} fit did not converge")
    values = [result.llf, result.aic, result.deviance, *result.params]
    if not all(_finite(value) for value in values):
        raise ValueError(f"Non-finite E6 {part} fit")
    if part == "occurrence":
        fitted = np.asarray(result.fittedvalues)
        if (np.all(fitted[y == 1] > 1 - 1e-10) and np.all(fitted[y == 0] < 1e-10)):
            raise ValueError("E6 logit has perfect fitted separation")
    return result, x, names, warning_rows

def occurrence_average_marginal_contrast(result: object, x: np.ndarray, parameter_index: int) -> float:
    """Sample-average probability change from a +1 SD standardized predictor shift."""
    shifted = x.copy()
    shifted[:, parameter_index] += 1.0
    beta = np.asarray(result.params)
    return float(np.mean(result.family.link.inverse(shifted @ beta) - result.family.link.inverse(x @ beta)))

def _influence(result: object) -> dict[str, float | int | None]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            influence = result.get_influence(observed=False)
        cooks = np.asarray(influence.cooks_distance[0])
        hats = np.asarray(influence.hat_matrix_diag)
        return {
            "max_cooks_distance": float(np.max(cooks)),
            "cooks_above_4_over_n": int(np.sum(cooks > 4.0 / len(cooks))),
            "max_leverage": float(np.max(hats)),
        }
    except Exception:
        return {"max_cooks_distance": None, "cooks_above_4_over_n": None, "max_leverage": None}

def _point_analysis(rows: list[dict], parts: tuple[str, ...] = PARTS) -> tuple[list[dict], list[dict], list[dict], dict]:
    complete = [row for row in rows if row["primary_complete"]]
    model_rows, contrast_rows, increment_rows = [], [], []
    diagnostics = {}
    if not parts or any(part not in PARTS for part in parts):
        raise ValueError("E6 point analysis requires one or more known parts")
    for part in parts:
        fits = {}
        for model_name, extended in (("baseline", False), ("extended", True)):
            result, x, names, warnings_rows = _fit(complete, part, extended)
            fits[model_name] = (result, x, names)
            diagnostics[f"{part}_{model_name}"] = {
                "N": len(x), "rank": int(np.linalg.matrix_rank(x)), "condition_number": float(np.linalg.cond(x)),
                "converged": bool(result.converged), "warnings": warnings_rows, **_influence(result),
            }
            for name, coefficient in zip(names, result.params):
                model_rows.append({"part": part, "model": model_name, "parameter": name,
                                   "coefficient": float(coefficient), "N": len(x)})
        baseline, extended = fits["baseline"], fits["extended"]
        base_result, ext_result, ext_x, ext_names = baseline[0], extended[0], extended[1], extended[2]
        increment_rows.append({
            "part": part, "baseline_N": len(baseline[1]), "extended_N": len(ext_x),
            "baseline_log_likelihood": float(base_result.llf), "extended_log_likelihood": float(ext_result.llf),
            "delta_log_likelihood": float(ext_result.llf - base_result.llf),
            "baseline_aic": float(base_result.aic), "extended_aic": float(ext_result.aic),
            "delta_aic": float(ext_result.aic - base_result.aic),
            "baseline_deviance": float(base_result.deviance), "extended_deviance": float(ext_result.deviance),
            "delta_deviance": float(ext_result.deviance - base_result.deviance),
        })
        for emotion in EMOTION_COLUMNS:
            index = ext_names.index(emotion)
            if part == "occurrence":
                estimate = occurrence_average_marginal_contrast(ext_result, ext_x, index)
                kind = "average_probability_change_plus_1_sd"
            else:
                estimate = float(math.exp(ext_result.params[index]))
                kind = "positive_magnitude_ratio_plus_1_sd"
            contrast_rows.append({"part": part, "emotion_metric": emotion.removesuffix("_Proportion"),
                                  "contrast_type": kind, "estimate": estimate, "N": len(ext_x)})
    return model_rows, contrast_rows, increment_rows, diagnostics

def _sample_metrics(rows: list[dict], part: str) -> dict[str, float]:
    _, contrasts, increments, _ = _point_analysis(rows, parts=(part,))
    output = {}
    for item in contrasts:
        if item["part"] == part:
            output[item["emotion_metric"]] = item["estimate"]
    for item in increments:
        if item["part"] == part:
            output["delta_log_likelihood"] = item["delta_log_likelihood"]
            output["delta_aic"] = item["delta_aic"]
            output["delta_deviance"] = item["delta_deviance"]
    if set(output) != {"Stress", "Relax", "delta_log_likelihood", "delta_aic", "delta_deviance"}:
        raise ValueError(f"Incomplete E6 bootstrap metrics for {part}")
    return output

def _percentile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), probability, method="linear"))

def _bootstrap_part(rows: list[dict], part: str, method: str, block_length: int | None,
                    reps: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    attempts = 0
    limit = reps * ATTEMPT_FACTOR
    values: dict[str, list[float]] = {}
    while attempts < limit and (not values or len(next(iter(values.values()))) < reps):
        attempts += 1
        sampled = _sample_full_cohort(rows, rng, block_length)
        complete = [row for row in sampled if row["primary_complete"]]
        try:
            metrics = _sample_metrics(complete, part)
            if not all(_finite(value) for value in metrics.values()):
                raise ValueError("non-finite metric")
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not values:
            values = {name: [] for name in metrics}
        for name, value in metrics.items():
            values[name].append(value)
    valid = len(next(iter(values.values()))) if values else 0
    status = "available" if valid == reps and valid / attempts >= 0.95 else "unavailable_fit_stability"
    rows_out = []
    for name, samples in values.items():
        rows_out.append({
            "part": part, "method": method, "block_length": block_length, "seed": seed,
            "metric": name, "ci95_low": _percentile(samples, .025) if samples else None,
            "ci95_high": _percentile(samples, .975) if samples else None,
            "valid_replicates": valid, "attempts": attempts, "attempt_limit": limit,
            "valid_attempt_fraction": valid / attempts if attempts else 0.0,
            "status": status,
            "interpretation": "working resampling sensitivity; not dependence-robust coverage",
        })
    if not rows_out:
        rows_out.append({"part": part, "method": method, "block_length": block_length, "seed": seed,
                         "metric": "unavailable", "ci95_low": None, "ci95_high": None,
                         "valid_replicates": 0, "attempts": attempts, "attempt_limit": limit,
                         "valid_attempt_fraction": 0.0, "status": status,
                         "interpretation": "working resampling sensitivity; not dependence-robust coverage"})
    return rows_out

def analyze_e6(rows: list[dict], centers_scales: dict, bootstrap_reps: int, seed: int) -> dict:
    complete = [row for row in rows if row["primary_complete"]]
    coefficients, contrasts, increments, diagnostics = _point_analysis(complete)
    bootstrap = []
    for part_index, part in enumerate(PARTS):
        for method_index, (method, length) in enumerate(METHODS):
            bootstrap.extend(_bootstrap_part(rows, part, method, length, bootstrap_reps,
                                             seed + part_index * 100_000 + method_index * 1_000))
    return {
        "scope": "E6 RQ3 two-part multivariable descriptive diagnostic",
        "protocol": "internal/E6_RQ3_MULTIVARIABLE_DIAGNOSTIC_PROTOCOL.md",
        "diagnostics": {
            "cohort_sprints": len(rows), "primary_N": len(complete),
            "positive_velocity_N": sum(row["Completed_Velocity"] > 0 for row in complete),
            "zero_velocity_N": sum(row["Completed_Velocity"] == 0 for row in complete),
            "predictor_centers_scales": centers_scales, "point_models": diagnostics,
            "bootstrap_reps": bootstrap_reps, "seed": seed,
            "statsmodels_version": statsmodels.__version__, "scipy_version": scipy.__version__,
        },
        "cohort_diagnostics": [
            {
                "chronology_index": index, "Sprint_ID": row["Sprint_ID"],
                "Sprint_Start": row["Start_UTC"], "Sprint_Cutoff": row["Cutoff_UTC"],
                "primary_complete": row["primary_complete"], "Completed_Velocity": row["Completed_Velocity"],
                **{column: row[column] for column in CONTROL_COLUMNS + EMOTION_COLUMNS},
                **{"z_" + column: row["z_" + column] for column in CONTROL_COLUMNS + EMOTION_COLUMNS},
            }
            for index, row in enumerate(rows, start=1)
        ],
        "model_coefficients": coefficients, "contrasts": contrasts,
        "model_increments": increments, "bootstrap_sensitivity": bootstrap,
    }
