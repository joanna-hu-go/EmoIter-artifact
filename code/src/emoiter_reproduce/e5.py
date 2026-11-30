"""Standalone E5 numerical methods."""
from __future__ import annotations
import math
from collections import Counter
from datetime import datetime
import numpy as np
import scipy
from scipy.special import stdtr
from scipy.stats import norm, rankdata, spearmanr
PRIMARY_AGGREGATION="comment_only_active_membership"
LEFT_CENSOR_AGGREGATION="comment_only_active_membership_no_left_censor"
AGGREGATIONS=(PRIMARY_AGGREGATION,LEFT_CENSOR_AGGREGATION)
EXPECTED_AGGREGATIONS={"legacy_exact","comment_only_full_history","comment_only_sprint_window",PRIMARY_AGGREGATION,LEFT_CENSOR_AGGREGATION}
OUTCOMES=(("primary","Completed_Velocity"),("secondary","Completed_Issues"))
METRICS=(("Stress","Stress_Proportion"),("Relax","Relax_Proportion"))
INTERVAL_METHODS=(("iid",None),("moving_block_2",2),("moving_block_4",4),("moving_block_6",6),("moving_block_8",8))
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

def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini--Hochberg adjustment for a complete, finite family."""
    if not p_values or any(not math.isfinite(value) for value in p_values):
        raise ValueError("BH family must contain finite p-values")
    ordered = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * len(p_values)
    running = 1.0
    for reverse_index, (original_index, p_value) in enumerate(reversed(ordered), start=1):
        rank = len(ordered) - reverse_index + 1
        running = min(running, p_value * len(ordered) / rank)
        adjusted[original_index] = min(1.0, running)
    return adjusted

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

def _family_point_estimates(rows: list[dict], aggregation: str, family: str, outcome: str) -> list[dict]:
    estimates = []
    for metric, metric_col in METRICS:
        rho, p_value = _point_rho_p(rows, metric_col, outcome)
        estimates.append({
            "aggregation": aggregation,
            "family": family,
            "emotion_metric": metric,
            "outcome": outcome,
            "N": len(_complete_rows(rows, metric_col, outcome)),
            "rho": rho,
            "p_raw_scipy_asymptotic": p_value,
        })
    q_values = bh_adjust([row["p_raw_scipy_asymptotic"] for row in estimates])
    for row, q_value in zip(estimates, q_values):
        row["q_bh"] = q_value
        row["family_size"] = len(estimates)
        row["p_q_interpretation"] = "model-based bookkeeping; not dependence-robust inference"
    return estimates

def _interval_rows(
    rows: list[dict], aggregation: str, family: str, outcome: str,
    reps: int, seed: int,
) -> list[dict]:
    results = []
    for metric_index, (metric, metric_col) in enumerate(METRICS):
        for method_index, (method, block_length) in enumerate(INTERVAL_METHODS):
            interval_seed = seed + metric_index * 1000 + method_index * 100
            interval = bootstrap_interval(
                rows, metric_col, outcome, reps, interval_seed, block_length,
            )
            results.append({
                "aggregation": aggregation,
                "family": family,
                "emotion_metric": metric,
                "outcome": outcome,
                "method": method,
                "block_length": block_length,
                "seed": interval_seed,
                "cohort_rows_sampled": len(rows),
                "complete_rows_observed": len(_complete_rows(rows, metric_col, outcome)),
                "interval_interpretation": "working resampling sensitivity; not validated dependence-aware 95% coverage",
                **interval,
            })
    return results

def _cohort_diagnostics_rows(all_rows: dict[str, list[dict]]) -> list[dict]:
    """Persist chronology, gaps and each declared complete-case mask."""
    primary = all_rows[PRIMARY_AGGREGATION]
    sensitivity_by_id = {
        row["Sprint_ID"]: row for row in all_rows[LEFT_CENSOR_AGGREGATION]
    }
    previous_start = None
    diagnostics = []
    for position, row in enumerate(primary, start=1):
        current_start = datetime.fromisoformat(row["Start_UTC"])
        sensitivity = sensitivity_by_id[row["Sprint_ID"]]
        output = {
            "chronology_position": position,
            "Sprint_ID": row["Sprint_ID"],
            "Start_UTC": row["Start_UTC"],
            "Cutoff_UTC": row["Cutoff_UTC"],
            "start_gap_days_from_previous": None if previous_start is None else (current_start - previous_start).days,
        }
        for aggregation, source in ((PRIMARY_AGGREGATION, row), (LEFT_CENSOR_AGGREGATION, sensitivity)):
            output[f"{aggregation}_emotion_comment_count"] = source["Emotion_Comment_Count"]
            for _, metric_col in METRICS:
                for _, outcome_col in OUTCOMES:
                    output[f"complete_{aggregation}_{metric_col}_{outcome_col}"] = bool(
                        source["Emotion_Comment_Count"] is not None
                        and source["Emotion_Comment_Count"] > 0
                        and source[metric_col] is not None
                        and source[outcome_col] is not None
                    )
        diagnostics.append(output)
        previous_start = current_start
    return diagnostics

def _normal_rank_scores(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(values, method="average")
    return norm.ppf((ranks - 0.5) / len(values))

def _reordered_outcome(latent: np.ndarray, observed_outcome: np.ndarray) -> np.ndarray:
    """Assign sorted observed values by latent order, preserving exact marginal/ties."""
    outcome = np.empty(len(latent), dtype=float)
    outcome[np.argsort(latent, kind="mergesort")] = np.sort(observed_outcome)
    return outcome

def _mean_achieved_rho(
    x_score: np.ndarray, observed_outcome: np.ndarray, latent_coefficient: float,
    noises: np.ndarray,
) -> np.ndarray:
    scale = math.sqrt(max(0.0, 1.0 - latent_coefficient * latent_coefficient))
    latent = latent_coefficient * x_score[None, :] + scale * noises
    return _rho_from_latent(x_score, observed_outcome, latent)

def _rho_from_latent(
    predictor: np.ndarray, observed_outcome: np.ndarray, latent: np.ndarray,
) -> np.ndarray:
    """Vectorized tied-rank Spearman rho after outcome-marginal reordering."""
    if latent.ndim == 1:
        latent = latent[None, :]
    predictor_ranks = rankdata(predictor, method="average")
    predictor_centered = predictor_ranks - predictor_ranks.mean()
    outcome_ranks_sorted = rankdata(np.sort(observed_outcome), method="average")
    outcome_centered_sorted = outcome_ranks_sorted - outcome_ranks_sorted.mean()
    orders = np.argsort(latent, axis=1, kind="stable")
    # ``orders`` maps sorted positions to original positions; its inverse maps
    # original positions back to the tied rank to assign. Avoid an uninitialised
    # advanced-indexing destination so warnings-as-errors remains meaningful.
    outcome_centered = outcome_centered_sorted[np.argsort(orders, axis=1)]
    denominator = math.sqrt(float(np.dot(predictor_centered, predictor_centered)) *
                            float(np.dot(outcome_centered_sorted, outcome_centered_sorted)))
    # Elementwise reduction avoids a platform BLAS warning that can be emitted
    # for otherwise finite small matrix products under warnings-as-errors.
    return np.sum(outcome_centered * predictor_centered[None, :], axis=1) / denominator

def _spearman_p_values(rhos: np.ndarray, n: int) -> np.ndarray:
    """SciPy's asymptotic t-reference calculation, vectorized for simulation."""
    dof = n - 2
    clipped = np.clip(rhos, -0.999999999999, 0.999999999999)
    t_stat = clipped * np.sqrt(dof / ((clipped + 1.0) * (1.0 - clipped)))
    return 2.0 * stdtr(dof, -np.abs(t_stat))

def calibrate_latent_coefficient(
    x_values: np.ndarray, observed_outcome: np.ndarray, target_rho: float,
    seed: int, pilot_reps: int = 300, tolerance: float = 0.015,
) -> dict[str, float | bool]:
    """Calibrate latent correlation to mean achieved Spearman rho with tied outcome."""
    if not -0.95 <= target_rho <= 0.95:
        raise ValueError("Target rho is outside supported calibration range")
    rng = np.random.default_rng(seed)
    noises = rng.standard_normal((pilot_reps, len(x_values)))
    x_score = _normal_rank_scores(x_values)
    low, high = -0.999, 0.999
    for _ in range(22):
        middle = (low + high) / 2.0
        mean = float(np.mean(_mean_achieved_rho(x_score, observed_outcome, middle, noises)))
        if mean < target_rho:
            low = middle
        else:
            high = middle
    coefficient = (low + high) / 2.0
    achieved = _mean_achieved_rho(x_score, observed_outcome, coefficient, noises)
    mean = float(np.mean(achieved))
    return {
        "latent_coefficient": coefficient,
        "pilot_achieved_rho_mean": mean,
        "pilot_achieved_rho_sd": float(np.std(achieved, ddof=1)),
        "pilot_achieved_rho_p025": float(np.quantile(achieved, 0.025)),
        "pilot_achieved_rho_p975": float(np.quantile(achieved, 0.975)),
        "calibration_error": mean - target_rho,
        "calibration_tolerance": tolerance,
        "calibration_pass": abs(mean - target_rho) <= tolerance,
    }

def _simulate_directional_power(
    x_values: np.ndarray, other_x_values: np.ndarray, observed_outcome: np.ndarray,
    target_rho: float, reps: int, alpha: float, seed: int, calibration_pilot_reps: int,
) -> dict[str, object]:
    calibration = calibrate_latent_coefficient(
        x_values, observed_outcome, target_rho, seed + 1, pilot_reps=calibration_pilot_reps,
    )
    coefficient = float(calibration["latent_coefficient"])
    x_score = _normal_rank_scores(x_values)
    rng = np.random.default_rng(seed + 2)
    scale = math.sqrt(max(0.0, 1.0 - coefficient * coefficient))
    latent = coefficient * x_score[None, :] + scale * rng.standard_normal((reps, len(x_score)))
    achieved = _rho_from_latent(x_values, observed_outcome, latent)
    other_rhos = _rho_from_latent(other_x_values, observed_outcome, latent)
    target_p = _spearman_p_values(achieved, len(x_values))
    other_p = _spearman_p_values(other_rhos, len(x_values))
    high_p = np.maximum(target_p, other_p)
    target_q = np.where(target_p <= other_p, np.minimum(2.0 * target_p, other_p), high_p)
    detected = int(np.sum(target_q <= alpha))
    achieved_mean = float(np.mean(achieved))
    independent_error = achieved_mean - target_rho
    independent_pass = abs(independent_error) <= float(calibration["calibration_tolerance"])
    return {
        "power": detected / reps,
        "simulation_reps": reps,
        "achieved_rho_mean": achieved_mean,
        "achieved_rho_sd": float(np.std(achieved, ddof=1)),
        "achieved_rho_p025": float(np.quantile(achieved, 0.025)),
        "achieved_rho_p975": float(np.quantile(achieved, 0.975)),
        "independent_calibration_error": independent_error,
        "independent_calibration_pass": independent_pass,
        **calibration,
    }

def detectability_simulation(
    rows: list[dict], reps: int, seed: int, grid: list[float], calibration_pilot_reps: int = 300,
) -> tuple[list[dict], list[dict]]:
    complete_by_metric = {
        metric: _complete_rows(rows, column, "Completed_Velocity")
        for metric, column in METRICS
    }
    common_ids = set.intersection(*({row["Sprint_ID"] for row in values}
                                    for values in complete_by_metric.values()))
    common = [row for row in rows if row["Sprint_ID"] in common_ids]
    if len(common) < 3:
        raise ValueError("Detectability simulation requires at least three common primary rows")
    detailed: list[dict] = []
    summary: list[dict] = []
    for alpha_index, alpha in enumerate((0.05, 0.025)):
        for metric_index, (metric, column) in enumerate(METRICS):
            other_column = METRICS[1 - metric_index][1]
            x_values = np.asarray([row[column] for row in common], dtype=float)
            other_values = np.asarray([row[other_column] for row in common], dtype=float)
            outcome = np.asarray([row["Completed_Velocity"] for row in common], dtype=float)
            first_detectable = None
            for grid_index, target_abs_rho in enumerate(grid):
                powers = []
                for sign_index, sign in enumerate((-1, 1)):
                    result = _simulate_directional_power(
                        x_values, other_values, outcome, sign * target_abs_rho, reps, alpha,
                        seed + alpha_index * 1_000_000 + metric_index * 100_000
                        + grid_index * 1_000 + sign_index * 100,
                        calibration_pilot_reps,
                    )
                    row = {
                        "emotion_metric": metric,
                        "outcome": "Completed_Velocity",
                        "N": len(common),
                        "family_size": 2,
                        "alpha_q_threshold": alpha,
                        "target_abs_rho": target_abs_rho,
                        "target_sign": sign,
                        "simulation_interpretation": "calibrated iid working-model detectability sensitivity; not a general MDE",
                        **result,
                    }
                    detailed.append(row)
                    powers.append(float(result["power"]))
                conservative_power = min(powers)
                if first_detectable is None and conservative_power >= 0.80:
                    first_detectable = target_abs_rho
                summary.append({
                    "emotion_metric": metric,
                    "outcome": "Completed_Velocity",
                    "N": len(common),
                    "family_size": 2,
                    "alpha_q_threshold": alpha,
                    "target_abs_rho": target_abs_rho,
                    "conservative_directional_power": conservative_power,
                    "minimum_detectable_grid_threshold": None,
                    "detectability_status": "pending_calibration_review",
                    "simulation_interpretation": "calibrated iid working-model detectability sensitivity; not a general MDE",
                })
            curve_detail = [
                row for row in detailed
                if row["emotion_metric"] == metric and row["alpha_q_threshold"] == alpha
            ]
            curve_valid = all(
                row["calibration_pass"] and row["independent_calibration_pass"]
                for row in curve_detail
            )
            for row in reversed(summary):
                if row["emotion_metric"] == metric and row["alpha_q_threshold"] == alpha:
                    row["minimum_detectable_grid_threshold"] = first_detectable if curve_valid else None
                    row["detectability_status"] = "available" if curve_valid else "unavailable_calibration"
    return detailed, summary

def analyze_e5_v2(
    emotion_rows: list[dict[str, str]], workload_rows: list[dict[str, str]],
    membership_rows: list[dict[str, str]], bootstrap_reps: int = 10_000,
    simulation_reps: int = 2_000, seed: int = 20_260_924,
    simulation_grid: list[float] | None = None, calibration_pilot_reps: int = 300,
    expected_cohort_ids: set[str] | None = None,
) -> dict[str, object]:
    _validate_emotion_rows(emotion_rows, workload_rows)
    if simulation_grid is None:
        simulation_grid = [round(value / 1000, 3) for value in range(50, 601, 25)]
    result: dict[str, object] = {
        "scope": "E5 v2 RQ3 inferential repair",
        "protocol": "internal/E5_V2_INFERENTIAL_REPAIR_PROTOCOL.md",
        "diagnostics": {
            "bootstrap_reps": bootstrap_reps,
            "simulation_reps": simulation_reps,
            "seed": seed,
            "interval_methods": [name for name, _ in INTERVAL_METHODS],
            "detectability_grid": simulation_grid,
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "p_q_interpretation": "SciPy asymptotic p and two-test BH q are not dependence-robust inference",
        },
        "point_estimates": [],
        "interval_sensitivity": [],
    }
    all_rows = {}
    for aggregation_index, aggregation in enumerate(AGGREGATIONS):
        rows = _analysis_rows(emotion_rows, workload_rows, aggregation)
        if expected_cohort_ids is not None and {row["Sprint_ID"] for row in rows} != expected_cohort_ids:
            raise ValueError("Analysis sprint IDs differ from the locked E0 legacy cohort")
        all_rows[aggregation] = rows
        result["diagnostics"][f"{aggregation}_nonzero_emotion_sprints"] = sum(
            row["Emotion_Comment_Count"] > 0 for row in rows
        )
        for outcome_index, (family, outcome) in enumerate(OUTCOMES):
            result["point_estimates"].extend(
                _family_point_estimates(rows, aggregation, family, outcome)
            )
            result["interval_sensitivity"].extend(
                _interval_rows(
                    rows, aggregation, family, outcome, bootstrap_reps,
                    seed + aggregation_index * 100_000 + outcome_index * 10_000,
                )
            )
    detail, summary = detectability_simulation(
        all_rows[PRIMARY_AGGREGATION], simulation_reps, seed + 10_000_000, simulation_grid,
        calibration_pilot_reps,
    )
    result["detectability_detail"] = detail
    result["detectability_summary"] = summary
    result["cohort_diagnostics"] = _cohort_diagnostics_rows(all_rows)
    result["diagnostics"]["interval_interpretation"] = (
        "Sensitivity only: overlapping windows and membership components preclude a validated "
        "dependence-aware 95% coverage claim."
    )
    return result
