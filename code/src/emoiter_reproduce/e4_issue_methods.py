"""Numerical methods shared by E1 v2 issue-level robustness analyses."""
from __future__ import annotations

import math
import warnings

import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2, kruskal, norm, rankdata, t
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning, ConvergenceWarning


def linear_predictor(design, coefficients):
    """Stable local matrix-vector contraction; avoids local Accelerate warnings."""
    return np.einsum("ij,j->i", np.asarray(design, float), np.asarray(coefficients, float), optimize=False)


def unavailable(reason, **extra):
    return {"status": "unavailable", "reason": reason, **extra}


def kruskal_omnibus(groups):
    groups = [list(group) for group in groups]
    if len(groups) < 2 or any(len(group) == 0 for group in groups):
        return unavailable("missing_or_empty_group")
    values = [value for group in groups for value in group]
    if not np.isfinite(values).all():
        return unavailable("nonfinite_input")
    if len(set(values)) < 2:
        return unavailable("constant_outcome")
    result = kruskal(*groups)
    return {"status": "ok", "reason": None, "H": float(result.statistic), "df": len(groups) - 1, "p_value": float(result.pvalue), "p_method": "scipy_chi_square_tie_corrected"}


def _rank_residual(values, control):
    ranks, controls = rankdata(values, method="average"), rankdata(control, method="average")
    if len(set(ranks)) < 2:
        return None, "constant_input_rank"
    design = np.column_stack((np.ones(len(controls)), controls))
    if np.linalg.matrix_rank(design) < 2:
        return None, "constant_comment_rank"
    residual = ranks - linear_predictor(design, np.linalg.lstsq(design, ranks, rcond=None)[0])
    original_ss = float(np.sum((ranks - ranks.mean()) ** 2))
    if original_ss == 0 or float(residual @ residual) <= 1e-12 * original_ss:
        return None, "degenerate_rank_residual"
    return residual, None


def partial_rank_correlation(x, y, control):
    if not (len(x) == len(y) == len(control)) or len(x) < 4:
        return unavailable("insufficient_rows")
    arrays = [np.asarray(values, float) for values in (x, y, control)]
    if not all(np.isfinite(values).all() for values in arrays):
        return unavailable("nonfinite_input")
    x_residual, reason = _rank_residual(arrays[0], arrays[2])
    if reason:
        return unavailable(reason)
    y_residual, reason = _rank_residual(arrays[1], arrays[2])
    if reason:
        return unavailable(reason)
    rho = float((x_residual @ y_residual) / math.sqrt(float(x_residual @ x_residual) * float(y_residual @ y_residual)))
    df = len(x) - 3
    if df <= 0:
        return unavailable("insufficient_residual_df")
    boundary = abs(rho) >= 1 - 1e-12
    p_value = 0.0 if boundary else float(2 * t.sf(abs(rho * math.sqrt(df / (1 - rho * rho))), df))
    return {"status": "ok", "reason": "boundary_rho" if boundary else None, "rho": rho, "df": df, "p_value": p_value, "p_method": "two_sided_student_t_n_minus_3_approximation"}


def fit_fractional_logit(y, design, names):
    y, design = np.asarray(y, float), np.asarray(design, float)
    if not np.isfinite(y).all() or not np.isfinite(design).all() or np.any((y < 0) | (y > 1)):
        return unavailable("nonfinite_or_out_of_range_input")
    if len(set(y)) < 2:
        return unavailable("constant_outcome")
    rank = int(np.linalg.matrix_rank(design))
    if len(y) <= design.shape[1]:
        return unavailable('insufficient_residual_df', design_rank=rank)
    if rank < design.shape[1]:
        return unavailable("rank_deficient_design", design_rank=rank)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        try:
            result = sm.GLM(y, design, family=sm.families.Binomial(link=sm.families.links.Logit())).fit(maxiter=200, tol=1e-10, scale=1, cov_type="HC0", use_t=False)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, PerfectSeparationError) as error:
            return unavailable(f"fit_failure:{type(error).__name__}")
    captured = [f"{notice.category.__name__}: {notice.message}" for notice in notices]
    if any(issubclass(notice.category, (PerfectSeparationWarning, ConvergenceWarning)) for notice in notices):
        return unavailable('separation_or_convergence_warning', warnings=captured)
    covariance = np.asarray(result.cov_params(), float)
    if not result.converged or not np.isfinite(result.params).all() or not np.isfinite(covariance).all():
        return unavailable("nonconverged_or_nonfinite_fit", warnings=captured)
    if np.linalg.matrix_rank(covariance) < covariance.shape[0] or np.any(np.linalg.eigvalsh(covariance) <= 0):
        return unavailable("nonpositive_definite_covariance", warnings=captured)
    condition_number = float(np.linalg.cond(design))
    return {"status": "ok", "reason": None, "params": np.asarray(result.params, float), "covariance": covariance, "names": list(names), "iterations": int(result.fit_history.get("iteration", 0)), "converged": bool(result.converged), "warnings": captured, "condition_number": condition_number, "condition_review_flag": condition_number > 1e8, "design_rank": rank}


def replace_factor_level(design, level_index, level_count):
    changed = np.array(design, float, copy=True)
    changed[:, 1:level_count] = 0.0
    if level_index:
        changed[:, level_index] = 1.0
    return changed


def standardized_mean(fitted, design, level_index, level_count):
    changed = replace_factor_level(design, level_index, level_count)
    mu = expit(linear_predictor(changed, fitted["params"]))
    gradient = np.mean((mu * (1 - mu))[:, None] * changed, axis=0)
    variance = float(gradient @ fitted["covariance"] @ gradient)
    if not np.isfinite(variance) or variance < 0:
        return unavailable("invalid_delta_variance")
    se, mean = math.sqrt(variance), float(mu.mean())
    return {"status": "ok", "reason": None, "mean": mean, "se": se, "ci95_low": mean - norm.ppf(.975) * se, "ci95_high": mean + norm.ppf(.975) * se, "ci_outside_parameter_range": bool(mean - norm.ppf(.975)*se < 0 or mean + norm.ppf(.975)*se > 1), "ci_method": "pointwise_normal_delta", "p_method": "not_tested_descriptive_mean"}


def standardized_contrast(fitted, design, earlier_index, later_index, level_count):
    earlier, later = replace_factor_level(design, earlier_index, level_count), replace_factor_level(design, later_index, level_count)
    mu_earlier, mu_later = expit(linear_predictor(earlier, fitted["params"])), expit(linear_predictor(later, fitted["params"]))
    gradient = np.mean((mu_later * (1 - mu_later))[:, None] * later - (mu_earlier * (1 - mu_earlier))[:, None] * earlier, axis=0)
    variance = float(gradient @ fitted["covariance"] @ gradient)
    if not np.isfinite(variance) or variance < 0:
        return unavailable("invalid_delta_variance")
    difference, se = float(np.mean(mu_later - mu_earlier)), math.sqrt(variance)
    if se == 0:
        return unavailable('zero_contrast_standard_error')
    p_value = float(2 * norm.sf(abs(difference / se)))
    return {"status": "ok", "reason": None, "difference_later_minus_earlier": difference, "se": se, "ci95_low": difference - norm.ppf(.975) * se, "ci95_high": difference + norm.ppf(.975) * se, "ci_outside_parameter_range": bool(difference - norm.ppf(.975)*se < -1 or difference + norm.ppf(.975)*se > 1), "p_value": p_value, "p_method": "two_sided_normal_delta", "ci_method": "pointwise_normal_delta"}


def wald_omnibus(fitted, factor_df):
    if fitted["status"] != "ok":
        return unavailable(fitted["reason"])
    coefficients, covariance = fitted["params"][1:1 + factor_df], fitted["covariance"][1:1 + factor_df, 1:1 + factor_df]
    if np.linalg.matrix_rank(covariance) < factor_df:
        return unavailable("singular_factor_covariance")
    statistic = float(coefficients @ np.linalg.solve(covariance, coefficients))
    return {"status": "ok", "reason": None, "wald_chi2": statistic, "df": factor_df, "p_value": float(chi2.sf(statistic, factor_df)), "p_method": "wald_chi_square_hc0"}
