"""Assemble raw module outputs into the aggregate result families.

The families, file names, field allowlist and row order follow the paper's
supplementary result matrices:

* ``matched_comparison.json``        three-arm E1/E5/E6 ledger (Figures 2-4, Table 7)
* ``cross_project_*.json``           ten-project RQ1/RQ2 extension (E2)
* ``construction_*.json``            Moodle cleaning-policy sensitivity (E4)
* ``measurement_*.json``             human-reference correspondence (E3; Tables 5-6)
* ``e5_detectability_*.json``        calibrated working-model detectability grid (E5)

Only aggregate statistics are written. Two kinds of field are not numerical
results and cannot equal the archived values by construction: sample-membership
hashes (``sample_id_sha256``, ``sprint_id_hash``) are computed over the release
surrogate keys rather than source identifiers. Project rows are labelled with the
TAWOS project key from ``projects.csv`` for readability only, after the analysis.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ARMS = ("DEVA_full", "DEVA_matched", "independent_matched")
FIELDS = set('''N H analysis analysis_set aggregation threshold structural_factor
emotion_metric change_feature model earlier_level later_level level level_counts
ordered_levels project_id project_key part parameter contrast_type estimate
coefficient coefficients coefficient_names design_columns design_rank residual_df
status reason converged iterations condition_number condition_review_flag
df excluded_n threshold_sample_n family family_id family_size family_size_planned
family_size_valid correction_method correction_primary correction_sensitivity
p_method p_value q_value q_value_bh q_value_by q_by bh_q_below_005 by_q_below_005
wald_chi2 mean standardized_mean se ci95_low ci95_high ci_method
ci_outside_parameter_range difference_later_minus_earlier
difference_later_minus_earlier_linear difference_later_minus_earlier_quadratic
difference_later_minus_earlier_linear_minus_quadratic standardized_mean_linear
standardized_mean_quadratic standardized_mean_linear_minus_quadratic
log_comment_mean log_comment_sd log1p_comment_mean log1p_comment_population_sd
sample_id_sha256 sprint_id_hash rho rho_spearman rho_spearman_ordinary
rho_partial_comment_count rho_partial_minus_ordinary historical_rho_spearman
p_partial p_spearman p_raw_scipy_asymptotic q_bh p_q_interpretation
partial_ci95 partial_ci95_low partial_ci95_high partial_q_value partial_q_by
partial_status partial_correction_method partial_family_id partial_family_size_planned
partial_family_size_valid ordinary_ci95 spearman_ci95 unadjusted_ci95
unadjusted_ci95_low unadjusted_ci95_high unadjusted_correction_method
unadjusted_family_id unadjusted_family_size_planned unadjusted_family_size_valid
unadjusted_q_value unadjusted_p_method unadjusted_status difference_ci95
difference_partial_minus_unadjusted_ci95_low difference_partial_minus_unadjusted_ci95_high
nonzero_change_n unique_change_values bootstrap_attempted_draws bootstrap_valid_draws
bootstrap_generator bootstrap_seed bootstrap_status seed method metric outcome
attempt_limit attempts valid_replicates valid_attempt_fraction block_length
cohort_rows_sampled complete_rows_observed resampled_complete_n_min
resampled_complete_n_max resampled_complete_n_median resampled_complete_n_p025
resampled_complete_n_p975 interval_interpretation interpretation baseline_N
baseline_aic baseline_deviance baseline_log_likelihood extended_N extended_aic
extended_deviance extended_log_likelihood delta_aic delta_deviance delta_log_likelihood
policy current_N reference_N current_direction reference_direction current_estimate
reference_estimate direction_changed effect_field estimate_difference_current_minus_archived
current_sample_id_sha256 reference_sample_id_sha256 emitted_rows missing_slots
planned_slots valid_slots table p_value_field q_value_field reference scope domain
domain_field domain_n sampled_issues reference_support_n support_flag attempted_draws
valid_draws interval_status ci_low ci_high sample_n label prediction weighted_count
weighted_fraction annotator flag flagged_n weighted_rate achieved_rho_mean
achieved_rho_p025 achieved_rho_p975 achieved_rho_sd alpha_q_threshold
calibration_error calibration_pass calibration_tolerance independent_calibration_error
independent_calibration_pass latent_coefficient pilot_achieved_rho_mean
pilot_achieved_rho_p025 pilot_achieved_rho_p975 pilot_achieved_rho_sd power
simulation_interpretation simulation_reps target_abs_rho target_sign
conservative_directional_power detectability_status
minimum_detectable_grid_threshold'''.split())

# Stable comparison keys of the three-arm ledger (component, table) -> key fields.
LEDGER_KEYS = {
    ("E1_v2", "rq1_models"): ("threshold", "structural_factor", "emotion_metric", "model"),
    ("E1_v2", "rq1_level_means"): ("threshold", "structural_factor", "emotion_metric", "model", "level"),
    ("E1_v2", "rq1_contrasts"): ("threshold", "structural_factor", "emotion_metric", "model", "earlier_level", "later_level"),
    ("E1_v2", "rq1_kruskal"): ("threshold", "structural_factor", "emotion_metric"),
    ("E1_v2", "rq2_associations"): ("threshold", "change_feature", "emotion_metric"),
    ("E1_v2", "change_comment_diagnostics"): ("threshold", "change_feature"),
    ("E5_v2", "point_estimates"): ("aggregation", "family", "emotion_metric", "outcome"),
    ("E5_v2", "interval_sensitivity"): ("aggregation", "family", "emotion_metric", "outcome", "method"),
    ("E5_v2", "cohort_masks"): ("aggregation", "emotion_metric"),
    ("E6_corrected", "model_coefficients"): ("part", "model", "parameter"),
    ("E6_corrected", "contrasts"): ("part", "emotion_metric", "contrast_type"),
    ("E6_corrected", "model_increments"): ("part",),
    ("E6_corrected", "bootstrap_sensitivity"): ("part", "method", "metric"),
}
E5_MASKS = (("comment_only_active_membership", "comment_only_active_membership_no_left_censor"), ("Stress", "Relax"))
CROSS_PROJECT = ("rq1_models", "rq1_level_means", "rq1_contrasts", "rq1_mean_sensitivity",
                 "rq1_contrast_sensitivity", "rq2_associations")
CONSTRUCTION = ("rq1_models", "rq1_level_means", "rq1_contrasts", "rq2_associations",
                "rq3_points", "rq3_intervals", "effect_comparisons", "family_ledger")


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project(row: dict) -> dict:
    return {key: value for key, value in row.items() if key in FIELDS}


def screen_key(row: dict, keys) -> tuple:
    return tuple("" if row.get(k) is None else str(row.get(k)) for k in keys)


def e5_cohort_masks(result: dict) -> list[dict]:
    rows = []
    for aggregation in E5_MASKS[0]:
        for metric in E5_MASKS[1]:
            field = f"complete_{aggregation}_{metric}_Proportion_Completed_Velocity"
            complete = [str(r["chronology_position"]) for r in result["cohort_diagnostics"] if r[field]]
            rows.append({"aggregation": aggregation, "emotion_metric": metric, "N": len(complete),
                         # surrogate lineage hash over sprint chronology positions
                         "sprint_id_hash": hashlib.sha256(("\n".join(complete) + "\n").encode()).hexdigest()})
    return rows


def arm_tables(modules: Path, arm: str) -> dict:
    base = Path(modules) / "e3b" / arm
    tables = {}
    for component, table in LEDGER_KEYS:
        if component == "E1_v2":
            tables[(component, table)] = read(base / "e1" / (table + ".json"))
    e5 = read(base / "e5" / "result.json")
    tables[("E5_v2", "point_estimates")] = e5["point_estimates"]
    tables[("E5_v2", "interval_sensitivity")] = e5["interval_sensitivity"]
    tables[("E5_v2", "cohort_masks")] = e5_cohort_masks(e5)
    e6 = read(base / "e6" / "result.json")
    for table in ("model_coefficients", "contrasts", "model_increments", "bootstrap_sensitivity"):
        tables[("E6_corrected", table)] = e6[table]
    return tables


def matched_comparison(modules: Path) -> list[dict]:
    by_arm = {arm: arm_tables(modules, arm) for arm in ARMS}
    ledger = []
    for (component, table), keys in LEDGER_KEYS.items():
        mapped = {}
        for arm in ARMS:
            rows = by_arm[arm][(component, table)]
            mapped[arm] = {screen_key(row, keys): row for row in rows}
            if len(mapped[arm]) != len(rows):
                raise ValueError(f"duplicate_screen_key:{component}:{table}:{arm}")
        if not set(mapped["DEVA_full"]) == set(mapped["DEVA_matched"]) == set(mapped["independent_matched"]):
            raise ValueError(f"arm_screen_coverage:{component}:{table}")
        for key in sorted(mapped["DEVA_full"]):
            full = mapped["DEVA_full"][key]
            record = {"component": component, "table": table,
                      "screen_id": hashlib.sha256((component + "|" + table + "|" + "|".join(key)).encode()).hexdigest(),
                      "screen_key": {name: full.get(name) for name in keys}}
            record.update({arm: project(mapped[arm][key]) for arm in ARMS})
            ledger.append(record)
    return ledger


def relabel_projects(rows: list[dict], labels: dict[str, str]) -> list[dict]:
    return [dict(row, project_key=labels.get(row.get("project_key"), row.get("project_key"))) for row in rows]


def project_labels(data: Path) -> dict[str, str]:
    import csv
    with (Path(data) / "projects.csv").open(encoding="utf-8", newline="") as stream:
        return {row["project_key"]: row["tawos_project_key"] for row in csv.DictReader(stream)
                if row.get("tawos_project_key")}


def build(data: Path, inputs: Path, modules: Path, results: Path) -> dict:
    out = Path(results)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    def write(name: str, rows) -> None:
        path = out / (name + ".json")
        path.write_text(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        summary[name] = len(rows)

    modules = Path(modules)
    write("matched_comparison", matched_comparison(modules))
    labels = project_labels(data)
    for name in CROSS_PROJECT:
        write("cross_project_" + name, relabel_projects([project(r) for r in read(modules / "e2" / (name + ".json"))], labels))
    for name in CONSTRUCTION:
        write("construction_" + name, [project(r) for r in read(modules / "e4" / (name + ".json"))])
    e3 = read(modules / "e3" / "result.json")
    flags_available = read(Path(inputs) / "inputs_report.json").get("annotator_flags_present", False)
    for method, arm in (("deva", "e3a"), ("independent", "e3b")):
        metrics = e3[arm]["metrics"]
        write(f"measurement_{method}_overall_metrics", [project(r) for r in metrics if r["domain_field"] == "Overall"])
        write(f"measurement_{method}_diagnostic_metrics", [project(r) for r in metrics if r["domain_field"] != "Overall"])
        write(f"measurement_{method}_confusion", [project(r) for r in e3[arm]["confusion"]])
        write(f"measurement_{method}_support", [project(r) for r in e3[arm]["support"]])
    if flags_available:
        write("measurement_deva_flags", [project(r) for r in e3["e3a"]["flags"]])
    write("measurement_deva_a_original_metrics", [project(r) for r in e3["e3a_original"]["metrics"]])
    e5 = read(modules / "e5" / "result.json")
    for name in ("detectability_detail", "detectability_summary"):
        write("e5_" + name, [project(r) for r in e5[name]])
    extra = Path(modules)
    if (extra / "agreement").is_dir() and (extra / "regression").is_dir():
        agreement = read(extra / "agreement" / "binary_agreement_results.json")
        regression = read(extra / "regression" / "regression_results.json")
        write("measurement_seven_class_agreement", [dict(pair="A_vs_B", **agreement["multiclass_reference"]["A_vs_B_seven_category"])])
        write("measurement_binary_agreement", agreement["results"])
        write("sprint_incremental_r2", [dict(arm=arm, model=model, **row) for arm, models in regression["sprint"].items()
                                        for model, row in models.items()])
        write("issue_joint_model", [dict(arm=arm, metric=metric, n=values["n"], **values[metric]) for arm, values in regression["issue"].items()
                                    for metric in ("negative", "stress")])
        raw = Path(results) / "extra"
        raw.mkdir(exist_ok=True)
        for name, payload in (("binary_agreement_results.json", agreement), ("regression_results.json", regression)):
            (raw / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    diagnostics = Path(results) / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    (diagnostics / "e5_sprint_dependence.json").write_text(
        json.dumps(e5["diagnostics"].get("dependence"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    notes = {"measurement_deva_flags": "written" if flags_available else
             "not written: annotator difficulty flags are not part of data/human_reference.csv",
             "e5_sprint_dependence": "diagnostics/e5_sprint_dependence.json",
             "lineage_hash_fields": "sample_id_sha256 and sprint_id_hash are computed over release surrogate keys"}
    (Path(results) / "NOTES.json").write_text(json.dumps(notes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
