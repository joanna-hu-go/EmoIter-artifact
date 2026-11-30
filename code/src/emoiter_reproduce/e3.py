"""Standalone E3 measurement methods."""
from __future__ import annotations
import numpy as np
LABELS=("Neutral","Excited","Stress","Depressed","Relax")
REFERENCES=(*LABELS,"Uncertain","Uninterpretable")
PREDICTIONS=(*LABELS,"Uncertain")
DRAWS=10000
SEED=2026092404
class paired:
 FLAG_COLUMNS=("Multiple_Emotions","Negation","Sarcasm_Irony","Technical_Term_Ambiguity","Code_URL_Dominant","Context_Needed","Very_Short_Fragmentary")
REFERENCE_COLUMNS={"expert":"Expert_Label","b_original":"B_Original_Label","a_original":"A_Original_Label"}
def require(condition, message):
    if not condition:
        raise ValueError(message)

def divide(numerator, denominator):
    a, b = np.broadcast_arrays(numerator, denominator)
    result = np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)
    # All uses are probabilities or bounded performance ratios; constrain only
    # floating-point roundoff (e.g. a coverage of 1 + 2e-16).
    require(np.all(np.isnan(result) | ((result >= -1e-12) & (result <= 1 + 1e-12))),
            "Performance ratio outside [0,1]")
    return np.clip(result, 0, 1)

def metric_values(confusion):
    """Accept (...,5,7) prediction-by-reference counts; retain rejection columns."""
    total = confusion.sum(axis=(-2, -1))
    predicted = confusion.sum(axis=-1)
    reference = confusion.sum(axis=-2)
    tp = np.diagonal(confusion[..., :5], axis1=-2, axis2=-1)
    f1 = divide(2 * tp, predicted + reference[..., :5])
    result = {
        "accuracy": divide(tp.sum(axis=-1), total),
        "macro_f1": np.mean(f1, axis=-1),
        "five_class_coverage": divide(reference[..., :5].sum(axis=-1), total),
        "uncertain_rate": divide(reference[..., 5], total),
        "uninterpretable_rate": divide(reference[..., 6], total),
    }
    for j, label in enumerate(REFERENCES):
        result[f"reference_rate:{label}"] = divide(reference[..., j], total)
    for j, label in enumerate(LABELS):
        result[f"precision:{label}"] = divide(tp[..., j], predicted[..., j])
        result[f"recall:{label}"] = divide(tp[..., j], reference[..., j])
        result[f"f1:{label}"] = f1[..., j]
    return result

def cluster_multiplicities(n_clusters, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    selected = rng.integers(n_clusters, size=(draws, n_clusters))
    counts = np.zeros((draws, n_clusters), dtype=np.int32)
    np.add.at(counts, (np.arange(draws)[:, None], selected), 1)
    return counts

def finite(value):
    return float(value) if np.isfinite(value) else None

def aggregate_clusters(multiplicities, cube):
    # Avoid the macOS BLAS matmul path, which raises spurious FP warnings
    # on this finite, nonnegative workload. Explicit contraction is equivalent.
    result = np.einsum("bi,ijk->bjk", multiplicities, cube, optimize=False)
    require(np.isfinite(result).all() and (result >= 0).all(), "Invalid cluster counts")
    return result

def estimate_record(name, point, draws):
    count = int(np.isfinite(draws).sum())
    bounds = [None, None]
    status = "undefined_point" if not np.isfinite(point) else "undefined_bootstrap_draws"
    if np.isfinite(point) and count == len(draws):
        bounds = np.quantile(draws, [0.025, 0.975], method="linear").tolist()
        status = "available"
    return {"metric": name, "estimate": finite(point), "ci_low": bounds[0], "ci_high": bounds[1],
            "valid_draws": count, "attempted_draws": len(draws), "interval_status": status}

def evaluate(rows, domains, draws=DRAWS):
    clusters = sorted({row["Issue_ID"] for row in rows}, key=int)
    cluster_map = {value: i for i, value in enumerate(clusters)}
    multiplicities = cluster_multiplicities(len(clusters), draws)
    metrics, confusions, supports, flags = [], [], [], []
    for field, domain in domains:
        selected = rows if field == "Overall" else [row for row in rows if row[field] == domain]
        domain_clusters = len({row["Issue_ID"] for row in selected})
        for version, label_column in (("expert", "Expert_Label"), ("b_original", "B_Original_Label")):
            raw = np.zeros((5, 7), dtype=int)
            cube = np.zeros((len(clusters), 5, 7))
            for row in selected:
                p, r = LABELS.index(row["DEVA_Label"]), REFERENCES.index(row[label_column])
                cube[cluster_map[row["Issue_ID"]], p, r] += row["Weight"]
                raw[p, r] += 1
            point_confusion = cube.sum(axis=0)
            boot_confusion = aggregate_clusters(multiplicities, cube)
            context = {"reference": version, "domain_field": field, "domain": domain}
            for p, prediction in enumerate(LABELS):
                for r, label in enumerate(REFERENCES):
                    confusions.append({**context, "prediction": prediction, "label": label,
                                       "sample_n": int(raw[p, r]), "weighted_count": float(point_confusion[p, r]),
                                       "weighted_fraction": finite(divide(point_confusion[p, r], point_confusion.sum()))})
            for r, label in enumerate(REFERENCES):
                support = int(raw[:, r].sum())
                supports.append({**context, "label": label, "sample_n": support,
                                 "domain_n": len(selected), "sampled_issues": domain_clusters,
                                 "support_flag": "low_support" if support < 30 else "adequate_support"})
            for scope in ("strict", "resolved_only"):
                point, boot = point_confusion.copy(), boot_confusion.copy()
                if scope == "resolved_only":
                    point[:, 5:] = 0
                    boot[:, :, 5:] = 0
                point_metrics, bootstrap_metrics = metric_values(point), metric_values(boot)
                for name, value in point_metrics.items():
                    support = None
                    if name.startswith(("recall:", "f1:")):
                        support = int(raw[:, REFERENCES.index(name.split(":")[1])].sum())
                    metrics.append({**context, "scope": scope, **estimate_record(name, value, bootstrap_metrics[name]),
                                    "domain_n": len(selected), "sampled_issues": domain_clusters,
                                    "reference_support_n": support,
                                    "support_flag": "low_support" if support is not None and support < 30 else ""})
        for annotator in ("A", "B"):
            for flag in paired.FLAG_COLUMNS:
                flagged = [row for row in selected if row[f"{annotator}_{flag}"] == "yes"]
                flags.append({"domain_field": field, "domain": domain, "annotator": annotator,
                              "flag": flag, "flagged_n": len(flagged), "domain_n": len(selected),
                              "weighted_rate": finite(divide(sum(row["Weight"] for row in flagged),
                                                             sum(row["Weight"] for row in selected)))})
    return {"metrics": metrics, "confusion": confusions, "support": supports, "flags": flags,
            "sampled_issues": len(clusters)}

def metric_values_b(confusion):
    """Metrics for (..., 6 predictions, 7 references), retaining abstentions."""
    require(confusion.shape[-2:] == (6, 7), "E3-B confusion must be 6x7")
    total = confusion.sum(axis=(-2, -1))
    predicted = confusion.sum(axis=-1)
    reference = confusion.sum(axis=-2)
    true_positive = np.diagonal(confusion[..., :5, :5], axis1=-2, axis2=-1)
    f1 = divide(2 * true_positive, predicted[..., :5] + reference[..., :5])
    result = {"accuracy": divide(true_positive.sum(axis=-1), total),
              "macro_f1": np.mean(f1, axis=-1),
              "prediction_five_class_coverage": divide(predicted[..., :5].sum(axis=-1), total),
              "prediction_uncertain_rate": divide(predicted[..., 5], total),
              "reference_five_class_coverage": divide(reference[..., :5].sum(axis=-1), total),
              "reference_uncertain_rate": divide(reference[..., 5], total),
              "reference_uninterpretable_rate": divide(reference[..., 6], total)}
    for j, label in enumerate(PREDICTIONS):
        result[f"prediction_rate:{label}"] = divide(predicted[..., j], total)
    for j, label in enumerate(REFERENCES):
        result[f"reference_rate:{label}"] = divide(reference[..., j], total)
    for j, label in enumerate(LABELS):
        result[f"precision:{label}"] = divide(true_positive[..., j], predicted[..., j])
        result[f"recall:{label}"] = divide(true_positive[..., j], reference[..., j])
        result[f"f1:{label}"] = f1[..., j]
    return result

def evaluate_b(rows, domains, draws=DRAWS):
    clusters = sorted({row["Issue_ID"] for row in rows}, key=int)
    cluster_index = {value: i for i, value in enumerate(clusters)}
    multiplicities = cluster_multiplicities(len(clusters), draws)
    metrics, confusions, supports = [], [], []
    for field, domain in domains:
        selected = rows if field == "Overall" else [row for row in rows if row[field] == domain]
        domain_clusters = len({row["Issue_ID"] for row in selected})
        for reference_name, reference_column in REFERENCE_COLUMNS.items():
            raw = np.zeros((6, 7), dtype=int)
            cube = np.zeros((len(clusters), 6, 7))
            for row in selected:
                p, r = PREDICTIONS.index(row["E3B_Label"]), REFERENCES.index(row[reference_column])
                raw[p, r] += 1
                cube[cluster_index[row["Issue_ID"]], p, r] += row["Weight"]
            point, bootstrap = cube.sum(axis=0), aggregate_clusters(multiplicities, cube)
            context = {"reference": reference_name, "domain_field": field, "domain": domain}
            for p, prediction in enumerate(PREDICTIONS):
                for r, label in enumerate(REFERENCES):
                    confusions.append({**context, "prediction": prediction, "label": label,
                                       "sample_n": int(raw[p, r]), "weighted_count": float(point[p, r]),
                                       "weighted_fraction": finite(divide(point[p, r], point.sum()))})
            for r, label in enumerate(REFERENCES):
                support = int(raw[:, r].sum())
                supports.append({**context, "label": label, "sample_n": support, "domain_n": len(selected),
                                 "sampled_issues": domain_clusters,
                                 "support_flag": "low_support" if support < 30 else "adequate_support"})
            for scope in ("strict", "both_five_class"):
                scoped_point, scoped_bootstrap = point.copy(), bootstrap.copy()
                if scope == "both_five_class":
                    scoped_point[5, :] = 0; scoped_point[:, 5:] = 0
                    scoped_bootstrap[:, 5, :] = 0; scoped_bootstrap[:, :, 5:] = 0
                point_metrics, bootstrap_metrics = metric_values_b(scoped_point), metric_values_b(scoped_bootstrap)
                for name, value in point_metrics.items():
                    support = None
                    if name.startswith(("recall:", "f1:")):
                        support = int(raw[:, REFERENCES.index(name.split(":", 1)[1])].sum())
                    metrics.append({**context, "scope": scope,
                                    **estimate_record(name, value, bootstrap_metrics[name]),
                                    "domain_n": len(selected), "sampled_issues": domain_clusters,
                                    "reference_support_n": support,
                                    "support_flag": "low_support" if support is not None and support < 30 else ""})
    return {"metrics": metrics, "confusion": confusions, "support": supports, "sampled_issues": len(clusters)}

"""Appended to the portable E3 module; uses its locked metric primitives."""


def evaluate_a_original(rows, draws=DRAWS):
    """Replay the post-results A-reference sensitivity, not a primary analysis."""
    require(draws > 0, "positive_draw_count_required")
    clusters = sorted({row["Issue_ID"] for row in rows}, key=int)
    cluster_map = {value: i for i, value in enumerate(clusters)}
    cube = np.zeros((len(clusters), 5, 7))
    raw = np.zeros((5, 7), dtype=int)
    for row in rows:
        p = LABELS.index(row["DEVA_Label"])
        t = REFERENCES.index(row["A_Original_Label"])
        cube[cluster_map[row["Issue_ID"]], p, t] += row["Weight"]
        raw[p, t] += 1
    point = cube.sum(axis=0)
    boot = aggregate_clusters(cluster_multiplicities(len(clusters), draws), cube)
    metrics = []
    for scope in ("strict", "resolved_only"):
        p, b = point.copy(), boot.copy()
        if scope == "resolved_only":
            p[:, 5:] = 0
            b[:, :, 5:] = 0
        values, samples = metric_values(p), metric_values(b)
        for name, value in values.items():
            metrics.append({"reference": "a_original", "scope": scope,
                            **estimate_record(name, value, samples[name])})
    confusion = [
        {"prediction": p, "reference": t, "sample_n": int(raw[i, j]),
         "weighted_count": float(point[i, j])}
        for i, p in enumerate(LABELS) for j, t in enumerate(REFERENCES)
    ]
    return {"metrics": metrics, "confusion": confusion}
