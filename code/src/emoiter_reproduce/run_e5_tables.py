"""E5 runner for inputs built from the release tables.

Numerically identical to ``run_e5`` / ``run_e5_e3b`` (same aggregation, seeds and
replicate counts). The release tables carry no sprint timestamps and no
issue-to-sprint membership for comment-free issues, so the descriptive
sprint-dependence summary (start-date gaps, window overlaps, shared-membership
graph) is reported as unavailable instead of being reconstructed. When an
optional ``diagnostic_projection.json`` is present it is used as before.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import e5
from .run_e5_e3b import LABELS, read_csv, reconstruct_dependence

UNAVAILABLE = {"status": "unavailable",
               "reason": "sprint start dates and full issue-sprint membership are not part of the release tables"}


def build_input(input_dir: Path):
    input_dir = Path(input_dir)
    data = input_dir / "data"
    contract = json.loads((input_dir / "e5_input_contract.json").read_text())
    if contract.get("schema_version") != 1 or contract.get("counts", {}).get("sprints") != 92:
        raise ValueError("invalid_e5_input_contract")
    comments = {r["comment_key"]: r["deva_label"] for r in read_csv(data / "comments_e5.csv")}
    links = read_csv(data / "comment_sprint_links.csv")
    sprints = read_csv(data / "sprints.csv")
    expected = contract["counts"].get("comments")
    if expected not in (10450, 10642) or len(comments) != expected or len(sprints) != 92 or set(comments.values()) - set(LABELS):
        raise ValueError("input_identity_failure")
    links = [r for r in links if r["comment_key"] in comments]
    grouped = {}
    for aggregation, flag in ((e5.PRIMARY_AGGREGATION, "primary_included"), (e5.LEFT_CENSOR_AGGREGATION, "no_left_censor_included")):
        counts = defaultdict(Counter)
        for r in links:
            if r[flag] == "true":
                counts[r["sprint_key"]][comments[r["comment_key"]]] += 1
        rows = []
        for sprint in sprints:
            count = counts[sprint["sprint_key"]]
            denominator = sum(count.values())
            row = {"Aggregation": aggregation, "Sprint ID": sprint["chronology_order"], "Emotion_Comment_Count": str(denominator)}
            for label in LABELS:
                name = "Depression" if label == "Depressed" else label
                row["No. " + name] = str(count[label])
                row[name + "_Proportion"] = None if not denominator else count[label] / denominator
            rows.append(row)
        grouped[aggregation] = rows
    emotions = sum((rows for rows in grouped.values()), [])
    for name in ("legacy_exact", "comment_only_full_history", "comment_only_sprint_window"):
        emotions.extend(dict(row, Aggregation=name) for row in grouped[e5.PRIMARY_AGGREGATION])
    workload = [{"Sprint_ID": r["chronology_order"], "Start_UTC": "2000-01-01T00:00:00", "Cutoff_UTC": "2000-01-01T00:00:00",
                 "Completed_Velocity": r["completed_velocity"], "Completed_Issues": r["completed_issues"]} for r in sprints]
    projection_path = input_dir / "diagnostic_projection.json"
    projection = json.loads(projection_path.read_text()) if projection_path.is_file() else None
    return emotions, workload, projection


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--simulation-reps", type=int, default=2000)
    p.add_argument("--calibration-pilot-reps", type=int, default=300)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("fresh_output_required")
    if not a.smoke and (a.bootstrap_reps, a.simulation_reps, a.calibration_pilot_reps) != (10000, 2000, 300):
        raise SystemExit("production_replicate_counts_required")
    emotions, workload, projection = build_input(a.input_dir)
    result = e5.analyze_e5_v2(emotions, workload, [], a.bootstrap_reps, a.simulation_reps, 20260924, None, a.calibration_pilot_reps)
    if projection is None:
        result["diagnostics"]["dependence"] = dict(UNAVAILABLE)
        gaps = {}
    else:
        result["diagnostics"]["dependence"] = reconstruct_dependence(projection)
        gaps = {r["position"]: r["gap_days_from_previous"] for r in projection["chronology"]}
    result["cohort_diagnostics"] = [{k: v for k, v in r.items() if k not in ("Sprint_ID", "Start_UTC", "Cutoff_UTC")}
                                    | {"start_gap_days_from_previous": gaps.get(r["chronology_position"])}
                                    for r in result["cohort_diagnostics"]]
    result["diagnostics"]["cohort_diagnostics_scope"] = "projected: no timestamps or source identifiers"
    a.output.mkdir(parents=True)
    (a.output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (a.output / "report.json").write_text(json.dumps({"status": "smoke_no_scientific_acceptance" if a.smoke else "implementation_validated",
                                                      "bootstrap_reps": a.bootstrap_reps, "simulation_reps": a.simulation_reps,
                                                      "calibration_pilot_reps": a.calibration_pilot_reps,
                                                      "dependence_diagnostics": "from projection" if projection else "unavailable"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
