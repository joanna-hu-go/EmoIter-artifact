"""CLI for standalone E2 from text-free restricted inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from . import e2


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, field):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError("invalid_integer:" + field) from None


def group_version(value):
    if value < 0:
        raise ValueError("invalid_version_count")
    return "0" if value == 0 else "1" if value == 1 else "2-3" if value <= 3 else "4+"


def group_links(value):
    if value < 0:
        raise ValueError("invalid_link_count")
    return "0" if value == 0 else "1" if value == 1 else "2-3" if value <= 3 else "4+"


def adapt(issue, seed_by_project):
    count = number(issue["archived_comment_count"], "archived_comment_count")
    stress = number(issue["stress_count"], "stress_count")
    depressed = number(issue["depressed_count"], "depressed_count")
    versions = number(issue["total_version_count"], "total_version_count")
    links = number(issue["issue_link_count"], "issue_link_count")
    if min(count, stress, depressed, versions, links) < 0 or stress + depressed > count:
        raise ValueError("invalid_restricted_counts")
    return {"issue_key": issue["issue_key"], "project_key": issue["project_key"],
            "Project_ID": seed_by_project[issue["project_key"]], "id": issue["analysis_order"],
            "type": issue["issue_type"], "priority": "" if issue["priority"] == "unknown" else issue["priority"],
            "No. Issue Links": issue["issue_link_count"], "Total_Version_Count": issue["total_version_count"],
            "Emotion_Comment_Count": issue["archived_comment_count"],
            "Negative_Proportion": (stress + depressed) / count if count else None,
            "Stress_Proportion": stress / count if count else None,
            "No. Change of Description": issue["change_description"], "No. Change of Fix Versions": issue["change_fix_versions"],
            "No. Change of Issuetype": issue["change_issue_type"], "No. Change of Priority": issue["change_priority"],
            "No. Change of Rank": issue["change_rank"], "No. Change of Sprint": issue["change_sprint"],
            "No. Change of Status": issue["change_status"], "No. Change of Story Points": issue["change_story_points"],
            "Version_Group": group_version(versions), "Link_Group": group_links(links)}


def contract_specs(contract):
    screens = contract.get("screens")
    if contract.get("schema_version") != 1 or contract.get("bootstrap_attempts") != 5000 or not isinstance(screens, list) or len(screens) != 228:
        raise ValueError("invalid_e2_screen_contract")
    rq1, rq2 = [], []
    for raw in screens:
        spec = dict(raw, project_id=raw["analysis_seed_key"], sample_ids=raw["sample_keys_ordered"], sample_id_sha256=raw["ordered_sample_sha256"], source_file="restricted")
        target = rq1 if raw["analysis"] == "RQ1" else rq2 if raw["analysis"] == "RQ2" else None
        if target is None:
            raise ValueError("unknown_analysis")
        target.append(spec)
    if len(rq1) != 74 or len(rq2) != 154:
        raise ValueError("screen_coverage_mismatch")
    return rq1, rq2


def analyze(input_dir, bootstrap_reps):
    input_dir = Path(input_dir)
    projects = read_csv(input_dir / "data/projects.csv")
    issues = read_csv(input_dir / "data/issues.csv")
    contract = json.loads((input_dir / "e2_screen_contract.json").read_text(encoding="utf-8"))
    seed_by_project = {row["project_key"]: number(row["analysis_seed_key"], "analysis_seed_key") for row in projects}
    if len(seed_by_project) != len(projects) or not seed_by_project:
        raise ValueError("project_key_or_seed_duplicate")
    rows = [adapt(row, seed_by_project) for row in issues]
    if len({row["issue_key"] for row in rows}) != len(rows) or any(row["project_key"] not in seed_by_project for row in rows):
        raise ValueError("issue_key_duplicate_or_project_missing")
    rq1_specs, rq2_specs = contract_specs(contract)
    for spec in rq1_specs + rq2_specs:
        if spec["project_key"] not in seed_by_project or seed_by_project[spec["project_key"]] != spec["project_id"]:
            raise ValueError("screen_project_seed_mismatch")
    rq1_models, rq1_means, rq1_contrasts = [], [], []
    for spec in rq1_specs:
        selected = [row for row in rows if row["project_key"] == spec["project_key"]]
        models, means, contrasts = e2.rq1_screen(spec, selected)
        rq1_models += models; rq1_means += means; rq1_contrasts += contrasts
    mean_sensitivity, contrast_sensitivity = e2.sensitivity_rows(rq1_means, rq1_contrasts)
    rq2 = []
    for spec in rq2_specs:
        selected = [row for row in rows if row["project_key"] == spec["project_key"]]
        item = e2.rq2_screen(spec, selected, bootstrap_reps)
        if item["bootstrap_seed"] != spec["bootstrap_seed"]:
            raise ValueError("bootstrap_seed_contract_mismatch")
        rq2.append(item)
    e2.apply_rq2_family(rq2)
    result = {"rq1_models": rq1_models, "rq1_level_means": rq1_means, "rq1_contrasts": rq1_contrasts,
              "rq1_mean_sensitivity": mean_sensitivity, "rq1_contrast_sensitivity": contrast_sensitivity,
              "rq2_associations": rq2, "sample_lineage": e2.sample_lineage_rows(rq1_specs, rq2_specs)}
    return result, e2.validate(result, bootstrap_reps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_reps <= 0 or (not args.smoke and args.bootstrap_reps != 5000):
        raise SystemExit("production requires exactly 5000 bootstrap attempts")
    if args.output.exists():
        raise SystemExit("fresh_output_required")
    result, validation = analyze(args.input_dir, args.bootstrap_reps)
    args.output.mkdir(parents=True)
    for name, records in result.items():
        (args.output / (name + ".json")).write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {"scope": "standalone E2-B1 numerical replay", "run_type": "smoke" if args.smoke else "production", "status": "smoke_no_scientific_acceptance" if args.smoke else validation["status"], "validation": validation, "bootstrap_attempts": args.bootstrap_reps,
              "input_sha256": {name: hashlib.sha256((args.input_dir / name).read_bytes()).hexdigest() for name in ("data/projects.csv", "data/issues.csv", "e2_screen_contract.json")}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
