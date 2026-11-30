"""CLI for standalone E4 from the restricted E4-only input."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from . import e4


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def issue_row(row):
    priority = "" if row["priority"] == "unknown" else row["priority"]
    return {"Project_ID": "34", "Project_Name": "Moodle", "Project_Key": row["project_key"], "Repository": "Moodle", "id": row["e4_order"],
            "type": row["issue_type"], "priority": priority, "No. Issue Links": row["issue_link_count"], "No. Affected Version": row["affected_version_count"],
            "No. Fix Version": row["fix_version_count"], "Total_Version_Count": row["total_version_count"], "No. Change of Description": row["change_description"],
            "No. Change of Fix Versions": row["change_fix_versions"], "No. Change of Issuetype": row["change_issue_type"], "No. Change of Priority": row["change_priority"],
            "No. Change of Rank": row["change_rank"], "No. Change of Sprint": row["change_sprint"], "No. Change of Status": row["change_status"],
            "No. Change of Story Points": row["change_story_points"]}


def comment_row(row):
    return {"Source_Comment_ID": row["comment_key"], "DEVA_Label": row["deva_label"], "Empty_After_Normalization": row["normalized_empty"], "Normalized_Token_Count": row["normalized_token_count"]}


def analyze(input_dir, issue_reps, rq3_reps):
    input_dir = Path(input_dir); data = input_dir / "data"
    contract = json.loads((input_dir / "e4_input_contract.json").read_text())
    if contract.get("schema_version") != 1 or contract.get("counts", {}).get("issues") != 799 or contract.get("counts", {}).get("comments") != 10642 or contract.get("counts", {}).get("sprints") != 92:
        raise ValueError("invalid_e4_input_contract")
    issues_raw, comments_raw = read_csv(data / "issues_moodle.csv"), read_csv(data / "comments_e4.csv")
    links_raw, sprints_raw = read_csv(data / "comment_sprint_links.csv"), read_csv(data / "sprints.csv")
    issues, comments = [issue_row(row) for row in issues_raw], [comment_row(row) for row in comments_raw]
    issue_order = {row["issue_key"]: row["e4_order"] for row in issues_raw}
    issue_links = [{"Source_Comment_ID": row["comment_key"], "TAWOS_Issue_ID": issue_order[row["issue_key"]]} for row in comments_raw]
    sprint_order = {row["sprint_key"]: row["chronology_order"] for row in sprints_raw}
    sprint_links = [{"Source_Comment_ID": row["comment_key"], "Sprint_ID": sprint_order[row["sprint_key"]], "Primary_Included": row["primary_included"]} for row in links_raw]
    workload = [{"Sprint_ID": row["chronology_order"], "Start_UTC": str(row["chronology_order"]).zfill(6), "Cutoff_UTC": str(row["chronology_order"]).zfill(6), "Completed_Velocity": row["completed_velocity"]} for row in sprints_raw]
    issue_sets = {policy: e4.build_issue_rows(issues, comments, issue_links, policy) for policy in e4.POLICIES}
    sprint_sets = {policy: e4.build_sprint_rows(comments, sprint_links, workload, policy) for policy in e4.POLICIES}
    result = e4.run_analysis(issue_sets, sprint_sets, issue_reps, rq3_reps)
    coverage = e4.validate_coverage(result)
    result["issue_aggregates"] = [dict(row, policy=policy) for policy, rows in issue_sets.items() for row in rows]
    result["sprint_aggregates"] = [dict(row, policy=policy) for policy, rows in sprint_sets.items() for row in rows]
    result["sample_flow"] = e4.sample_flow(issue_sets, sprint_sets)
    result["effect_comparisons"] = e4.effect_comparisons(result)
    result["family_ledger"] = e4.family_ledger(result)
    result = {name: e4.normalize_rows(e4.strict(rows)) for name, rows in result.items()}
    return result, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--issue-bootstrap-reps", type=int, default=5000); parser.add_argument("--rq3-bootstrap-reps", type=int, default=10000); parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.issue_bootstrap_reps <= 0 or args.rq3_bootstrap_reps <= 0 or (not args.smoke and (args.issue_bootstrap_reps != 5000 or args.rq3_bootstrap_reps != 10000)):
        raise SystemExit("production requires 5000 issue and 10000 RQ3 bootstrap attempts")
    if args.output.exists(): raise SystemExit("fresh_output_required")
    result, coverage = analyze(args.input_dir, args.issue_bootstrap_reps, args.rq3_bootstrap_reps)
    args.output.mkdir(parents=True)
    for name, rows in result.items():
        (args.output / (name + ".json")).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    report = {"status": "smoke_no_scientific_acceptance" if args.smoke else "implementation_validated", "scope": "standalone E4 replay", "coverage": coverage, "issue_bootstrap_reps": args.issue_bootstrap_reps, "rq3_bootstrap_reps": args.rq3_bootstrap_reps,
              "input_sha256": {str(path.relative_to(args.input_dir)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(args.input_dir.rglob("*.csv"))}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__": main()
