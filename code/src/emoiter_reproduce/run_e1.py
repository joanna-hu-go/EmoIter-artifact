"""CLI for standalone E1 from a reconstructed text-free arm CSV."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import e1


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def adapt(row):
    return {"Project_ID": "1", "id": row["analysis_order"], "type": row["issue_type"], "priority": row["priority"],
            "Total_Version_Count": row["total_version_count"], "No. Issue Links": row["issue_link_count"],
            "Emotion_Comment_Count": row["original_archived_comment_count"], "Negative_Proportion": row["negative_proportion"],
            "Stress_Proportion": row["stress_proportion"], "No. Change of Description": row["change_description"],
            "No. Change of Fix Versions": row["change_fix_versions"], "No. Change of Issuetype": row["change_issue_type"],
            "No. Change of Priority": row["change_priority"], "No. Change of Rank": row["change_rank"],
            "No. Change of Sprint": row["change_sprint"], "No. Change of Status": row["change_status"],
            "No. Change of Story Points": row["change_story_points"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_reps <= 0 or (not args.smoke and args.bootstrap_reps != 5000):
        raise SystemExit("production requires exactly 5000 bootstrap attempts")
    if args.output.exists():
        raise SystemExit("fresh_output_required")
    rows = [adapt(row) for row in read_csv(args.input)]
    result = e1.analyze_rows(rows, bootstrap_reps=args.bootstrap_reps, validate_input=True)
    validation = e1.validate_output(result, rows, args.bootstrap_reps)
    args.output.mkdir(parents=True)
    for name, records in result.items():
        (args.output / (name + ".json")).write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {"status": "pass" if not validation["review_required"] else "review_required", "scope": "standalone E1 numerical replay", "validation": validation, "bootstrap_attempts": args.bootstrap_reps}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
