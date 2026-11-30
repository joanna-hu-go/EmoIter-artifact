"""Build every module's fixed analysis input from the release tables in ``data/``.

Only the seven CSV files in ``data/`` are read. Columns whose name starts with
``tawos_`` (the TAWOS identifiers kept for joining back to TAWOS) are dropped on
read, so no analysis can depend on them. Row order and the ``analysis_order`` /
``chronology_order`` / ``annotation_order`` columns are kept exactly, because the
bootstrap and simulation procedures index rows by position with fixed seeds.

Module inputs written under ``<output>``:

* ``e2/``   ten-project issue table and the 228-screen E2 contract (RQ1 74, RQ2 154)
* ``e3/``   450-comment human-reference measurement sample
* ``e4/``   Moodle-only cleaning-sensitivity input
* ``e5/``   Moodle sprint input for RQ3 intervals and detectability (archived labels)
* ``e6/``   Moodle sprint input for the two-part RQ3 diagnostic (archived labels)
* ``e3b/<arm>/``  E1, E5 and E6 inputs for DEVA_full, DEVA_matched, independent_matched
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from . import e2 as e2_methods

LABELS = ("Neutral", "Excited", "Stress", "Depressed", "Relax")
ARMS = ("DEVA_full", "DEVA_matched", "independent_matched")
TABLES = ("projects.csv", "issues.csv", "comments_moodle.csv", "comment_sprint_links.csv",
          "sprints.csv", "human_reference.csv", "masks.csv", "issue_sprint_memberships.csv")
IGNORED_PREFIX = "tawos_"

# E2 eligibility rules, frozen before any E2 effect was estimated
# (minimum usable N, minimum issues per retained level, minimum non-zero changes).
E2_MIN_TOTAL_N, E2_MIN_GROUP_N, E2_MIN_NONZERO_CHANGE_N = 100, 20, 20
E2_SEED_NAMESPACE = (20260924, "E2B1", "RQ2")
E2_METRICS = ("Negative valence", "Stress")
E2_FACTORS = (("Issue type", "issue_type"), ("Priority", "priority"),
              ("Version count", "version_group"), ("Issue links", "link_group"))
E2_CHANGES = (("Description", "change_description"), ("Fix version", "change_fix_versions"),
              ("Issue type", "change_issue_type"), ("Priority", "change_priority"),
              ("Rank", "change_rank"), ("Iteration assignment", "change_sprint"),
              ("Status", "change_status"), ("Story points", "change_story_points"))

E1_FIELDS = ("analysis_order", "issue_type", "priority", "total_version_count", "issue_link_count",
             "original_archived_comment_count", "negative_proportion", "stress_proportion",
             "change_description", "change_fix_versions", "change_issue_type", "change_priority",
             "change_rank", "change_sprint", "change_status", "change_story_points")
E3_FLAGS = ("Multiple_Emotions", "Negation", "Sarcasm_Irony", "Technical_Term_Ambiguity",
            "Code_URL_Dominant", "Context_Needed", "Very_Short_Fragmentary")
E3_FIELDS = ("comment_key", "annotation_order", "cluster_order", "stratum_key", "cell_population_n",
             "cell_sample_n", "deva_label", "e3b_label", "e3b_abstention_reason", "a_original_label",
             "b_original_label", "adjudicated_label", "adjudication_action", "raw_length_stratum",
             "token_bin", "thread_bin", "issue_type") + tuple(
                 f"{who}_{flag}" for who in ("a", "b") for flag in E3_FLAGS)
E4_ISSUE_FIELDS = ("issue_key", "project_key", "analysis_order", "e4_order", "issue_type", "priority",
                   "issue_link_count", "affected_version_count", "fix_version_count", "total_version_count",
                   "change_description", "change_fix_versions", "change_issue_type", "change_priority",
                   "change_rank", "change_sprint", "change_status", "change_story_points")
E4_COMMENT_FIELDS = ("comment_key", "issue_key", "analysis_order", "deva_label", "normalized_empty",
                     "normalized_token_count")
SPRINT_FIELDS = ("sprint_key", "chronology_order", "duration_days", "initial_velocity", "added_velocity",
                 "removed_velocity", "net_story_point_change", "completed_velocity", "completed_issues")
E5_SPRINT_FIELDS = ("sprint_key", "chronology_order", "completed_velocity", "completed_issues")
LINK3 = ("comment_key", "sprint_key", "primary_included")
LINK4 = ("comment_key", "sprint_key", "primary_included", "no_left_censor_included")
LABEL_FIELDS = ("comment_key", "deva_label")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_table(data: Path, name: str) -> list[dict[str, str]]:
    """Read one release table and drop the TAWOS join columns."""
    with (Path(data) / name).open(encoding="utf-8", newline="") as stream:
        return [{key: value for key, value in row.items() if not key.startswith(IGNORED_PREFIX)}
                for row in csv.DictReader(stream)]


def write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tables:
    def __init__(self, data: Path):
        self.data = Path(data)
        for name in TABLES:
            require((self.data / name).is_file(), "missing_release_table:" + name)
        self.projects = read_table(data, "projects.csv")
        self.issues = read_table(data, "issues.csv")
        self.comments = read_table(data, "comments_moodle.csv")
        self.links = read_table(data, "comment_sprint_links.csv")
        self.sprints = read_table(data, "sprints.csv")
        self.human = read_table(data, "human_reference.csv")
        self.masks = read_table(data, "masks.csv")
        self.memberships = read_table(data, "issue_sprint_memberships.csv")
        require(len(self.projects) == 10 and len(self.issues) == 18475, "issue_table_count")
        require(len(self.comments) > 0 and len(self.sprints) == 92 and len(self.human) > 0, "moodle_table_count")
        moodle = [row["project_key"] for row in self.projects if row["has_moodle_comment_lineage"] == "true"]
        require(len(moodle) == 1, "moodle_project_lineage")
        self.moodle_project = moodle[0]
        self.moodle_issues = [row for row in self.issues if row["project_key"] == self.moodle_project]
        require(len(self.moodle_issues) == 799, "moodle_issue_count")
        issue_keys = {row["issue_key"] for row in self.moodle_issues}
        comment_keys = {row["comment_key"] for row in self.comments}
        sprint_keys = {row["sprint_key"] for row in self.sprints}
        require({row["issue_key"] for row in self.comments} <= issue_keys, "comment_issue_foreign_key")
        require({row["comment_key"] for row in self.links} <= comment_keys, "link_comment_foreign_key")
        require({row["sprint_key"] for row in self.links} <= sprint_keys, "link_sprint_foreign_key")
        require({row["sprint_key"] for row in self.memberships} <= sprint_keys
                and {row["issue_key"] for row in self.memberships} <= issue_keys, "membership_foreign_key")
        require([int(r["analysis_order"]) for r in self.issues] == list(range(1, 18476)), "issue_order")
        require([int(r["analysis_order"]) for r in self.comments] == list(range(1, len(self.comments) + 1)), "comment_order")
        require([int(r["chronology_order"]) for r in self.sprints] == list(range(1, 93)), "sprint_order")
        require([int(r["annotation_order"]) for r in self.human] == list(range(1, len(self.human) + 1)), "annotation_order")


# --------------------------------------------------------------------- E2
def _group(value: int) -> str:
    require(value >= 0, "negative_count")
    return "0" if value == 0 else "1" if value == 1 else "2-3" if value <= 3 else "4+"


def _category_order(factor: str, levels) -> list[str]:
    if factor in ("Version count", "Issue links"):
        return [level for level in ("0", "1", "2-3", "4+") if level in levels]
    return sorted(levels)


def e2_screen_contract(tables: Tables) -> dict:
    """Re-derive the frozen E2 screen definitions from the issue table.

    The rules are those of the pre-registered eligibility precheck: primary
    sample = issues with at least one archived comment; RQ1 keeps levels with at
    least 20 primary issues and needs >= 2 levels and >= 100 issues; RQ2 needs
    >= 100 issues, predictor variation and >= 20 issues with a non-zero change.
    Samples are ordered by ``analysis_order``.
    """
    by_project = defaultdict(list)
    for row in tables.issues:
        by_project[row["project_key"]].append(row)
    # Original per-project input files were named project_<seed>_<key>.csv and
    # processed in file-name order; '<seed>_' reproduces that order exactly.
    projects = sorted(tables.projects, key=lambda row: "project_" + row["analysis_seed_key"] + "_")
    rq1, rq2 = [], []
    for project in projects:
        seed_key = int(project["analysis_seed_key"])
        primary = []
        for row in by_project[project["project_key"]]:
            if int(row["archived_comment_count"]) <= 0:
                continue
            primary.append(dict(row, priority="" if row["priority"] == "unknown" else row["priority"],
                                version_group=_group(int(row["total_version_count"])),
                                link_group=_group(int(row["issue_link_count"]))))
        for factor, column in E2_FACTORS:
            counts = Counter(row[column] for row in primary if row[column])
            levels = {level for level, n in counts.items() if n >= E2_MIN_GROUP_N}
            usable = [row for row in primary if row[column] in levels]
            if len(levels) < 2 or len(usable) < E2_MIN_TOTAL_N:
                continue
            for metric in E2_METRICS:
                # Proportions are defined for every primary issue (denominator > 0).
                complete = usable
                keys = [row["issue_key"] for row in complete]
                logged = np.log1p(np.asarray([float(row["archived_comment_count"]) for row in complete], float))
                rq1.append({"N": len(complete), "analysis": "RQ1", "analysis_seed_key": seed_key,
                            "emotion_metric": metric, "log1p_comment_mean": float(logged.mean()),
                            "log1p_comment_population_sd": float(logged.std(ddof=0)),
                            "ordered_levels": _category_order(factor, levels),
                            "ordered_sample_sha256": hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest(),
                            "project_key": project["project_key"], "sample_keys_ordered": keys,
                            "structural_factor": factor})
        for feature, column in E2_CHANGES:
            values = [int(row[column]) for row in primary]
            if len(primary) < E2_MIN_TOTAL_N or len(set(values)) < 2 or sum(v != 0 for v in values) < E2_MIN_NONZERO_CHANGE_N:
                continue
            keys = [row["issue_key"] for row in primary]
            for metric in E2_METRICS:
                rq2.append({"N": len(primary), "analysis": "RQ2", "analysis_seed_key": seed_key,
                            "bootstrap_seed": e2_methods.seed(*E2_SEED_NAMESPACE, seed_key, feature, metric),
                            "change_feature": feature, "emotion_metric": metric,
                            "ordered_sample_sha256": hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest(),
                            "project_key": project["project_key"], "sample_keys_ordered": keys})
    require(len(rq1) == 74 and len(rq2) == 154, f"e2_screen_coverage:{len(rq1)}:{len(rq2)}")
    return {"bootstrap_attempts": 5000, "publication_approved": False, "rq1_inference": "descriptive_only",
            "rq2_family_size": 154, "schema_version": 1,
            "scope": "restricted candidate; frozen E2 screen definitions", "screens": rq1 + rq2}


def build_e2(tables: Tables, output: Path) -> None:
    issue_fields = [k for k in tables.issues[0]]
    project_fields = [k for k in tables.projects[0]]
    write_csv(output / "data/projects.csv", project_fields, tables.projects)
    write_csv(output / "data/issues.csv", issue_fields, tables.issues)
    write_json(output / "e2_screen_contract.json", e2_screen_contract(tables))


# --------------------------------------------------------------------- E3
def _token_bin(count: int) -> str:
    return "0-2" if count <= 2 else "3-10" if count <= 10 else "11-30" if count <= 30 else "31+"


def _thread_bin(size: int) -> str:
    return "1-4" if size <= 4 else "5-10" if size <= 10 else "11-25" if size <= 25 else "26+"


def build_e3(tables: Tables, output: Path) -> dict:
    comments = {row["comment_key"]: row for row in tables.comments}
    issues = {row["issue_key"]: row for row in tables.moodle_issues}
    thread = Counter(row["issue_key"] for row in tables.comments)
    flag_columns = [f"{who}_{flag}" for who in ("a", "b") for flag in E3_FLAGS]
    flags_present = all(column in tables.human[0] for column in flag_columns)
    rows = []
    for ref in tables.human:
        comment = comments[ref["comment_key"]]
        independent = comment["independent_label"]
        row = {"comment_key": ref["comment_key"], "annotation_order": ref["annotation_order"],
               "cluster_order": ref["cluster_order"], "stratum_key": ref["stratum_key"],
               "cell_population_n": ref["cell_population_n"], "cell_sample_n": ref["cell_sample_n"],
               "deva_label": comment["deva_label"], "e3b_label": independent,
               # Not used by any metric; recorded only for readability.
               "e3b_abstention_reason": "abstained" if independent == "Uncertain" else "none",
               "a_original_label": ref["a_original_label"], "b_original_label": ref["b_original_label"],
               "adjudicated_label": ref["adjudicated_label"], "adjudication_action": ref["adjudication_action"],
               "raw_length_stratum": comment["raw_length_stratum"],
               "token_bin": _token_bin(int(comment["normalized_token_count"])),
               "thread_bin": _thread_bin(thread[comment["issue_key"]]),
               "issue_type": issues[comment["issue_key"]]["issue_type"]}
        # Annotator difficulty flags feed only the descriptive flag-rate table.
        # When data/ does not carry them they stay empty and that table is
        # reported as not reproducible.
        row.update({column: ref.get(column, "") for column in flag_columns})
        rows.append(row)
    require(len({row["comment_key"] for row in rows}) == len(tables.human), "e3_sample_bijection")
    write_csv(output / "data/e3_measurement_sample.csv", E3_FIELDS, rows)
    write_json(output / "e3_input_contract.json", {
        "counts": {"population_weight_total": len(tables.comments), "sample_comments": len(tables.human),
                   "sampled_issue_clusters": len({row["cluster_order"] for row in rows})},
        "fields": list(E3_FIELDS),
        "limits": ["restricted to E3 measurement evaluation; downstream E1/E5/E6 matched-arm replay is separate"],
        "publication_approved": False, "schema_version": 1, "scope": "restricted E3 measurement input"})
    return {"annotator_flags_present": flags_present}


# --------------------------------------------------------------------- E4
def build_e4(tables: Tables, output: Path) -> None:
    # E4 indexes Moodle issues in the order of the archived Moodle comment
    # export (first comment of each issue). The 15 Moodle issues without any
    # archived comment never enter an E4 model (all analyses require >= 1
    # retained comment); they are appended in analysis_order.
    first = {}
    for row in tables.comments:
        first.setdefault(row["issue_key"], int(row["analysis_order"]))
    issues = sorted(tables.moodle_issues, key=lambda row: (row["issue_key"] not in first,
                                                           first.get(row["issue_key"], 0), int(row["analysis_order"])))
    issues = [dict(row, e4_order=str(i)) for i, row in enumerate(issues, 1)]
    write_csv(output / "data/issues_moodle.csv", E4_ISSUE_FIELDS, issues)
    write_csv(output / "data/comments_e4.csv", E4_COMMENT_FIELDS, tables.comments)
    write_csv(output / "data/comment_sprint_links.csv", LINK3, tables.links)
    write_csv(output / "data/sprints.csv", SPRINT_FIELDS, tables.sprints)
    fields = {"issues_moodle.csv": list(E4_ISSUE_FIELDS), "comments_e4.csv": list(E4_COMMENT_FIELDS),
              "comment_sprint_links.csv": list(LINK3), "sprints.csv": list(SPRINT_FIELDS)}
    write_json(output / "e4_input_contract.json", {
        "counts": {"comments": len(tables.comments), "issues": len(issues),
                   "primary_comment_sprint_links": sum(r["primary_included"] == "true" for r in tables.links),
                   "sprints": len(tables.sprints)},
        "fields": fields, "moodle_project_key": tables.moodle_project,
        "policies": ["archived_all", "exclude_normalized_empty", "exclude_normalized_tokens_le_2"],
        "publication_approved": False, "schema_version": 1, "scope": "restricted E4-only text-free input"})


# --------------------------------------------------------------------- E5 / E6
def _positive(links, keys=None) -> int:
    return len({r["sprint_key"] for r in links if r["primary_included"] == "true" and (keys is None or r["comment_key"] in keys)})


def sprint_dependence_projection(tables: Tables) -> dict:
    """Chronology gaps, adjacent window overlaps and shared-membership edges.

    Uses sprints.csv start_utc / cutoff_utc and issue_sprint_memberships.csv;
    only relative positions, day gaps and overlap flags are passed to E5.
    """
    chronology = []
    for index, row in enumerate(tables.sprints):
        start = datetime.fromisoformat(row["start_utc"])
        previous = tables.sprints[index - 1] if index else None
        chronology.append({"position": index + 1,
                           "gap_days_from_previous": None if previous is None else (start - datetime.fromisoformat(previous["start_utc"])).days,
                           "overlaps_previous": None if previous is None else start < datetime.fromisoformat(previous["cutoff_utc"])})
    positions = {row["sprint_key"]: int(row["chronology_order"]) for row in tables.sprints}
    by_issue = defaultdict(set)
    for row in tables.memberships:
        by_issue[row["issue_key"]].add(positions[row["sprint_key"]])
    edges = sorted({pair for members in by_issue.values() for pair in combinations(sorted(members), 2)})
    return {"chronology": chronology, "publication_approved": False, "schema_version": 1,
            "shared_membership_edges": [{"first_position": a, "second_position": b} for a, b in edges]}


def build_e5(tables: Tables, output: Path) -> None:
    write_csv(output / "data/comments_e5.csv", LABEL_FIELDS, tables.comments)
    write_csv(output / "data/comment_sprint_links.csv", LINK4, tables.links)
    write_csv(output / "data/sprints.csv", E5_SPRINT_FIELDS, tables.sprints)
    write_json(output / "diagnostic_projection.json", sprint_dependence_projection(tables))
    write_json(output / "e5_input_contract.json", {
        "aggregations": ["comment_only_active_membership", "comment_only_active_membership_no_left_censor"],
        "counts": {"comments": len(tables.comments), "no_left_censor_positive_sprints": len({r["sprint_key"] for r in tables.links if r["no_left_censor_included"] == "true"}),
                   "primary_positive_sprints": _positive(tables.links), "sprints": len(tables.sprints)},
        "diagnostic_projection": {"contains": ["chronology positions", "relative day gaps", "adjacent overlap flags", "membership edge positions"],
                                  "excludes": ["timestamps", "sprint identifiers", "issue identifiers", "per-issue membership"],
                                  "path": "diagnostic_projection.json"},
        "fields": {"comment_sprint_links.csv": list(LINK4), "comments_e5.csv": list(LABEL_FIELDS),
                   "sprints.csv": list(E5_SPRINT_FIELDS)},
        "labels": list(LABELS), "publication_approved": False, "schema_version": 1,
        "scope": "restricted E5-only text-free input"})


def build_e6(tables: Tables, output: Path) -> None:
    write_csv(output / "data/comments_e6.csv", LABEL_FIELDS, tables.comments)
    write_csv(output / "data/comment_sprint_links.csv", LINK3, tables.links)
    write_csv(output / "data/sprints.csv", SPRINT_FIELDS, tables.sprints)
    write_json(output / "e6_input_contract.json", {
        "counts": {"comments": len(tables.comments), "primary_positive_sprints": _positive(tables.links),
                   "sprints": len(tables.sprints)},
        "excludes": ["raw text", "independent labels", "human labels", "source identifiers", "crosswalks",
                     "timestamps", "issue identifiers"],
        "fields": {"comment_sprint_links.csv": list(LINK3), "comments_e6.csv": list(LABEL_FIELDS),
                   "sprints.csv": list(SPRINT_FIELDS)},
        "labels": sorted(LABELS), "publication_approved": False, "schema_version": 1,
        "scope": "restricted E6-only text-free input"})


# --------------------------------------------------------------------- E3-B arms
def arm_labels(tables: Tables) -> dict[str, dict[str, str]]:
    deva = {row["comment_key"]: row["deva_label"] for row in tables.comments}
    independent = {row["comment_key"]: row["independent_label"] for row in tables.comments
                   if row["independent_label"] in LABELS}
    require(len(independent) == sum(r["independent_label"] in LABELS for r in tables.comments) and set(deva.values()) <= set(LABELS), "e3b_label_counts")
    return {"DEVA_full": deva, "DEVA_matched": {k: deva[k] for k in independent}, "independent_matched": independent}


def e1_rows(tables: Tables, labels: dict[str, str]) -> list[dict[str, str]]:
    counts = defaultdict(Counter)
    for row in tables.comments:
        if row["comment_key"] in labels:
            counts[row["issue_key"]][labels[row["comment_key"]]] += 1
    out = []
    for issue in tables.moodle_issues:
        count = counts[issue["issue_key"]]
        retained = sum(count.values())
        negative = count["Stress"] + count["Depressed"]
        row = {field: issue[field] for field in E1_FIELDS if field in issue}
        # The E1 volume threshold and covariate use the original archived count;
        # the emotion proportions use the arm's retained-label denominator.
        row.update(original_archived_comment_count=issue["archived_comment_count"],
                   negative_proportion="" if not retained else repr(negative / retained),
                   stress_proportion="" if not retained else repr(count["Stress"] / retained))
        out.append(row)
    return out


def build_e3b(tables: Tables, output: Path) -> None:
    summaries = {}
    for arm, labels in arm_labels(tables).items():
        root = output / arm
        write_csv(root / "e1_input.csv", E1_FIELDS, e1_rows(tables, labels))
        arm_comments = [{"comment_key": k, "deva_label": v} for k, v in sorted(labels.items())]
        positive = _positive(tables.links, labels)
        for module, link_fields in (("e5", LINK4), ("e6", LINK3)):
            write_csv(root / f"{module}_input/data/comments_{module}.csv", LABEL_FIELDS, arm_comments)
            write_csv(root / f"{module}_input/data/comment_sprint_links.csv", link_fields, tables.links)
            write_csv(root / f"{module}_input/data/sprints.csv", SPRINT_FIELDS, tables.sprints)
            if module == "e5":
                write_json(root / "e5_input/diagnostic_projection.json", sprint_dependence_projection(tables))
            write_json(root / f"{module}_input/{module}_input_contract.json", {
                "arm": arm, "counts": {"comments": len(arm_comments), "primary_positive_sprints": positive,
                                        "sprints": len(tables.sprints)},
                "labels": list(LABELS), "publication_approved": False, "schema_version": 1,
                "scope": f"restricted E3-B arm {module.upper()} input"})
        summaries[arm] = {"comments": len(arm_comments), "primary_positive_sprints": positive}
    require(summaries["DEVA_matched"]["comments"] == summaries["independent_matched"]["comments"] == sum(r["independent_label"] in LABELS for r in tables.comments), "matched_count")
    write_json(output / "e3b_downstream_input_contract.json", {"arms": list(ARMS), "counts": summaries,
               "volume_covariate_rule": "E1 uses original archived counts; all emotion proportions use the arm retained-label denominator"})


def build_all(data: Path, output: Path) -> dict:
    output = Path(output)
    require(not output.exists(), "fresh_output_required")
    tables = Tables(data)
    output.mkdir(parents=True)
    build_e2(tables, output / "e2")
    e3_info = build_e3(tables, output / "e3")
    build_e4(tables, output / "e4")
    build_e5(tables, output / "e5")
    build_e6(tables, output / "e6")
    build_e3b(tables, output / "e3b")
    inventory = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    report = {"release_table_sha256": {name: digest(Path(data) / name) for name in TABLES},
              "ignored_columns_prefix": IGNORED_PREFIX, "module_input_sha256": inventory, **e3_info}
    write_json(output / "inputs_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="folder holding the release CSV tables")
    parser.add_argument("--output", type=Path, required=True, help="fresh folder for module inputs")
    args = parser.parse_args()
    report = build_all(args.data, args.output)
    print(json.dumps({"inputs": len(report["module_input_sha256"]), "annotator_flags_present": report["annotator_flags_present"]}))


if __name__ == "__main__":
    main()
