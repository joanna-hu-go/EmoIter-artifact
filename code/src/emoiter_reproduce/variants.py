"""Bot-excluded primary variant (BOT_RULE): build the release tables without automated-account comments.

The rule (accounts with >= 200 comments in a project and >= 90% templated comments) is applied
upstream; data/comments_moodle.csv carries its result as `automated_account`. This module removes
those comments from every comment-level table and count and reweights the human-reference sample
within its original strata.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

LABELS = ("Neutral", "Excited", "Stress", "Depressed", "Relax")


def build_bot_excluded(data: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit("fresh output required")
    out.mkdir(parents=True)
    c = pd.read_csv(data / "comments_moodle.csv", dtype=str)
    c["automated_account"] = c.automated_account.str.lower().eq("true")
    report = {"moodle_comments": len(c), "moodle_bot_comments": int(c.automated_account.sum())}
    keep = c[~c.automated_account].copy()
    keep["analysis_order"] = range(1, len(keep) + 1)
    keep.assign(automated_account="false").to_csv(out / "comments_moodle.csv", index=False)

    # issue counts: only Moodle issues contain excluded comments (BOT_RULE applied to all ten projects)
    i = pd.read_csv(data / "issues.csv", dtype=str)
    proj = pd.read_csv(data / "projects.csv", dtype=str)
    moodle_project = proj.loc[proj.has_moodle_comment_lineage.str.lower() == "true", "project_key"].item()
    moodle = set(i.loc[i.project_key == moodle_project, "issue_key"])
    counts = keep.groupby("issue_key").deva_label.value_counts().unstack(fill_value=0)
    for lab in LABELS:
        if lab not in counts:
            counts[lab] = 0
    m = i.issue_key.isin(moodle)
    old_total = i.loc[m, "archived_comment_count"].astype(int).sum()
    for idx in i.index[m]:
        key = i.at[idx, "issue_key"]
        row = counts.loc[key] if key in counts.index else pd.Series({lab: 0 for lab in LABELS})
        for lab in LABELS:
            i.at[idx, lab.lower() + "_count"] = str(int(row[lab]))
        i.at[idx, "archived_comment_count"] = str(int(sum(row[lab] for lab in LABELS)))
    report["moodle_archived_comment_count_before_after"] = [int(old_total), int(i.loc[m, "archived_comment_count"].astype(int).sum())]
    report["moodle_issues_losing_all_comments"] = int(((i.loc[m, "archived_comment_count"].astype(int) == 0)
                                                     & (pd.read_csv(data / "issues.csv").loc[m.values, "archived_comment_count"] > 0).values).sum())
    i.to_csv(out / "issues.csv", index=False)

    links = pd.read_csv(data / "comment_sprint_links.csv", dtype=str)
    links = links[links.comment_key.isin(keep.comment_key)]
    links.to_csv(out / "comment_sprint_links.csv", index=False)

    h = pd.read_csv(data / "human_reference.csv", dtype=str)
    report["reference_bot_comments"] = int((~h.comment_key.isin(keep.comment_key)).sum())
    h = h[h.comment_key.isin(keep.comment_key)].copy()
    pop = (keep.deva_label + "_" + keep.raw_length_stratum).value_counts()
    full_pop = (c.deva_label + "_" + c.raw_length_stratum).value_counts()
    orig = pd.read_csv(data / "human_reference.csv").groupby("stratum_key").cell_population_n.first()
    if not all(int(full_pop[k]) == int(v) for k, v in orig.items()):
        raise SystemExit("stratum population definition mismatch")
    samp = h.stratum_key.value_counts()
    h["cell_population_n"] = h.stratum_key.map(pop).astype(int).astype(str)
    h["cell_sample_n"] = h.stratum_key.map(samp).astype(int).astype(str)
    h["inverse_probability_weight"] = (h.stratum_key.map(pop) / h.stratum_key.map(samp)).map(lambda v: f"{v:.10f}")
    h["annotation_order"] = range(1, len(h) + 1)
    h.to_csv(out / "human_reference.csv", index=False)
    report["reference_comments_retained"] = int(len(h))
    report["reference_strata"] = {k: {"population": int(pop[k]), "sample": int(samp[k])} for k in sorted(samp.index)}

    mk = pd.read_csv(data / "masks.csv", dtype=str)
    issues_moodle = i[m].set_index("issue_key").archived_comment_count.astype(int)
    rows = []
    for t in (1, 5, 10):
        for key in mk[mk.analysis_key == f"moodle_e1_threshold_{t}"].unit_key:
            ok = issues_moodle[key] >= t
            rows.append((f"moodle_e1_threshold_{t}", key, "true" if ok else "false",
                         "included" if ok else "below_archived_comment_threshold"))
    for name, col in (("sprint_deva_primary", "primary_included"), ("sprint_deva_no_left_censor", "no_left_censor_included")):
        has = set(links.loc[links[col].str.lower() == "true", "sprint_key"])
        for key in mk[mk.analysis_key == name].unit_key:
            ok = key in has
            rows.append((name, key, "true" if ok else "false", "included" if ok else "zero_emotion_denominator"))
    for key in h.comment_key:
        rows.append(("human_reference", key, "true", "included"))
    pd.DataFrame(rows, columns=["analysis_key", "unit_key", "included", "exclusion_code"]).to_csv(out / "masks.csv", index=False)
    report["threshold_issues"] = {t: int((issues_moodle >= t).sum()) for t in (1, 5, 10)}
    report["sprints_defined_primary"] = int(sum(r[2] == "true" for r in rows if r[0] == "sprint_deva_primary"))
    report["sprints_defined_no_left_censor"] = int(sum(r[2] == "true" for r in rows if r[0] == "sprint_deva_no_left_censor"))
    report["primary_comment_sprint_instances"] = int((links.primary_included.str.lower() == "true").sum())
    report["no_left_censor_instances"] = int((links.no_left_censor_included.str.lower() == "true").sum())
    report["matched_comments"] = int((keep.independent_label != "Uncertain").sum())
    for name in ("projects.csv", "sprints.csv", "issue_sprint_memberships.csv", "automation_accounts.csv",
                 "automation_projects.csv", "automation_templates.csv"):
        shutil.copyfile(data / name, out / name)
    (out / "BOTEX_BUILD_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


