# EmoIter replication package, version 3.0

Data and code for: C.-W. Hu, C.-H. Chu, K.-F. Ssu, H. C. Jiau,
"EmoIter: Linking Emotion Signals to Issue Context and Iteration Outcomes Under Automation and Measurement Artifacts" (IEEE Access, under review).

## What changed in version 3.0

One Moodle account wrote 3,845 of the 10,642 comments (36.1%). Its comments are 99.5% templated
continuous-integration and workflow notices, and both automated labelers assign them emotion classes.

- **Primary analysis.** The primary analysis excludes every comment by this automated account.
  - The rule is account-level: at least 200 comments in a project, at least 90% of them templated.
  - It was fixed before all analyses were rerun and applied unchanged to all ten projects.
  - Only this account qualifies.
- **Sensitivity S0.** The version 2.2 analysis, with all comments, is reproduced as sensitivity S0.
- **New analyses.**
  - A human-reference check of the structural contrasts, for both variants.
  - Two further sensitivities of the primary: S1 also excludes templated comments, and S2 also excludes code-, log- or URL-dominated comments.

## What is included

| File | Rows | Content |
| --- | --- | --- |
| `data/comments_moodle.csv` | 10,642 | One row per Moodle issue comment. It contains:<br>• the TAWOS comment ID and issue key;<br>• the archived five-class label (`deva_label`, from a SEntiMoji-based model trained on DEVA-labeled Jira data);<br>• the independent label (`independent_label`, from gpt-4.1-mini-2025-04-14; `Uncertain` = abstention);<br>• normalization flags, token count and raw-length stratum;<br>• `automated_account`, `templated` and `code_dominant` flags (v3.0).<br>**No comment text.** |
| `data/human_reference.csv` | 450 | Stratified human-reference sample: strata, population and sample sizes, inverse-probability weights, annotator A and B original labels and yes/no difficulty flags, adjudicated label and adjudication action. |
| `data/issues.csv` | 18,475 | Issue-level analysis table for ten TAWOS projects: structural attributes, change-frequency counts, archived comment count and per-class archived label counts (all comments). |
| `data/sprints.csv` | 92 | Reconstructed Moodle sprint chronology: start and outcome-cutoff timestamps, duration, and workload and delivery outcomes at the outcome cutoff. |
| `data/issue_sprint_memberships.csv` | 1,154 | Moodle issue-to-sprint memberships for the 92 sprints. |
| `data/comment_sprint_links.csv` | 17,995 | Comment-to-sprint membership under the primary active-membership rule and the left-censor exclusion sensitivity. |
| `data/masks.csv` | 3,031 | Analysis cohort masks for all comments. The primary variant rebuilds them from the retained comments. |
| `data/projects.csv` | 10 | Project keys, names and analysis seeds. |
| `data/automation_projects.csv` | 10 | Per project: comments, share of templated comments, and comments from automated accounts (v3.0). |
| `data/automation_accounts.csv` | – | Accounts with at least 100 comments in a project: project, rank, comment count, templated share and rule decision. There are no account identifiers (v3.0). |
| `data/automation_templates.csv` | 12 | The most frequent Moodle template openings and the label distributions assigned to them (v3.0). |
| `methods/` | 4 files | Independent-labeler record: prompt, response schema and request parameters. These are documentation only; no API call is needed to reproduce the results. |

**Identifiers.**
- Every table keeps the analysis surrogate key used by the code (`issue_key`, `comment_key`, `sprint_key`, `project_key`).
- It also keeps the original TAWOS identifier (`tawos_issue_key`, `tawos_comment_id`, `tawos_sprint_id`, `tawos_project_key`).
- Readers can therefore join our labels back to the public TAWOS records.

**Excluded content.** Contributor names, accounts and comment text are not included. The `templated` flag and the account aggregates were derived from the TAWOS comment text and anonymized author identifiers. They are released only as yes/no flags and counts.

## Reproducing the paper

```
cd code
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_all.py            # both variants
.venv/bin/python verify_results.py           # compare with the reference hashes
```

**Outputs:**
- `results/`: the primary analysis (bot-excluded).
- `results_bot_included/`: sensitivity S0.
- `results/paper/`: Tables 5–7 and the supplementary agreement and multivariable tables, plus the data behind Figures 2–4. `--figures` also renders the figure PDFs.
- `results/extra/human_reference_groups/` and `results/extra/automation_sensitivity/`: the human-reference check and the S1/S2 sensitivities. The S0 variant writes its own human-reference check.

**Options:**
- `--variant primary` or `--variant bot_included` runs a single variant.
- `--smoke` checks the setup in about 30 seconds with reduced replicates.

See `code/README.md` for the modules.

## Upstream data and terms

- **Source:** TAWOS v1.1 (V. Tawosi, A. Al-Subaihin, R. Moussa, F. Sarro, MSR 2022), DOI 10.5522/04/21308124, Apache License 2.0, https://github.com/SOLAR-group/TAWOS.
- **Terms:** TAWOS is provided for research purposes. Use this package for research only, and do not attempt to re-identify individual contributors.

## Versions

- **v3.0:**
  - The primary analysis excludes the automated account. Version 2.2 is reproduced as sensitivity S0.
  - Adds the automation flags and aggregates.
  - Adds the human-reference group check and the S1/S2 sensitivities.
- **v2.2:** adds the human-reference agreement analysis and the multivariable models; renames the arm labels.
- **v2.1:** adds `methods/`.
- **v2.0:** full reproduction package.

## Licenses

- **Data:** files in `data/` that we created (labels, human annotations, flags and derived tables) are CC BY 4.0. Values derived from TAWOS remain subject to the TAWOS Apache-2.0 notice above.
- **Code:** the code in `code/` is MIT.
- **Rightsholders:** Chien-Wei Hu and Hewijin Christine Jiau, 2026.

## Citation

Please cite the paper, this archive, and the TAWOS dataset.
