# EmoIter replication package (candidate, not yet published)

Data and code for: C.-W. Hu, C.-H. Chu, K.-F. Ssu, H. C. Jiau,
"EmoIter: Linking Emotion Signals to Issue Context and Iteration Outcomes" (IEEE Access, under review).

## What is included

| File | Rows | Content |
| --- | --- | --- |
| `data/comments_moodle.csv` | 10,642 | One row per Moodle issue comment: TAWOS comment ID and issue key, archived five-class label (`deva_label`, SEntiMoji-based model trained on DEVA-labeled Jira data), independent label (`independent_label`, gpt-4.1-mini-2025-04-14; `Uncertain` = abstention), normalization flags, token count and raw-length stratum. **No comment text.** |
| `data/human_reference.csv` | 450 | Stratified human-reference sample: strata, population/sample sizes, inverse-probability weights, annotator A and B original labels and yes/no difficulty flags, adjudicated label and adjudication action. |
| `data/issues.csv` | 18,475 | Issue-level analysis table for ten TAWOS projects: structural attributes (Table 2), change-frequency counts (Table 3), archived comment count and per-class archived label counts. |
| `data/sprints.csv` | 92 | Reconstructed Moodle sprint chronology: start and outcome-cutoff timestamps, duration, workload and delivery outcomes at the outcome cutoff (Table 1). |
| `data/issue_sprint_memberships.csv` | 1,154 | Moodle issue-to-sprint memberships for the 92 sprints (used for the sprint-dependence summary). |
| `data/comment_sprint_links.csv` | 17,995 | Comment-to-sprint membership with the primary active-membership rule and the left-censor exclusion sensitivity. |
| `data/masks.csv` | 3,031 | Analysis cohort masks (comment-count thresholds, category exclusions, human-reference cohort). |
| `data/projects.csv` | 10 | Project keys, names and analysis seeds. |
| `methods/` | 4 files | Independent-labeler record: prompt, response schema and request parameters (documentation only; no API call is needed to reproduce the results). |

Every table keeps the analysis surrogate key used by the code (`issue_key`, `comment_key`, `sprint_key`, `project_key`) **and** the original TAWOS identifier (`tawos_issue_key`, `tawos_comment_id`, `tawos_sprint_id`, `tawos_project_key`), so readers can join our labels back to the public TAWOS records, for example to retrieve the comment text.

Contributor names, accounts and comment text are not included. Retrieve text, if needed, from TAWOS v1.1 under its terms.

## Reproducing the paper

See `code/README.md`. The scripts recompute the manuscript tables and Figures 2–4 from the files in `data/` with fixed seeds.

## Upstream data and terms

Source: TAWOS v1.1 (V. Tawosi, A. Al-Subaihin, R. Moussa, F. Sarro, MSR 2022), DOI 10.5522/04/21308124, Apache License 2.0, https://github.com/SOLAR-group/TAWOS.
TAWOS is provided for research purposes. Please follow its terms of use: use this package for research only, and do not attempt to re-identify individual contributors.

## Versions

- **v2.2**: adds the human-reference agreement analysis (seven-category κ and Krippendorff's α; binary-level agreement) and the multivariable models (sprint ΔR²; joint issue model) to `reproduce_all.py`, giving 31 result families. Arm display labels are renamed Archived (full), Archived (matched), and Independent (matched).
- **v2.1**: adds `methods/` with the independent-labeler prompt, schema and parameters.
- **v2.0**: full reproduction package (data, code, licenses).

## Licenses

- Data files in `data/` that we created (labels, human annotations, derived tables): CC BY 4.0. Values derived from TAWOS remain subject to the TAWOS Apache-2.0 notice above.
- Code in `code/`: MIT.
- Rightsholders: Chien-Wei Hu and Hewijin Christine Jiau, 2026.

## Citation

Please cite the paper and this archive (DOI to be assigned on release), as well as the TAWOS dataset.
