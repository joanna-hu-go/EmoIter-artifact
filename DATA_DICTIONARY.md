# Data dictionary

## comments_moodle.csv
- `comment_key`: analysis surrogate key. `tawos_comment_id`: TAWOS Comment.ID.
- `issue_key` / `tawos_issue_key`: issue surrogate key / TAWOS issue key (`PROJECT:IssueID`).
- `analysis_order`: fixed row order used by all resampling procedures (keep it to reproduce intervals exactly).
- `deva_label`: archived primary label {Neutral, Excited, Stress, Depressed, Relax}. The name keeps the historical arm name; the labels were produced by a SEntiMoji-based classifier trained on DEVA-labeled data (paper, Section III-B).
- `independent_label`: independent label from gpt-4.1-mini-2025-04-14; `Uncertain` marks one of the 192 abstentions, which are excluded from matched arms.
- `normalized_empty`: true if preprocessing left no text (kept as Neutral placeholder).
- `normalized_token_count`, `raw_length_stratum` (short_le_100, medium_101_300, long_gt_300): length information used for the stratified sample and cleaning sensitivity.

## human_reference.csv
- `comment_key` / `tawos_comment_id`; `annotation_order`, `cluster_order` (issue cluster used for bootstrap).
- `stratum_key` (archived class × length band), `cell_population_n`, `cell_sample_n`, `inverse_probability_weight`.
- `a_original_label`, `b_original_label`: independent labels of annotator A (first author) and B (fourth author), seven categories including Uncertain and Uninterpretable.
- `adjudicated_label`, `adjudication_action` (not_required_independent_agreement, confirm_B, revise): see paper Section IV-C.
- `a_<flag>`, `b_<flag>` (yes/no): difficulty flags recorded independently by annotator A and B for each comment; `<flag>` is one of Multiple_Emotions, Negation, Sarcasm_Irony, Technical_Term_Ambiguity, Code_URL_Dominant, Context_Needed, Very_Short_Fragmentary. Used only for the descriptive flag-rate table.

## issues.csv
- `issue_key` / `tawos_issue_key`, `project_key`, `analysis_order`.
- Structural attributes: `issue_type`, `priority`, `issue_link_count`, `affected_version_count`, `fix_version_count`, `total_version_count`.
- Change frequencies: `change_description`, `change_fix_versions`, `change_issue_type`, `change_priority`, `change_rank`, `change_sprint`, `change_status`, `change_story_points`.
- `archived_comment_count` and `neutral_count` … `relax_count`: archived-label counts used for issue-level proportions (Eq. 1–5).

## sprints.csv
- `sprint_key` / `tawos_sprint_id`, `chronology_order`, `duration_days`, `initial_velocity`, `added_velocity`, `removed_velocity`, `net_story_point_change`, `completed_velocity`, `completed_issues` (outcome cutoff = completion date, else end date).
- `start_utc`, `cutoff_utc` (UTC, `YYYY-MM-DD HH:MM:SS`, from TAWOS Sprint): sprint start and outcome cutoff; `cutoff_source` = Complete_Date or End_Date. `chronology_order` sorts by (`start_utc`, TAWOS sprint ID). Used for the sprint-dependence summary (start-date gaps, adjacent window overlaps).

## comment_sprint_links.csv
- `comment_key`, `sprint_key` (with TAWOS IDs); `primary_included`: comment falls in the sprint window and the issue's active membership interval; `no_left_censor_included`: same without left-censored memberships.

## issue_sprint_memberships.csv
- `issue_key` / `tawos_issue_key`, `sprint_key` / `tawos_sprint_id`: every Moodle issue-sprint membership in the 92-sprint cohort (1,154 pairs, including issues without comments). Used only for the shared-membership dependence graph.

## masks.csv
- `analysis_key`, `unit_key`, `included`, `exclusion_code`.

## Version 3.0 additions

### `comments_moodle.csv` (new columns)

| Column | Type | Meaning |
| --- | --- | --- |
| `automated_account` | `true`/`false` | The comment was posted by an automated account under the fixed rule: an account with at least 200 comments in the project, at least 90% of them templated. These comments are excluded from the primary analysis and retained in sensitivity S0. |
| `templated` | `true`/`false` | The comment's normalized 40-character opening (lower case, digits and masked user names removed, whitespace collapsed) is shared by at least 20 comments in the project. Used for the account rule and for sensitivity S1. |
| `code_dominant` | `true`/`false` | At least 15% of the comment's whitespace tokens are technical content: URLs, Jira markup, code or noformat blocks, file names and paths, code syntax, identifiers, log fragments or hashes. Used for sensitivity S2. The threshold was chosen against the annotators' Code/URL-dominant flag only. |

### `automation_projects.csv`

| Column | Meaning |
| --- | --- |
| `tawos_project_key` | TAWOS project key |
| `comments` | Comments in the project's comment lineage |
| `templated_share` | Share of templated comments (project-specific rule) |
| `automated_comments` | Comments from automated accounts |

### `automation_accounts.csv`

This file lists accounts with at least 100 comments in a project. No account identifiers are released.

| Column | Meaning |
| --- | --- |
| `tawos_project_key` | TAWOS project key |
| `account_rank` | Rank of the account by comment count within the project |
| `comments` | Comments by the account |
| `templated_share` | Share of the account's comments that are templated |
| `automated` | Whether the account meets the rule |

### `automation_templates.csv`

| Column | Meaning |
| --- | --- |
| `template_opening` | First 30 normalized characters of a frequent Moodle template |
| `comments` | Number of comments with this opening |
| `archived_*_share`, `independent_*_share` | Label distribution assigned to these comments |
