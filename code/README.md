# Reproducing the EmoIter analyses

This folder recomputes every analysis in the paper from the eight tables in
`../data/` and writes the aggregate result families, the result tables and the
data behind Figures 2–4 to `../results/`. No network access, account, API key or
comment text is needed. All resampling uses fixed seeds and fixed replicate
counts, so a run on the reference platform reproduces the archived numbers
exactly.

## Requirements

- CPython 3.9 (reference: CPython 3.9.6, macOS 26 arm64).
- `numpy 2.0.2`, `pandas 2.3.3`, `scipy 1.13.1`, `statsmodels 0.14.4`,
  `patsy 1.0.3` and their pinned dependencies (`requirements.txt`).
- Optional, for the Figure 2–4 PDFs only: pdfLaTeX with TikZ and Latin Modern.

Install into a fresh virtual environment:

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS arm64 with CPython 3.9 you can install the exact reference wheels,
verified by hash:

```bash
.venv/bin/python -m pip install --require-hashes -r requirements-macos-arm64-cp39.lock
```

Exact agreement has been verified only on the reference platform. Other
operating systems, CPU architectures or BLAS builds have not been tested and
may differ in the last digits of model-based and resampled values.

## One command

From this folder:

```bash
.venv/bin/python reproduce_all.py
```

| Step | What happens | Output |
| --- | --- | --- |
| 1 | Build each module's fixed input from `../data/*.csv` | `../work/inputs/` |
| 2 | Run the 14 analysis jobs in parallel (`--jobs`, default 6) | `../work/modules/`, logs in `../work/logs/` |
| 3 | Assemble the 27 aggregate result families and the E5 sprint-dependence summary | `../results/*.json`, `../results/diagnostics/` |
| 4 | Format Tables 5–7, companion tables, Figure 2–4 data | `../results/paper/` |

Runtime on the reference machine (10-core Apple silicon, `--jobs 8`): about
**12–15 minutes** (three clean runs: 716–912 s wall clock). The ten-project extension E2 (154 screens × 5,000
paired bootstrap refits, 738 s) sets the wall-clock time; E4 takes about
9 minutes and every other job under 5 minutes. `RUN_REPORT.json` records the time of every job.

Useful options:

```bash
.venv/bin/python reproduce_all.py --smoke          # about 15 s, reduced replicates, not for scientific use
.venv/bin/python reproduce_all.py --figures        # also render Figures 2-4 as PDF (pdfLaTeX/TikZ)
.venv/bin/python reproduce_all.py --assemble-only  # rebuild results/ from finished jobs in ../work/
```

`--work` and `--results` choose other output folders; both must be new or
contain an earlier run of the same data. An existing job output is reused, so
delete `../work/` to rerun everything.

## Checking a run

`compare_results.py` compares two folders of result families row by row:

```bash
.venv/bin/python compare_results.py ../results PATH/TO/REFERENCE/results
```

It reports exact rows, rows that differ only within an absolute numerical
tolerance (default 1e-10) and mismatching rows per family. Sample-membership
hash fields are listed separately (see below).

## Analyses

| Job | Module | Paper | Main output |
| --- | --- | --- | --- |
| E1 (×3 label arms) | `run_e1` | RQ1/RQ2 issue context, Moodle; Table 7, Figures 2–3 | `matched_comparison.json` (component `E1_v2`) |
| E2 | `run_e2` | Ten-project extension | `cross_project_*.json` |
| E3 | `run_e3` | Human-reference correspondence; Tables 5–6 | `measurement_*.json` |
| E4 | `run_e4` | Cleaning-policy sensitivity | `construction_*.json` |
| E5 (+ ×3 label arms) | `run_e5_tables` | RQ3 iteration intervals, detectability and sprint-dependence summary; Figure 4 | `matched_comparison.json` (`E5_v2`), `e5_detectability_*.json` |
| E6 (+ ×3 label arms) | `run_e6`, `run_e6_e3b` | Two-part RQ3 diagnostic | `matched_comparison.json` (`E6_corrected`) |

The three label arms are `DEVA_full` (all 10,642 archived labels),
`DEVA_matched` (archived labels on the 10,450 comments with an independent
five-class label) and `independent_matched` (independent labels on the same
10,450 comments).

`emoiter_reproduce/from_tables.py` builds the module inputs. It drops every
`tawos_*` column when reading, so no analysis depends on the TAWOS identifiers;
they are only for joining the tables back to TAWOS. Row order and the
`analysis_order`, `chronology_order` and `annotation_order` columns are kept,
because the bootstrap indexes rows by position.

## Known limits

- **Sample-membership hashes.** `sample_id_sha256` and `sprint_id_hash` are
  computed over this package's surrogate keys, so they differ from the hashes
  in the archived result files, which were computed over source identifiers.
  N, level counts and all estimates are unaffected.
- **Project labels.** Cross-project rows are labelled with the TAWOS project key
  from `projects.csv` after the analysis, for readability.

## Files

- `reproduce_all.py` – the one command.
- `compare_results.py` – row-by-row comparison of two result folders.
- `make_paper_outputs.py` – Tables 5–7, companion tables, Figure 2–4 data and PDFs.
- `figures/` – Figure 2–4 selection manifest and TikZ renderer.
- `src/emoiter_reproduce/` – analysis modules (`e1.py` … `e6.py`), their
  runners (`run_*.py`), the table adapter (`from_tables.py`) and the result
  assembler (`assemble.py`).
- `requirements.txt`, `requirements-macos-arm64-cp39.lock` – dependencies.

Code: MIT (`../LICENSE-CODE`). Data and results: see `../LICENSE-DATA`.
