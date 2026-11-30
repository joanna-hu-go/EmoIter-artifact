"""Render the paper's result tables and Figure 2-4 data from ../results/.

    python make_paper_outputs.py [--results ../results] [--figures]

Writes ``results/paper/``:
* table5_measurement.tex, table6_measurement_classes.tex, table7_rq1_screens.tex
  and the companion rq1_versions / rq2_partial / rq3_working tables (cells only);
* table_s3_binary_agreement.tex, table_s4_joint_issue_model.tex, table_s5_sprint_delta_r2.tex
  (supplement tables; written when the agreement and regression jobs have run);
* figure_data/V1.csv, V2.csv, V4.csv - the rows and arms plotted in Figures 2, 3, 4;
* with --figures (needs pdfLaTeX + TikZ): figures/*.tex and *.pdf for Figures 2-4.

Nothing is fitted here; cells are formatted from the reproduced result families.
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("DEVA_full", "DEVA_matched", "independent_matched")
LABELS = ("Neutral", "Excited", "Stress", "Depressed", "Relax")


def number(x):
    if x is None:
        return "--"
    if 0 < abs(x) < .0005:
        mantissa, power = f"{x:.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(power)}}}$"
    return f"{x:.3f}"


def interval(row, estimate, low, high):
    return f"{number(row[estimate])} [{number(row[low])}, {number(row[high])}]"


def tabular(columns, heading, rows):
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(heading) + r" \\", r"\midrule",
                      *[" & ".join(row) + r" \\" for row in rows], r"\bottomrule", r"\end{tabular}", ""])


def tables(results: Path) -> dict[str, str]:
    ledger = json.loads((results / "matched_comparison.json").read_text())

    def select(name, **keys):
        return [r for r in ledger if r["table"] == name and all(r["screen_key"].get(k) == v for k, v in keys.items())]

    out = {}
    metrics = []
    for name, family in (("DEVA", "deva"), ("Independent", "independent")):
        rows = json.loads((results / f"measurement_{family}_overall_metrics.json").read_text())
        metrics.append((name, {r["metric"]: r for r in rows if r["reference"] == "expert" and r["scope"] == "strict"}))
    out["table5_measurement.tex"] = tabular("lll", ["Method", "Accuracy [interval]", "Macro-F1 [interval]"],
                                            [[n, *[interval(v[m], "estimate", "ci_low", "ci_high") for m in ("accuracy", "macro_f1")]]
                                             for n, v in metrics])
    deva, independent = metrics[0][1], metrics[1][1]
    out["table6_measurement_classes.tex"] = tabular("lrrr", ["Reference class", "Support", "DEVA F1", "Independent F1"],
                                                    [[label, str(deva["f1:" + label]["reference_support_n"]),
                                                      number(deva["f1:" + label]["estimate"]),
                                                      number(independent["f1:" + label]["estimate"])] for label in LABELS])
    models = select("rq1_models", model="linear_adjusted")
    rows = []
    for row in select("rq1_models", model="linear_adjusted", threshold=1):
        k = row["screen_key"]
        family = sorted([r for r in models if r["screen_key"]["structural_factor"] == k["structural_factor"]
                         and r["screen_key"]["emotion_metric"] == k["emotion_metric"]], key=lambda r: r["screen_key"]["threshold"])
        for r in family:
            rows.append([k["structural_factor"], k["emotion_metric"], str(r["screen_key"]["threshold"]),
                         *[number(r[a]["q_value"]) for a in ARMS]])
    out["table7_rq1_screens.tex"] = tabular("llrlll", ["Factor", "Metric", "$t$", "Archived (full)", "Archived (matched)", "Independent (matched)"], rows)
    rows = [[r["screen_key"]["emotion_metric"], r["screen_key"]["later_level"] + " minus " + r["screen_key"]["earlier_level"],
             *[interval(r[a], "difference_later_minus_earlier", "ci95_low", "ci95_high") for a in ARMS[1:]]]
            for r in select("rq1_contrasts", model="linear_adjusted", structural_factor="Version count", threshold=1)]
    out["rq1_versions.tex"] = tabular("llll", ["Metric", "Contrast", "Archived (matched)", "Independent (matched)"], rows)
    rows = [[r["screen_key"]["change_feature"], r["screen_key"]["emotion_metric"],
             *[interval(r[a], "rho_partial_comment_count", "partial_ci95_low", "partial_ci95_high") for a in ARMS[1:]],
             *[number(r[a]["partial_q_value"]) for a in ARMS[1:]]] for r in select("rq2_associations", threshold=1)]
    out["rq2_partial.tex"] = tabular("llllrr", ["Change feature", "Metric", "D $\\rho$ [interval]", "I $\\rho$ [interval]", "D $q$", "I $q$"], rows)
    rows = []
    for family in ("primary", "secondary"):
        for emotion in ("Stress", "Relax"):
            point, = select("point_estimates", aggregation="comment_only_active_membership", family=family, emotion_metric=emotion)
            ci, = select("interval_sensitivity", aggregation="comment_only_active_membership", family=family,
                         emotion_metric=emotion, method="moving_block_4")
            rows.append([family.title(), emotion, *[interval(dict(point[a], **ci[a]), "rho", "ci95_low", "ci95_high") for a in ARMS]])
    out["rq3_working.tex"] = tabular("lllll", ["Outcome family", "Metric", "Archived (full)", "Archived (matched)", "Independent (matched)"], rows)
    return out


def figure_data(results: Path, selectors: dict, out: Path) -> None:
    """Same selection logic as the archived figure-data replay (Figures 2-4)."""
    by_id = {r["screen_id"]: r for r in json.loads((results / "matched_comparison.json").read_text())}
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in selectors.items():
        rows = []
        for item in spec.get("rows", spec.get("interval_rows", [])):
            row = by_id[item["screen_id"]]
            if row["screen_key"] != item["screen_key"]:
                raise ValueError("figure_selector_key_mismatch:" + name)
            for arm in spec["arms"]:
                values = dict(row[arm])
                if "point_rows" in spec:
                    matching = [by_id[p["screen_id"]] for p in spec["point_rows"]
                                if all(p["screen_key"][k] == row["screen_key"][k] for k in spec["join_keys"])]
                    values = dict(matching[0][arm], **values)
                rows.append({"screen_id": row["screen_id"], "arm": arm, "screen_key": json.dumps(row["screen_key"], sort_keys=True),
                             "values": json.dumps(values, sort_keys=True)})
        if len(rows) != spec["point_count"]:
            raise ValueError("figure_point_count:" + name)
        with (out / (name + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["screen_id", "arm", "screen_key", "values"])
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE.parent / "results")
    parser.add_argument("--figures", action="store_true", help="also render Figure 2-4 PDFs with pdfLaTeX/TikZ")
    args = parser.parse_args()
    paper = args.results / "paper"
    paper.mkdir(parents=True, exist_ok=True)
    for name, text in tables(args.results).items():
        (paper / name).write_text(text, encoding="utf-8")
    extra = args.results / "extra"
    if (extra / "binary_agreement_results.json").is_file() and (extra / "regression_results.json").is_file():
        sys.path.insert(0, str(HERE / "src"))
        from emoiter_reproduce import supplement_tables as st
        agreement = json.loads((extra / "binary_agreement_results.json").read_text())["results"]
        regression = json.loads((extra / "regression_results.json").read_text())
        seven = json.loads((args.results / "measurement_seven_class_agreement.json").read_text())[0]["kappa"]
        (paper / "table_s3_binary_agreement.tex").write_text(st.binary_agreement_table(agreement, seven), encoding="utf-8")
        (paper / "table_s4_joint_issue_model.tex").write_text(st.issue_table(regression), encoding="utf-8")
        (paper / "table_s5_sprint_delta_r2.tex").write_text(st.sprint_table(regression), encoding="utf-8")
    selectors = json.loads((HERE / "figures" / "figure_selectors.json").read_text())
    figure_data(args.results, selectors, paper / "figure_data")
    if args.figures:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            shutil.copyfile(HERE / "figures" / "build_figures.py", stage / "build_figures.py")
            shutil.copyfile(HERE / "figures" / "figure_selectors.json", stage / "figure_selectors.json")
            (stage / "results").mkdir()
            shutil.copyfile(args.results / "matched_comparison.json", stage / "results" / "matched_comparison.json")
            subprocess.run([sys.executable, "-I", str(stage / "build_figures.py")], check=True, cwd=stage)
            shutil.copytree(stage / "figures", paper / "figures", dirs_exist_ok=True)
    print("[ok] paper tables and Figure 2-4 data written to", paper)


if __name__ == "__main__":
    main()
