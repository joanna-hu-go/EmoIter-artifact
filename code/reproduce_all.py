"""Reproduce every EmoIter analysis from the release tables in one command.

    python reproduce_all.py                 # production: both variants
    python reproduce_all.py --smoke         # quick check with reduced replicates

Two variants are computed from the same data/ tables:
* primary (results/): comments from the automated account (data/comments_moodle.csv
  `automated_account`) are removed from every table and count (emoiter_reproduce.variants);
* bot_included (results_bot_included/): sensitivity S0 with all comments, as in version 2.2.

Steps
1. Build each module's fixed input from ../data/*.csv (emoiter_reproduce.from_tables).
2. Run the 16 analysis jobs (E2, E3, E4, E5, E6, E1/E5/E6 for the three E3-B
   label arms, human-reference agreement, and the multivariable models) as
   separate processes with fixed seeds and replicate counts.
3. Assemble the aggregate result families in ../results/ (emoiter_reproduce.assemble).
4. Format the paper's Tables 5-7, companion tables and Figure 2-4 data in
   ../results/paper/ (make_paper_outputs.py; --figures also renders the PDFs).

Production replicate counts are locked by the runners. A full run takes about
two hours on one machine; E2 (154 x 5,000 paired bootstrap refits) dominates.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
sys.path.insert(0, str(SRC))

from emoiter_reproduce import assemble, from_tables, variants  # noqa: E402

ARMS = ("DEVA_full", "DEVA_matched", "independent_matched")
SMOKE = {"e1": ["--bootstrap-reps", "100"], "e2": ["--bootstrap-reps", "100"], "e3": ["--draws", "100"],
         "e4": ["--issue-bootstrap-reps", "20", "--rq3-bootstrap-reps", "20"],
         "e5": ["--bootstrap-reps", "20", "--simulation-reps", "10", "--calibration-pilot-reps", "10"],
         "e6": ["--bootstrap-reps", "20"]}


def jobs(inputs: Path, modules: Path, data: Path, smoke: bool = False) -> list[dict]:
    """Longest jobs first so a small worker pool finishes early."""
    plan = [("e2", "run_e2", inputs / "e2", modules / "e2"),
            ("e4", "run_e4", inputs / "e4", modules / "e4"),
            ("e3", "run_e3", inputs / "e3", modules / "e3"),
            ("e5", "run_e5_tables", inputs / "e5", modules / "e5"),
            ("e6", "run_e6", inputs / "e6", modules / "e6")]
    for arm in ARMS:
        plan += [("e1", "run_e1", inputs / "e3b" / arm / "e1_input.csv", modules / "e3b" / arm / "e1"),
                 ("e5", "run_e5_tables", inputs / "e3b" / arm / "e5_input", modules / "e3b" / arm / "e5"),
                 ("e6", "run_e6_e3b", inputs / "e3b" / arm / "e6_input", modules / "e3b" / arm / "e6")]
    if not smoke:
        # Human-reference agreement and multivariable models read data/ directly
        # (no resampling option; they are skipped in --smoke runs).
        plan = [("regression", "regression", data, modules / "regression")] + plan
        plan.append(("agreement", "agreement", data, modules / "agreement"))
    return [{"analysis": a, "module": "emoiter_reproduce." + m, "input": i, "output": o} for a, m, i, o in plan]


def run_job(job: dict, smoke: bool, modules: Path, log_dir: Path) -> dict:
    name = job["output"].relative_to(modules).as_posix()
    if job["output"].exists():
        return {"job": name, "status": "reused", "seconds": 0.0}
    job["output"].parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", job["module"], str(job["input"]), "--output", str(job["output"])]
    if smoke:
        command += SMOKE[job["analysis"]] + ["--smoke"]
    env = dict(os.environ, PYTHONPATH=str(SRC))
    log = log_dir / (name.replace("/", "__") + ".log")
    start = time.time()
    with log.open("w", encoding="utf-8") as stream:
        code = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    seconds = round(time.time() - start, 1)
    print(f"[{'ok' if code == 0 else 'FAILED'}] {name} ({seconds} s)", flush=True)
    return {"job": name, "status": "ok" if code == 0 else "failed", "exit_code": code, "seconds": seconds,
            "module": job["module"], "log": log.name}


def run_variant(name: str, data: Path, work: Path, results: Path, args) -> dict:
    started = datetime.now(timezone.utc)
    t0 = time.time()
    inputs, modules, logs = work / "inputs", work / "modules", work / "logs"
    if not args.assemble_only:
        if not inputs.exists():
            from_tables.build_all(data, inputs)
            print(f"[ok] {name}: module inputs built from", data, flush=True)
        logs.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            outcomes = list(pool.map(lambda job: run_job(job, args.smoke, modules, logs), jobs(inputs, modules, data, args.smoke)))
        failed = [o for o in outcomes if o["status"] == "failed"]
        if failed:
            raise SystemExit("analysis jobs failed: " + ", ".join(o["job"] for o in failed) + f" (see {logs})")
    else:
        outcomes = []
    summary = assemble.build(data, inputs, modules, results)
    paper = [sys.executable, "-I", str(HERE / "make_paper_outputs.py"), "--results", str(results)]
    subprocess.run(paper + (["--figures"] if args.figures else []), check=True)
    extras = []
    if not args.smoke:
        env = dict(os.environ, PYTHONPATH=str(SRC))
        steps = [("human_reference_groups", data, results / "extra" / "human_reference_groups")]
        if name == "primary":
            steps.append(("automation_sensitivity", data, results / "extra" / "automation_sensitivity"))
        for module, source, output in steps:
            if not (output.exists() and any(output.iterdir())):
                subprocess.run([sys.executable, "-m", "emoiter_reproduce." + module, str(source), "--output", str(output)],
                               env=env, check=True, stdout=subprocess.DEVNULL)
            extras.append(str(output.relative_to(results)))
    finished = datetime.now(timezone.utc)
    report = {"variant": name, "data": str(data), "mode": "assemble_only" if args.assemble_only else "smoke" if args.smoke else "production",
              "started_utc": started.isoformat(timespec="seconds"), "finished_utc": finished.isoformat(timespec="seconds"),
              "wall_seconds": round(time.time() - t0, 1), "jobs": outcomes, "result_families": summary, "extra_analyses": extras,
              "environment": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                              "platform": platform.platform()}}
    (results / "RUN_REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ok] {name}: {len(summary)} result families written to {results} in {report['wall_seconds']} s")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE.parent / "data", help="release tables (all comments)")
    parser.add_argument("--work", type=Path, default=HERE.parent / "work", help="module inputs and raw module outputs")
    parser.add_argument("--results", type=Path, default=HERE.parent / "results", help="primary (bot-excluded) results")
    parser.add_argument("--results-bot-included", type=Path, default=HERE.parent / "results_bot_included",
                        help="sensitivity S0 results with the automated account included")
    parser.add_argument("--variant", choices=("both", "primary", "bot_included"), default="both")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1), help="parallel analysis processes")
    parser.add_argument("--smoke", action="store_true", help="reduced replicates; not for scientific use")
    parser.add_argument("--assemble-only", action="store_true", help="reuse finished module outputs in --work")
    parser.add_argument("--figures", action="store_true", help="also render Figures 2-4 as PDF (needs pdfLaTeX/TikZ)")
    args = parser.parse_args()
    if args.variant in ("both", "primary"):
        primary_data = args.work / "primary" / "data"
        if not primary_data.exists():
            variants.build_bot_excluded(args.data, primary_data)
            print("[ok] bot-excluded primary tables built in", primary_data, flush=True)
        run_variant("primary", primary_data, args.work / "primary", args.results, args)
    if args.variant in ("both", "bot_included"):
        run_variant("bot_included", args.data, args.work / "bot_included", args.results_bot_included, args)


if __name__ == "__main__":
    main()
