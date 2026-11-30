"""Compare reproduced result families with a reference set of the same families.

    python compare_results.py ../results REFERENCE_RESULTS_DIR [--json report.json]

Rows are compared in order, field by field. A row is
* exact      - every compared value is identical (floats bit-for-bit),
* tolerance  - differences only in numbers, each within --tolerance (absolute),
* mismatch   - any other difference (value, missing/extra field, row count).
Lineage hash fields (sample_id_sha256 etc.) identify sample membership by key
and are reported separately; they are not numerical results.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LINEAGE = {"sample_id_sha256", "sprint_id_hash", "current_sample_id_sha256", "reference_sample_id_sha256",
           "positive_sample_id_sha256"}


def number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare_value(left, right, tolerance, path, out):
    """Collect (path, kind, absdiff) for each differing leaf."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key in LINEAGE:
                if left.get(key) != right.get(key):
                    out.append((path + key, "lineage", None))
                continue
            if key not in left or key not in right:
                out.append((path + key, "schema", None))
                continue
            compare_value(left[key], right[key], tolerance, path + key + ".", out)
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            out.append((path.rstrip("."), "value", None))
        for i, (a, b) in enumerate(zip(left, right)):
            compare_value(a, b, tolerance, path + f"[{i}].", out)
    elif number(left) and number(right):
        if type(left) is type(right) and left == right:
            return
        diff = abs(float(left) - float(right))
        out.append((path.rstrip("."), "tolerance" if math.isfinite(diff) and diff <= tolerance else "value", diff))
    elif left != right:
        out.append((path.rstrip("."), "value", None))


def compare_family(actual: list, expected: list, tolerance: float) -> dict:
    result = {"rows_reproduced": len(actual), "rows_reference": len(expected), "exact": 0, "tolerance": 0,
              "mismatch": 0, "rows_with_lineage_difference": 0, "max_abs_numeric_difference": 0.0,
              "first_mismatches": []}
    if len(actual) != len(expected):
        result["mismatch"] = max(len(actual), len(expected))
        result["first_mismatches"].append({"row": None, "field": "row_count"})
        return result
    for index, (left, right) in enumerate(zip(actual, expected)):
        diffs = []
        compare_value(left, right, tolerance, "", diffs)
        kinds = {kind for _, kind, _ in diffs}
        if "lineage" in kinds:
            result["rows_with_lineage_difference"] += 1
        numeric = [d for _, kind, d in diffs if d is not None]
        if numeric:
            result["max_abs_numeric_difference"] = max(result["max_abs_numeric_difference"], max(numeric))
        if kinds & {"value", "schema"}:
            result["mismatch"] += 1
            if len(result["first_mismatches"]) < 10:
                result["first_mismatches"].extend({"row": index, "field": p, "kind": k}
                                                  for p, k, _ in diffs if k in ("value", "schema"))
                result["first_mismatches"] = result["first_mismatches"][:10]
        elif "tolerance" in kinds:
            result["tolerance"] += 1
        else:
            result["exact"] += 1
    return result


def compare(actual_dir: Path, expected_dir: Path, tolerance: float) -> dict:
    report = {}
    names = sorted({p.stem for p in Path(expected_dir).glob("*.json")} | {p.stem for p in Path(actual_dir).glob("*.json")})
    for name in names:
        a, e = Path(actual_dir) / (name + ".json"), Path(expected_dir) / (name + ".json")
        if name in ("RUN_REPORT", "NOTES"):
            continue
        if not a.is_file() or not e.is_file():
            report[name] = {"status": "missing_reproduced" if not a.is_file() else "missing_reference"}
            continue
        result = compare_family(json.loads(a.read_text()), json.loads(e.read_text()), tolerance)
        result["byte_identical_file"] = a.read_bytes() == e.read_bytes()
        result["status"] = "pass" if result["mismatch"] == 0 else "fail"
        report[name] = result
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = compare(args.reproduced, args.reference, args.tolerance)
    print(f"{'family':48} {'rows':>6} {'exact':>6} {'tol':>5} {'mism':>5} {'lineage':>7}  status")
    for name, r in report.items():
        if "rows_reproduced" not in r:
            print(f"{name:48} {r['status']}")
            continue
        print(f"{name:48} {r['rows_reproduced']:6} {r['exact']:6} {r['tolerance']:5} {r['mismatch']:5} "
              f"{r['rows_with_lineage_difference']:7}  {r['status']}{' (byte-identical)' if r['byte_identical_file'] else ''}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    raise SystemExit(0 if all(r.get("status") == "pass" for r in report.values()) else 1)


if __name__ == "__main__":
    main()
