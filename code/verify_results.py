"""Check a finished run against the reference run's file hashes.

    python verify_results.py [--root ..]

Expected paths are relative to the package root and cover results/ (primary),
results_bot_included/ (sensitivity S0) and their extra/ analyses.

On the reference platform every listed file should match byte for byte. On
other platforms, model-based and resampled values may differ in the last
digits; use compare_results.py with a reference results folder to see whether
those differences stay within numerical tolerance. Standard library only.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=HERE.parent, help="package root containing results/ and results_bot_included/")
    a = p.parse_args()
    expected = json.loads((HERE / "expected_results_sha256.json").read_text())["files"]
    same, differ, missing = [], [], []
    for name, digest in sorted(expected.items()):
        path = a.root / name
        if not path.is_file():
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            same.append(name)
        else:
            differ.append(name)
    print(f"{len(same)} identical, {len(differ)} different, {len(missing)} missing (of {len(expected)})")
    for name in differ:
        print("  different:", name)
    for name in missing:
        print("  missing:", name)
    raise SystemExit(0 if not differ and not missing else 1)


if __name__ == "__main__":
    main()
