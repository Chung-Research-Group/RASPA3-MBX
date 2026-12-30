"""Compare a continuous fixed-N water window with two restart segments.

Run with: python verify_water_checkpoint.py FULL FIRST RESUMED
Use the same inputs, executable and environment in three separate directories.
Set RASPA_WT_SAVE=1 for all, RASPA_WT_STOP_AFTER for FIRST (expect exit 75),
and RASPA_WT_RESUME=<path to FIRST/window-....bin> for RESUMED.
"""
import argparse
import csv
import math
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(root, name):
    with (root / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_marker(root, total, row):
    """Validate the seal of the last complete cycle of this segment."""
    path = root / f"window-{total:012d}.bin"
    check(path.stat().st_size >= 128, f"{path} is incomplete")
    marker = path.with_suffix(".bin.ok")
    stage, cycles, steps, n, lo, hi, count = map(int, marker.read_text().split())
    check(n == lo == hi == int(row["N"]), f"Population mismatch in {marker}")
    check(stage == (row["phase"] == "prod") and cycles == int(row["cycle"]) and count == total and steps > 0,
          f"Stage or counter mismatch in {marker}")
    return steps


def compare(full, first, resumed):
    name = "water-tmmc.csv"
    ref, a, b = (rows(root, name) for root in (full, first, resumed))
    check(a and b and len(ref) == len(a) + len(b), "Expected two nonempty, consecutive segments")
    check_marker(first, len(a), a[-1])
    check(check_marker(resumed, len(ref), b[-1]) == check_marker(full, len(ref), ref[-1]), "Step count changed")
    check(len({row["N"] for row in ref}) == 1, "Expected a fixed-N window")
    energy_error = 0.0
    fields = {"water-tmmc.csv": ["phase", "cycle", "N"],
              "uff-hmc.csv": ["phase", "cycle", "N", "MD_steps", "dt_fs", "attempt", "keep", "overlap"]}
    if (full / "uff-cell.csv").exists():
        fields["uff-cell.csv"] = ["phase", "cycle", "N", "accepted", "mode", "valid"]
    for file, columns in fields.items():
        continuous = rows(full, file)
        combined = rows(first, file) + rows(resumed, file)
        check(continuous and len(continuous) == len(combined), f"{file} row count mismatch")
        for index, (x, y) in enumerate(zip(continuous, combined), 1):
            for field in columns:
                check(x[field] == y[field], f"{file} row {index} differs in {field}")
            if file == name:
                for field in ("U_kcal_mol", "host_kcal_mol", "hgLJ_kcal_mol", "MBX_kcal_mol", "tail_kcal_mol"):
                    delta = abs(float(x[field]) - float(y[field]))
                    check(math.isfinite(delta) and delta < 1e-6, f"{field} mismatch at cycle {index}")
                    energy_error = max(energy_error, delta)
                check(abs(float(x["volume_A3"]) - float(y["volume_A3"])) < 1e-7, f"Volume mismatch at {index}")
    print(f"{len(ref)} cycles, maximum absolute energy difference {energy_error:.4g} kcal/mol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("resumed", type=Path)
    compare(**vars(parser.parse_args()))
