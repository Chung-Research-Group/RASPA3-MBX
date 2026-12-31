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


TERMS = ["MBX_" + name + "_kcal_mol" for name in ("1B","2B","3B","4B","disp","perm","ind")]
FIELDS = ["MBX_" + name + "_kcal_mol" for name in
          ("perm_hw", "perm_ww", "ind_host_field", "ind_water_field", "ind_solver")]


def check_components(row):
    """All terms are extensive energies of the retained state, in kcal/mol."""
    total = float(row["MBX_kcal_mol"])
    terms = [float(row[key]) for key in TERMS]
    error = total - math.fsum(terms)
    check(all(map(math.isfinite, terms)) and terms[0] == 0, "Invalid rigid-water terms")
    check(abs(error) < 1e-6 and abs(error - float(row["MBX_residual_kcal_mol"])) < 1e-8,
          f"MBX decomposition at {row['phase']} cycle {row['cycle']}: {error}")
    check(row["field_split_valid"] in ("0", "1"), "Missing field status")
    if row["field_split_valid"] == "1":
        parts = [float(row[key]) for key in FIELDS]
        check(all(map(math.isfinite, parts)), "Nonfinite field components")
        check(abs(sum(parts[:2]) - terms[-2]) < 1e-8, "Permanent field sum")
        check(abs(sum(parts[2:]) - terms[-1]) < 1e-8, "Induction field sum")
    else:
        check(all(row[key] == "" for key in FIELDS), "Unavailable contributions must be blank")
    if int(row["N"]) == 0:
        check(all(x == 0.0 for x in terms), "Nonzero empty-cell MBX term")
    return abs(error)


def compare(full, first, resumed):
    name = "water-tmmc.csv"
    ref, a, b = (rows(root, name) for root in (full, first, resumed))
    check(a and b and len(ref) == len(a) + len(b), "Expected two nonempty, consecutive segments")
    check_marker(first, len(a), a[-1])
    check(check_marker(resumed, len(ref), b[-1]) == check_marker(full, len(ref), ref[-1]), "Step count changed")
    check(len({row["N"] for row in ref}) == 1, "Expected a fixed-N window")
    closure = max(check_components(row) for row in ref + a + b)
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
                check(x["field_split_valid"] == y["field_split_valid"], "Field availability changed")
                energies = ["U_kcal_mol", "host_kcal_mol", "hgLJ_kcal_mol", "MBX_kcal_mol", "tail_kcal_mol"]
                for field in energies + TERMS + (FIELDS if x["field_split_valid"] == "1" else []):
                    delta = abs(float(x[field]) - float(y[field]))
                    check(math.isfinite(delta) and delta < 1e-6, f"{field} mismatch at cycle {index}")
                    energy_error = max(energy_error, delta)
                check(abs(float(x["volume_A3"]) - float(y["volume_A3"])) < 1e-7, f"Volume mismatch at {index}")
    print(f"{len(ref)} cycles, maximum absolute energy difference {energy_error:.4g} kcal/mol, closure {closure:.4g} kcal/mol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("resumed", type=Path)
    compare(**vars(parser.parse_args()))
