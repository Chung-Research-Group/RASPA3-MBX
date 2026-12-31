"""The MBX settings in effect for representative systems, against the record in effective_settings.json.

Run with the program as its argument. The systems run on the CPU (MBXDevice CPU), so the record does not depend
on the machine or on the build. The record is the execution report that the program writes: every switch after
the acceleration plan and the reader have had their say.

On a machine with a device, compare two programs (for example before and after a change of the plan) with

    MBX_GPU_ELECTROSTATICS=1 MBX_GPU_FRAMEWORK_FIELD=1 python verify_effective_settings.py PROGRAM --auto-device

and a diff of the two outputs. With --autotune the systems run with MBXAcceleration AutoTune instead, and the
output is what the pilot considered: its candidates with their stage, their options and the reason of an
exclusion, without the timings and without the selection, which depends on them.

A change that is meant to alter a setting is recorded with --write, and the change of the record is reviewed
with it. A change that is not meant to alter one must leave this test passing.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import verify_bulk_mixture
import verify_bulk_water_size

RECORD = Path(__file__).with_name("effective_settings.json")
# Counters, timings and diagnostics of the run in the execution report: not settings.
NOT_SETTINGS = {"MBXLifetimeDiagnostics", "MBXNativeClusterTotals", "MBXGPUPackedTermCalls",
                "MBXAutoTuneStartupSeconds", "MBXNumericalDiagnostics", "TMMCRunTotals", "MBXAutoTune"}


def mixture(names, *, host=False, exchange=False):
    def make(case):
        verify_bulk_mixture.prepare(case, names, host, 0., True, 0, exchange)
    return make


def flexible_water(case):
    verify_bulk_water_size.prepare(case, 8, True, False, 1, 7312)


# name, how to make the input, and the options of the system besides the policy
CASES = [
    ("rigid bulk water", mixture(["h2o"]), {}),
    ("rigid bulk water, swap moves", mixture(["h2o"], exchange=True), {}),
    ("rigid bulk water, caches off", mixture(["h2o"]), {"MBXCache": "Off"}),
    ("flexible bulk water", flexible_water, {"MBXFlexibleWater": True}),
    # (without swap moves: the force field of the fixture has no trial pairs with the framework)
    ("water in a framework", mixture(["h2o"], host=True), {}),
    ("carbon dioxide in a framework", mixture(["co2"], host=True), {}),
    ("water and carbon dioxide in a framework", mixture(["h2o", "co2"], host=True), {}),
    ("bulk carbon dioxide", mixture(["co2"]), {}),
]


def report(binary, root, name, make, options, device, policy="Auto"):
    """The execution report of one system."""
    case = root / name.replace(" ", "_").replace(",", "")
    make(case)
    deck = json.loads((case / "simulation.json").read_text(encoding="utf-8"))
    deck.update(NumberOfInitializationCycles=0, NumberOfEquilibrationCycles=0, NumberOfProductionCycles=1,
                PrintEvery=1)
    deck.pop("WriteBinaryRestartEvery", None)
    system, = deck["Systems"]
    for key in list(system):
        if (key.startswith("MBX") and key != "MBXSettingsFile") or key in ("TrackMBXInductionFraction",
                                                                             "PrintEnergyTerms"):
            del system[key]
    system.update(MBXAcceleration=policy, **options)
    if device:
        system["MBXDevice"] = device
    (case / "simulation.json").write_text(json.dumps(deck, indent=2) + "\n", encoding="utf-8")
    # (for the record nothing of the environment selects a device route; a comparison of two programs on a
    # machine with a device keeps the MBX_GPU_ variables of the caller)
    dropped = ("RASPA_MBX_", "MBX_") if device else ("RASPA_MBX_",)
    env = {k: v for k, v in os.environ.items() if not k.startswith(dropped)}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RASPA_DIR=str(case),
               RASPA_MBX_STEPS_PER_CYCLE="1")
    result = subprocess.run([binary], cwd=case, env=env, capture_output=True, text=True)
    assert result.returncode == 0, (name, (result.stderr + result.stdout)[-3000:])
    written, = (case / "output").glob("output*.json")
    return json.loads(written.read_text(encoding="utf-8"))["output"]


def settings(binary, root, name, make, options, device):
    output = report(binary, root, name, make, options, device)
    record = {key: value for key, value in output["MBXMCExecution"].items() if key not in NOT_SETTINGS}
    for key in ("MBXPolarization", "mbxMutualInduction"):
        record[key] = output[key]
    return record


def pilot(binary, root, name, make, options):
    """What the AutoTune pilot considered for one system, without what depends on a timing."""
    tune = report(binary, root, name, make, options, None, "AutoTune")["MBXMCExecution"].get("MBXAutoTune", {})
    considered = [{key: candidate.get(key) for key in ("stage", "name", "overrides", "exclusion")}
                  for candidate in tune.get("candidates", [])]
    return {"status": tune.get("status"), "reason": tune.get("reason"), "candidates": considered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--write", action="store_true", help="replace the record instead of comparing with it")
    parser.add_argument("--auto-device", action="store_true",
                        help="leave MBXDevice to Auto, keep the MBX_GPU_ variables of the environment and print "
                             "the settings: for a comparison of two programs on one machine, not for the record")
    parser.add_argument("--autotune", action="store_true",
                        help="run with MBXAcceleration AutoTune on the device of the machine and print the "
                             "candidates of the pilot: for a comparison of two programs on one machine")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if args.autotune:
        with tempfile.TemporaryDirectory() as directory:
            found = {name: pilot(binary, Path(directory), name, make, options) for name, make, options in CASES}
        sys.stdout.write(json.dumps(found, indent=1, sort_keys=True) + "\n")
        return
    with tempfile.TemporaryDirectory() as directory:
        found = {name: settings(binary, Path(directory), name, make, options, None if args.auto_device else "CPU")
                 for name, make, options in CASES}
    text = json.dumps(found, indent=1, sort_keys=True) + "\n"
    if args.auto_device:
        sys.stdout.write(text)
        return
    if args.write:
        RECORD.write_text(text, encoding="utf-8")
        print(f"Recorded {sum(map(len, found.values()))} settings of {len(found)} systems")
        return
    recorded = json.loads(RECORD.read_text(encoding="utf-8"))
    different = []
    for name in sorted(recorded.keys() | found.keys()):
        before, after = recorded.get(name, {}), found.get(name, {})
        for key in sorted(before.keys() | after.keys()):
            if before.get(key, "(absent)") != after.get(key, "(absent)"):
                different.append(f"{name}: {key}: {before.get(key, '(absent)')!r} -> {after.get(key, '(absent)')!r}")
    assert not different, "The settings in effect changed:\n" + "\n".join(different)
    print(f"PASS: {sum(map(len, found.values()))} settings of {len(found)} systems as recorded")


if __name__ == "__main__":
    main()
