#!/usr/bin/env python3
"""Run the same systems with several RASPA3-MBX programs and compare what they did.

For a change that is meant to leave results as they are (the acceleration plan, the input reader, the AutoTune
pilot), built before and after. Every program runs the same input with the same random seed, and three things are
compared with the first program, the reference:

  settings   the execution report MBXMCExecution: what the plan and the reader resolved for the run
  results    the energies at the end of the run, the recomputed energies, the drift, the MBX terms, and the
             counts of the Monte Carlo moves
  pilot      with MBXAcceleration AutoTune: the candidates that the pilot considered, with their stage, their
             options and the reason of an exclusion. Timings and the selection are left out.

Systems: the small representative systems of tests/mbx-tests/verify_effective_settings.py (--repo), and prepared
run directories (--input DIR, a directory with simulation.json as it is submitted; only the numbers of cycles are
changed). The programs find the device of the machine themselves; --device cpu keeps the built-in systems on the
CPU.

A device does not add in one fixed order everywhere. Two runs of ONE program can then differ in the last digits,
and a Monte Carlo run can take another path after that. --repeat 2 runs every program twice: the difference between
the two runs of the reference is what a difference between programs is measured against.

  compare_programs.py --repo RASPA3-MBX --repeat 2 --out parity main=/path/a/raspa3 pr15=/path/b/raspa3 pr16=/path/c/raspa3

Exit status 0: nothing differs beyond the reference's own run-to-run difference. 1: something does. 2: usage.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Parts of the execution report that are counters or timings of the run, not settings.
NOT_SETTINGS = {"MBXLifetimeDiagnostics", "MBXNativeClusterTotals", "MBXGPUPackedTermCalls",
                "MBXAutoTuneStartupSeconds", "MBXNumericalDiagnostics", "TMMCRunTotals", "MBXAutoTune"}
# Entries that a program after the change writes and the reference does not have: reported, not counted.
NEW_ENTRIES = {"MBXNoDedicatedRoute", "MBXSwitchesLeftOff"}
RESULTS = ("runningEnergies", "recomputedEnergies", "drift", "mbxRawEnergyTerms [kcal/mol]", "pressureEstimator")
CYCLES = ("NumberOfInitializationCycles", "NumberOfEquilibrationCycles", "NumberOfProductionCycles")


def builtin_cases(repo):
    tests = Path(repo) / "tests" / "mbx-tests"
    if not (tests / "verify_effective_settings.py").is_file():
        sys.exit(f"{tests}/verify_effective_settings.py not found: --repo needs a checkout that has it")
    sys.path.insert(0, str(tests))
    import verify_effective_settings
    return verify_effective_settings.CASES


def prepare_builtin(case, make, options, policy, device, cycles):
    make(case)
    deck = json.loads((case / "simulation.json").read_text(encoding="utf-8"))
    deck.update(NumberOfInitializationCycles=0, NumberOfEquilibrationCycles=0, NumberOfProductionCycles=cycles,
                PrintEvery=max(1, cycles))
    deck.pop("WriteBinaryRestartEvery", None)
    system, = deck["Systems"]
    for key in list(system):
        if (key.startswith("MBX") and key != "MBXSettingsFile") or key in ("TrackMBXInductionFraction",
                                                                             "PrintEnergyTerms"):
            del system[key]
    system.update(MBXAcceleration=policy, **options)
    if device == "cpu":
        system["MBXDevice"] = "CPU"
    (case / "simulation.json").write_text(json.dumps(deck, indent=2) + "\n", encoding="utf-8")


def prepare_input(case, source, policy, cycles):
    shutil.copytree(source, case, symlinks=True)
    # (reports of an earlier run would be read as this run's)
    for old in list((case / "output").glob("output*.json")) + list((case / "output").glob("output*.txt")):
        old.unlink()
    path = case / "simulation.json"
    deck = json.loads(path.read_text(encoding="utf-8"))
    deck.update(NumberOfInitializationCycles=0, NumberOfEquilibrationCycles=0, NumberOfProductionCycles=cycles)
    if policy:
        for system in deck["Systems"]:
            if "MBXAcceleration" in system or "MBXSettingsFile" in system:
                system["MBXAcceleration"] = policy
    path.write_text(json.dumps(deck, indent=2) + "\n", encoding="utf-8")


def run(program, case, env, builtin):
    """Run one program in a prepared directory; what the run left, per system."""
    environment = dict(os.environ)
    if builtin:
        # as tests/mbx-tests/verify_effective_settings.py runs them: one thread, one MC step per cycle
        environment = {k: v for k, v in environment.items() if not k.startswith("RASPA_MBX_")}
        environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RASPA_DIR=str(case),
                           RASPA_MBX_STEPS_PER_CYCLE="1")
    environment.update(env)
    result = subprocess.run([str(program)], cwd=case, env=environment, capture_output=True, text=True)
    (case / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (case / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        lines = [line for line in (result.stderr + "\n" + result.stdout).splitlines() if line.strip()]
        return {"refused": lines[-1][:400] if lines else f"exit status {result.returncode}"}
    found = {}
    for written in sorted((case / "output").glob("output*.json")):
        output = json.loads(written.read_text(encoding="utf-8"))["output"]
        execution = output.get("MBXMCExecution", {})
        tune = execution.get("MBXAutoTune") or {}
        record = {key: value for key, value in execution.items() if key not in NOT_SETTINGS}
        for key in ("MBXPolarization", "mbxMutualInduction"):
            if key in output:
                record[key] = output[key]
        found[written.name] = {
            "settings": record,
            "results": {key: output[key] for key in RESULTS if key in output},
            "moves": output.get("MCMoveStatistics"),
            "pilot": {"status": tune.get("status"), "reason": tune.get("reason"),
                      "candidates": [{key: candidate.get(key) for key in ("stage", "name", "overrides", "exclusion")}
                                     for candidate in tune.get("candidates", [])]},
        }
    return found if found else {"refused": "the run wrote no output*.json"}


def numbers(a, b, path=""):
    """Largest absolute and relative difference between two nested values, and where; other leaves by equality."""
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if isinstance(a, dict) and isinstance(b, dict):
            worst = (0.0, 0.0, "")
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    return (math.inf, math.inf, f"{path}/{key} (in one only)")
                worst = max(worst, numbers(a[key], b[key], f"{path}/{key}"))
            return worst
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return (math.inf, math.inf, f"{path} (length)")
            worst = (0.0, 0.0, "")
            for index, (x, y) in enumerate(zip(a, b)):
                worst = max(worst, numbers(x, y, f"{path}[{index}]"))
            return worst
        return (0.0, 0.0, "") if a == b else (math.inf, math.inf, f"{path} ({a!r} | {b!r})")
    if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        return (0.0, 0.0, "")
    difference = abs(a - b)
    # (an absolute floor, so that two values next to zero are not a relative difference of one)
    return (difference, difference / max(abs(a), abs(b), 1.0e-9), path)


def settings_difference(reference, other):
    changed = {key: (reference.get(key, "<absent>"), other.get(key, "<absent>"))
               for key in sorted(set(reference) | set(other))
               if reference.get(key, "<absent>") != other.get(key, "<absent>") and key not in NEW_ENTRIES}
    new = sorted(key for key in NEW_ENTRIES if key in other and key not in reference)
    return changed, new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("programs", nargs="+", metavar="LABEL=PROGRAM", help="the first one is the reference")
    parser.add_argument("--repo", type=Path, help="a checkout with tests/mbx-tests/verify_effective_settings.py: "
                                                    "runs its representative systems")
    parser.add_argument("--cases", nargs="*", help="names of built-in systems to run (default: all)")
    parser.add_argument("--input", type=Path, action="append", default=[], metavar="DIR",
                        help="a prepared run directory with simulation.json (repeatable)")
    parser.add_argument("--cycles", type=int, default=20, help="production cycles of every run (default 20); "
                                                               "initialization and equilibration are set to 0")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto",
                        help="built-in systems: leave the device to the program (auto) or set MBXDevice CPU")
    parser.add_argument("--repeat", type=int, default=1, help="runs of every program per system (2 on a device)")
    parser.add_argument("--no-pilot", action="store_true", help="skip the AutoTune runs")
    parser.add_argument("--pilot-inputs", action="store_true",
                        help="also run the --input directories with MBXAcceleration AutoTune")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="relative difference of a result that still counts as the same (default 0: equal, "
                             "or within the reference's own run-to-run difference)")
    parser.add_argument("--setenv", action="append", default=[], metavar="LABEL:NAME=VALUE",
                        help="an environment variable for one program, e.g. its library path (repeatable)")
    parser.add_argument("--out", type=Path, help="keep the run directories and write verdict.json there")
    args = parser.parse_args()

    programs, environments = [], {}
    for item in args.programs:
        label, _, path = item.partition("=")
        if not path:
            parser.error(f"'{item}' is not LABEL=PROGRAM")
        programs.append((label, Path(path).resolve(strict=True)))
        environments[label] = {}
    for item in args.setenv:
        label, _, assignment = item.partition(":")
        name, _, value = assignment.partition("=")
        if label not in environments or not name:
            parser.error(f"'{item}' is not LABEL:NAME=VALUE for a program of this call")
        environments[label][name] = value
    if not args.repo and not args.input:
        parser.error("nothing to run: give --repo, --input or both")

    # (name, how to prepare a directory for a policy, built-in?, policies to run)
    systems = []
    if args.repo:
        for name, make, options in builtin_cases(args.repo):
            if args.cases and name not in args.cases:
                continue
            systems.append((name, lambda case, policy, make=make, options=options: prepare_builtin(
                case, make, options, policy, args.device, args.cycles), True,
                ["Auto"] + ([] if args.no_pilot else ["AutoTune"])))
    for source in args.input:
        source = source.resolve(strict=True)
        systems.append((f"input {source.name}", lambda case, policy, source=source: prepare_input(
            case, source, None if policy == "as submitted" else policy, args.cycles), False,
            ["as submitted"] + (["AutoTune"] if args.pilot_inputs and not args.no_pilot else [])))

    root = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="compare-programs-"))
    root.mkdir(parents=True, exist_ok=True)
    reference_label = programs[0][0]
    verdict, different, on_device = [], 0, 0
    for name, prepare, builtin, policies in systems:
        for policy in policies:
            pilot_run = policy == "AutoTune"
            runs = {}
            for label, program in programs:
                for repeat in range(args.repeat):
                    case = root / name.replace(" ", "_").replace(",", "") / policy.replace(" ", "_") / label / str(repeat)
                    if case.exists():
                        shutil.rmtree(case)
                    case.parent.mkdir(parents=True, exist_ok=True)
                    prepare(case, policy)
                    runs[label, repeat] = run(program, case, environments[label], builtin)
            reference = runs[reference_label, 0]
            entry = {"system": name, "policy": policy, "programs": {}}
            # which route the reference took, and whether on the device: a comparison in which no system
            # runs on the device says nothing about the device
            routes = [] if "refused" in reference else [
                f"{record['settings'].get('MBXAccelerationPlan', 'no MBX')}"
                f"{' (device)' if record['settings'].get('MBXUseGPUPME') else ''}" for record in reference.values()]
            entry["route of the reference"] = routes
            on_device += any(route.endswith("(device)") for route in routes)
            # what the reference differs from itself by; a repeat of the reference that fails, or that does not
            # write what the first run wrote, is itself a finding
            noise = 0.0
            for repeat in range(1, args.repeat):
                again = runs[reference_label, repeat]
                broken = []
                if ("refused" in reference) != ("refused" in again) or (
                        "refused" in reference and reference["refused"] != again["refused"]):
                    broken.append(("run", f"first run: {reference.get('refused', 'ran')} | "
                                          f"run {repeat}: {again.get('refused', 'ran')}"))
                elif "refused" not in reference:
                    for output, record in reference.items():
                        if output not in again:
                            broken.append(("run", f"{output} is missing"))
                        elif not pilot_run:
                            for what in ("results", "moves"):
                                relative = numbers(record[what], again[output][what])[1]
                                if math.isinf(relative):
                                    broken.append((what, "another shape than in the first run"))
                                else:
                                    noise = max(noise, relative)
                if broken:
                    different += 1
                    entry["programs"][f"{reference_label} run {repeat}"] = {"different": broken, "note": ""}
            entry["reference run-to-run relative difference"] = noise
            for label, _ in programs[1:]:
                for repeat in range(args.repeat):
                    other = runs[label, repeat]
                    findings = []
                    if "refused" in reference or "refused" in other:
                        if reference.get("refused") != other.get("refused"):
                            findings.append(("run", f"reference: {reference.get('refused', 'ran')} | "
                                                    f"{label}: {other.get('refused', 'ran')}"))
                        note = "refused alike" if not findings else ""
                    else:
                        note = ""
                        for output, record in reference.items():
                            theirs = other.get(output)
                            if theirs is None:
                                findings.append(("run", f"{output} is missing"))
                                continue
                            if pilot_run:
                                if record["pilot"]["candidates"] != theirs["pilot"]["candidates"]:
                                    findings.append(("pilot", "the candidates differ"))
                                elif (record["pilot"]["status"], record["pilot"]["reason"]) != (
                                        theirs["pilot"]["status"], theirs["pilot"]["reason"]):
                                    note = "candidates the same; status or reason differs (can depend on timings)"
                                continue
                            changed, new = settings_difference(record["settings"], theirs["settings"])
                            for key, (was, now) in changed.items():
                                findings.append(("settings", f"{key}: {was!r} -> {now!r}"))
                            if new:
                                note = "new entries: " + ", ".join(new)
                            for what in ("results", "moves"):
                                absolute, relative, where = numbers(record[what], theirs[what])
                                if relative > max(args.tolerance, noise):
                                    findings.append((what, f"{where}: differs by {absolute:.3g} (relative {relative:.3g})"))
                                elif relative > 0:
                                    note = (note + "; " if note else "") + (
                                        f"{what} within the reference's own difference ({relative:.2g} <= {max(args.tolerance, noise):.2g})")
                    different += bool(findings)
                    entry["programs"][f"{label} run {repeat}"] = {"different": findings, "note": note}
            verdict.append(entry)
            print(f"--- {name} [{policy}]: " + ("; ".join(routes) if routes else f"refused: {reference['refused']}"))
            for key, value in entry["programs"].items():
                state = "DIFFERENT" if value["different"] else "same"
                print(f"{state:9s} {name} [{policy}] {key}" + (f"  ({value['note']})" if value["note"] else ""))
                for what, text in value["different"][:12]:
                    print(f"            {what}: {text}")
            if noise:
                print(f"          (reference run-to-run relative difference {noise:.3g})")
    summary = {"reference": reference_label, "programs": [label for label, _ in programs], "cycles": args.cycles,
               "repeat": args.repeat, "device": args.device, "different": different,
               "runs of the reference on the device": on_device, "systems": verdict}
    print(f"{'DIFFERENT' if different else 'SAME'}: {different} comparison(s) differ, of "
          f"{sum(len(e['programs']) for e in verdict)}; the reference ran on the device in {on_device} of "
          f"{len(verdict)} runs")
    if args.out:
        (root / "verdict.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"run directories and verdict.json are in {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
