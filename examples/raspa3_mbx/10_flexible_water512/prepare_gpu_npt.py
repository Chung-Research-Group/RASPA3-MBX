"""Prepare an editable flexible MB-pol W512 NPT GPU input with an SPC/E proposal potential."""
import argparse
import json
from pathlib import Path
import shutil


SWITCHES = {
    "electrostatics": ("MBXGPUFlexibleWaterElectrostatics", "MBXUseGPUPME"),
    "dimer-cache": ("MBXAcceptedDimerCache", "MBXGPUAcceptedDimerCache", "MBXGPUDimerList", "MBXGPUFusedDimerRows"),
    "trimers": ("MBXWaterTrimerCache", "MBXGPUWaterTrimers", "MBXWaterTrimerIncidentList", "MBXGPUWaterTrimerParallelPIP"),
    "real-dispersion": ("MBXLocalRealSpaceDispersion", "MBXGPULocalRealSpaceDispersion"),
    "reciprocal-dispersion": ("MBXGPUReciprocalDispersion",),
    "packed-results": ("MBXGPUPackedTermResults",),
    "pressure-virial": ("MBXGPUFlexibleWaterPressureVirial",),
    "delayed-acceptance": ("MBXDelayedAcceptance",),
    "checkpoint-cache": ("MBXKeepCacheOnCheckpointWrite",),
    "buffered-log": ("MBXBufferedEnergyLog",),
}


def prepare(source, destination, equilibration=1, production=5, disabled=()):
    deck = json.loads((source / "simulation.json").read_text(encoding="utf-8"))
    ff = json.loads((source / "force_field.json").read_text(encoding="utf-8"))
    deck.update(NumberOfEquilibrationCycles=equilibration, NumberOfProductionCycles=production,
                WriteRestartEvery=500, WriteBinaryRestartEvery=1000, PrintEvery=10,
                NumberOfBlocks=min(production, 5), OptimizeMCMovesEvery=50)
    system = deck["Systems"][0]
    system.update(UseMBX=True, MBXFlexibleWater=True, MBXGPUFlexibleWaterElectrostatics=True,
                  MBXUseGPUPME=True, MBXLocalWaterClusters=True, MBXLocalMonomerEnergy=False,
                  MBXReuseStateEnergy=True, MBXAcceptedDimerCache=True, MBXGPUAcceptedDimerCache=True,
                  MBXGPUDimerList=True, MBXGPUFusedDimerRows=True,
                  MBXWaterTrimerCache=True, MBXGPUWaterTrimers=True, MBXWaterTrimerIncidentList=True,
                  MBXGPUWaterTrimerParallelPIP=True, MBXLocalRealSpaceDispersion=True,
                  MBXGPULocalRealSpaceDispersion=True, MBXGPUReciprocalDispersion=True,
                  MBXGPUPackedTermResults=True, MBXGPUFlexibleWaterPressureVirial=True,
                  MBXDelayedAcceptance=True, MBXCBMCBlockLength=0, ChargeMethod="Ewald",
                  PrintEnergyTerms=True, MBXBufferedEnergyLog=True, MBXKeepCacheOnCheckpointWrite=True,
                  VolumeMoveProbability=0.002, ExternalPressure=100000.0, ExternalTemperature=298.0,
                  MBXPerformanceSummary=True)
    for feature in disabled:
        for key in SWITCHES[feature]:
            system[key] = False
    if set(disabled).intersection(("dimer-cache", "trimers", "real-dispersion", "reciprocal-dispersion")):
        system["MBXGPUPackedTermResults"] = False
    deck["Components"][0].update(TranslationProbability=1.0, RotationProbability=1.0,
                                  BeadDisplacementProbability=1.0, ReinsertionProbability=0.0)
    ff.update(CutOffVDW=10.0, CutOffCoulomb=10.0, TailCorrections=False)
    for atom in ff["PseudoAtoms"]:
        atom["charge"] = {"Ow": -0.8476, "Hw": 0.4238}[atom["name"]]
    for interaction in ff["SelfInteractions"]:
        if interaction["name"] == "Ow":
            interaction["parameters"] = [78.2, 3.166]
    inputs = [source / name for name in ("h2o.json", "mbx.json", "start.json")]
    for item in inputs:
        if not item.is_file():
            raise FileNotFoundError(item)
    destination.mkdir(parents=True, exist_ok=False)
    for item in inputs:
        shutil.copy2(item, destination / item.name)
    for name, contents in (("simulation.json", deck), ("force_field.json", ff)):
        (destination / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new run directory")
    parser.add_argument("--equilibration", type=int, default=1)
    parser.add_argument("--production", type=int, default=5)
    parser.add_argument("--disable", choices=SWITCHES, nargs="+", default=[], help="turn off the named features")
    args = parser.parse_args()
    if args.equilibration < 0 or args.production < 1:
        parser.error("equilibration must be nonnegative and production must be positive")
    prepare(Path(__file__).resolve().parent, args.destination, args.equilibration, args.production, args.disable)