"""Probe charge–dipole damping at fixed coordinates. Add --cuda for CPU/GPU parity."""

import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from verify_bulk_mixture import prepare, read, write

DONOR = "THOLE_CD_V1 2 1 0.47928223617226895\n0 0.8\n"


def evaluate(binary, case, flag, *, donors=DONOR, error=None, cuda=False, far=False):
    deck = prepare(case, ["h2o"], True, 0., True, 0, False)
    deck["SimulationType"] = "EnergyEvaluation"
    system, = deck["Systems"]
    for key in list(system):
        if key.startswith("MBX") and key not in ("MBXCacheFrameworkField", "MBXSettingsFile"):
            del system[key]
    system.update(MBXUseGPUPME=cuda, MBXMutualInduction=True)
    system.pop("TrackMBXInductionFraction")
    write(case / "simulation.json", deck)
    settings = read(case / "mbx.json")
    settings["MBX"].update(realspace_cutoff=9., dipole_tolerance=1.e-22)
    write(case / "mbx.json", settings)
    # Synthetic positive charge at (7, 7, 7). Put its nearest water oxygen 1.65 A away.
    if not far:
        positions = read(case / "start.json")
        for point in positions["h2o"][:3]:
            for axis, delta in enumerate((-1.35, -3., -4.)):
                point[axis] += delta
        write(case / "start.json", positions)
    (case / "sites.txt").write_text(donors)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RASPA_MBX_", "MBX_GPU_"))}
    env.update(OMP_NUM_THREADS="1", RASPA_MBX_CACHE_STATS="1",
               MBX_GPU_ELECTROSTATICS=str(int(cuda)), MBX_GPU_FRAMEWORK_FIELD=str(int(cuda)),
               RASPA_MBX_HOST_THOLE_SITES="sites.txt")
    if flag is not None:
        env["RASPA_MBX_HOST_THOLE_CD"] = flag
    result = subprocess.run([binary], env=env, cwd=case, text=True, capture_output=True)
    log = result.stdout + result.stderr
    if error:
        assert result.returncode and error in log, log[-1400:]
        return
    assert result.returncode == 0, log[-1400:]
    if cuda:
        assert re.search(r"\bframework_water_exact=[1-9]", log), log[-1400:]
    system, = read(case / "output/energy_evaluation.json")["systems"]
    return system["mbxRawEnergyTerms [kcal/mol]"]


def compare(a, b, keys):
    for key in keys:
        assert math.isclose(a[key], b[key], rel_tol=1.e-11, abs_tol=1.e-8), (key, a, b)


def check(binary, root, cuda):
    default = evaluate(binary, root / "default", None)
    off = evaluate(binary, root / "off", "0", donors="ignored")
    compare(default, off, default)
    on = evaluate(binary, root / "on", "1")
    changed = {"directPolarization", "inducedElectrostatics", "mutualInduction"}
    compare(off, on, off.keys() - changed)
    for term in ("directPolarization", "inducedElectrostatics"):
        assert abs(off[term] - on[term]) > 1.e-5, (term, off, on)
    far = evaluate(binary, root / "far", "0", far=True)
    compare(far, evaluate(binary, root / "far-on", "1", far=True), far)
    evaluate(binary, root / "duplicate", "1", donors=DONOR.replace("2 1 ", "2 2 ") + "0 0.8\n",
             error="Invalid Thole CD donor index or charge")
    evaluate(binary, root / "wrong-charge", "1", donors=DONOR.replace("0 0.8", "0 0.6"),
             error="Wrong donor order or charge")
    if cuda:
        compare(on, evaluate(binary, root / "gpu", "1", cuda=True), on)
    print("PASS: default, disabled, near/far field, donor guards" + (", GPU" if cuda else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(args.binary.resolve(strict=True), Path(directory), args.cuda)
