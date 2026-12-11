"""Compare an isolated, flexible MB-pol trimer against a native MBX L-BFGS-B minimum."""
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    executable = Path(sys.argv[1]).resolve()
    fixture = Path(__file__).with_name("water_trimer_minimization")
    reference = json.loads((fixture / "reference.json").read_text())
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for path in fixture.glob("*.json"):
            if path.name != "reference.json":
                shutil.copy2(path, work)
        subprocess.run([str(executable)], cwd=work, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        result = json.loads((work / "output/minimization.s0.json").read_text())
    mbx = result["mbx"]
    if not result["converged"] or result["negativeModes"] != 0 or mbx["boundary"] != "Cluster":
        raise AssertionError("Expected a stable minimum of the isolated trimer")
    if not math.isclose(mbx["initialEnergyKcalPerMol"], reference["initial_energy"], rel_tol=0, abs_tol=1e-8):
        raise AssertionError("Initial geometry or Hamiltonian differs")
    if not math.isclose(mbx["energyKcalPerMol"], reference["final_energy"], rel_tol=0, abs_tol=1e-7):
        raise AssertionError("Final energy differs from native MBX")
    xyz, expected = result["atomPositions"], reference["coordinates"]
    if len(xyz) != 9 or len(expected) != 9:
        raise AssertionError("Expected nine real atoms")
    for i, j in itertools.combinations(range(9), 2):
        if not math.isclose(math.dist(xyz[i], xyz[j]), math.dist(expected[i], expected[j]), rel_tol=0, abs_tol=3e-4):
            raise AssertionError(f"Endpoint distance differs for atoms {i} and {j}")
    gradients = mbx["gradientsKcalPerMolAngstrom"]
    if len(gradients)!=9 or not all(len(g)==3 and all(math.isfinite(v) and abs(v) < 5e-5 for v in g) for g in gradients):
        raise AssertionError("Final Cartesian gradient exceeds the native reference tolerance")


if __name__ == "__main__":
    main()
