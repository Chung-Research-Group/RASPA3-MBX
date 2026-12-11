# Flexible MB-pol water in the canonical ensemble

This input starts from the same 512-water configuration as `8_gpu_water512`, at 298 K and fixed volume. The starting geometry is rigid. Cartesian displacements of individual atoms allow both O–H distances and the H–O–H angle to fluctuate. Whole-molecule translations and rotations sample intermolecular configurations. MBX evaluates the full potential, including the geometry-dependent one-body energy. The classical bond and bend coefficients and the intermolecular Lennard-Jones parameters and charges are zero.

Run `sh run.sh` in a copy of this directory with `RASPA3_EXECUTABLE` set to the MBX-enabled executable. The shipped three cycles check the input. Increase equilibration and production separately for a property estimate, and measure the sampling uncertainty for each observable. A coordinate restart from rigid water supplies initial coordinates. A flexible restart preserves all three positions per molecule in O,H,H order. Keep the matching periodic cell and make each molecule whole across periodic boundaries before importing external coordinates.

The `MBXFlexibleWater` system option selects classical nuclear Monte Carlo for flexible MB-pol. For a physical-time trajectory the MBX project also supplies LAMMPS inputs in `plugins/lammps/examples/512h2o`.

The real-space, cluster, and PME parameters in this example follow the MBX 512-water LAMMPS input, with a dipole convergence tolerance of 1e-9. To check flexible energies against an installed MBX shared library, run from the RASPA3 repository root.

~~~sh
python3 tests/mbx-tests/verify_flexible_water.py /path/to/raspa3 --library /path/to/libmbx.so
~~~
