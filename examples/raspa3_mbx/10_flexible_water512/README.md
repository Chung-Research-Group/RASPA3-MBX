# Flexible MB-pol water

This input starts from the same 512-water configuration as `8_gpu_water512`, at 298 K and fixed volume. The starting geometry is rigid. Cartesian displacements of individual atoms allow both O–H distances and the H–O–H angle to fluctuate. Whole-molecule translations and rotations sample intermolecular configurations. MBX evaluates the full potential, including the geometry-dependent one-body energy. The classical bond and bend coefficients and the intermolecular Lennard-Jones parameters and charges are zero.

Run `sh run.sh` in a copy of this directory with `RASPA3_EXECUTABLE` set to the MBX-enabled executable. The shipped three cycles check the input. Increase equilibration and production separately for a property estimate, and measure the sampling uncertainty for each observable. A coordinate restart from rigid water supplies initial coordinates. A flexible restart preserves all three positions per molecule in O,H,H order. Keep the matching periodic cell and make each molecule whole across periodic boundaries before importing external coordinates.

The `MBXFlexibleWater` system option selects classical nuclear Monte Carlo for flexible MB-pol. For a physical-time trajectory the MBX project also supplies LAMMPS inputs in `plugins/lammps/examples/512h2o`.

For scalar GPU electrostatics, set `MBXGPUFlexibleWaterElectrostatics` and `MBXUseGPUPME` to `true` in the system entry and export `MBX_GPU_ELECTROSTATICS=1` before launching. Set `MBXLocalWaterClusters` to `true` for CPU updates of the affected dimers and trimers. The CUDA solver receives the site positions and charges of the current molecular geometry at each evaluation. CG uses the native MBX initial iterate and stopping criterion. With `MBXGPUInductionMolecularPCG`, the same initial dipoles are refined using a molecular block-Jacobi preconditioner built from the current geometry. PCG checks the squared residual of the full polarization equation at convergence. It supports up to 512 waters in an orthorhombic cell with sixth-order PME, standard MB-pol damping and CG mutual induction. Native MBX gradients supply the default pressure estimator. Use a coordinate restart to change electrostatics devices.

The real-space, cluster, and PME parameters in this example follow the MBX 512-water LAMMPS input, with a dipole convergence tolerance of 1e-9. To check flexible energies against an installed MBX shared library, run from the RASPA3 repository root.

~~~sh
python3 tests/mbx-tests/verify_flexible_water.py /path/to/raspa3 --library /path/to/libmbx.so
~~~

## GPU NPT input

Generate the input in a new directory. The example uses 298 K, 1 bar, one attempted molecular move per water per cycle on average, and a volume-move weight of 0.002 relative to each of translation, rotation and single-atom displacement.

~~~sh
python3 prepare_gpu_npt.py w512-npt --equilibration 10000 --production 10000
cd w512-npt
export RASPA_DIR="$PWD" MBX_GPU_ELECTROSTATICS=1 OMP_NUM_THREADS=32
raspa3
~~~

| Calculation | Systems[] switches enabled in the generated input |
| --- | --- |
| Two-body polynomials and accepted pair energies | `MBXAcceptedDimerCache`, `MBXGPUAcceptedDimerCache`, `MBXGPUDimerList`, `MBXGPUFusedDimerRows` |
| Three-body polynomials and accepted trimers | `MBXWaterTrimerCache`, `MBXWaterTrimerIncidentList`, `MBXGPUWaterTrimers`, `MBXGPUWaterTrimerParallelPIP` |
| Real-space and reciprocal-space dispersion | `MBXLocalRealSpaceDispersion`, `MBXGPULocalRealSpaceDispersion`, `MBXGPUReciprocalDispersion` |
| Single transfer of available dimer, trimer and dispersion results | `MBXGPUPackedTermResults` |
| Permanent electrostatics and mutual induction | `MBXGPUFlexibleWaterElectrostatics`, `MBXUseGPUPME`, `MBXGPUInductionMolecularPCG` |
| Isotropic molecular pressure | `MBXGPUFlexibleWaterPressureVirial` |
| Two-stage acceptance | `MBXDelayedAcceptance` |
| Live caches across checkpoint writes and buffered energy logging | `MBXKeepCacheOnCheckpointWrite`, `MBXBufferedEnergyLog`, `PrintEnergyTerms` |

Use `--disable` followed by one or more groups listed in `--help` to generate comparison runs. Use `--disable molecular-pcg` to select GPU CG with the same energy terms. Disabling GPU electrostatics also disables molecular PCG. The generated PCG input uses a squared residual tolerance of `1e-22`. Pass `--dipole-tolerance 1e-22` when timing the CG control at equal accuracy. On identical flexible W512 atomic displacements, the maximum induction energy difference from independent CPU MBX was 1.81e-10 kcal/mol per box at this tolerance and 1.09e-4 at `1e-9`. By default volume trials use the direct MB-pol acceptance test. Pass `--volume-da` to reproduce the molecular and volume screening used in the paired NPT solver benchmark. Disabling a producer also disables four-term result packing in the generated input. The GPU dimer and trimer paths use the current O,H,H coordinates, so an internal displacement invalidates terms involving the deformed water. Prepare matching MBX and CUDA libraries from this checkout to enable full real-space dispersion rebuilds on the GPU.

Stage 1 uses the SPC/E nonbonded parameters with Ewald electrostatics on the current flexible geometry. Stage 2 corrects to the full flexible MB-pol energy, including monomer deformation. The NPT volume trial scales molecular centers of mass and preserves each molecule's internal coordinates. The pressure option estimates the isotropic excess pressure by a centered difference in log volume (step `1e-5`) at fixed PME dimensions. If either PME grid is set explicitly or either trial strain crosses a grid or cutoff boundary, native MBX evaluates the analytic molecular virial in the original cell with the same Hamiltonian. Volume acceptance uses the energy difference and external pressure. For native analytic pressure and tensor components, disable `pressure-virial`.

Binary checkpoint writes preserve the live energy caches. Reading a checkpoint rebuilds them from the saved configuration. Buffered accepted-move records are flushed at restart writes and normal termination.

## Partial CBMC regrowth

To sample a new position for one hydrogen, set these keys in the water entry of
`Components`. The example weights allocate about 7.7% of the attempts to regrowth
when the relative volume weight is 0.002. Set `PartialReinsertionProbability`
to zero to turn the move off. The default trial count is 10.

```json
{
  "TranslationProbability": 1,
  "RotationProbability": 1,
  "BeadDisplacementProbability": 1,
  "PartialReinsertionProbability": 0.25,
  "NumberOfTrialMolecules": 4,
  "ReinsertionProbability": 0
}
```

With the supplied O,H,H definition either H is chosen with equal probability.
The O and the other H remain fixed. If explicit fixed sets are needed, put
`"Partial-reinsertion": [[0,1],[0,2]]` in the molecule definition. Keep the
molecule whole across periodic boundaries. The MB-pol M site is internal to MBX.
For a classical screen with nonzero SPC/E charges and Lennard-Jones parameters,
generate an NPT input with `prepare_gpu_npt.py` and edit its water component.
Both the direct and delayed-acceptance routes use the complete MB-pol target.

The proposal draws a positive O–H distance from a truncated normal (0.958 Å,
standard deviation 0.035 Å), the cosine of the H–O–H angle from a normal centered
at the cosine of 104.52° (standard deviation 0.085) truncated to [−1, 1], and
a uniform azimuth. These widths affect the proposal only. The Cartesian density
is $q = p(r)p(\cos\theta)/(2\pi r^2)$. The CPU scores $K$ forward positions
using the local classical energy $b$ (real-space pair and intramolecular terms).
It draws one with probability $w_i/W_f$, where $w_i = \exp(-\beta b_i)$.
The reverse sum $W_r$ contains the original position and $K-1$ new draws.
Only the selected candidate needs a reciprocal-space update and a target energy.

For old and new positions $x$ and $y$, the log proposal ratio is
$D = \log[q(x)/q(y)] + \beta\Delta b + \log(W_f/W_r)$.
Direct sampling uses $\min(1,\exp(D-\beta\Delta U))$.
Delayed acceptance tests the same expression with the classical $U_0$,
including Fourier and exclusion corrections. A second independent draw tests
$\min(1,\exp[-\beta(\Delta U-\Delta U_0)])$.
The latter includes the MB-pol monomer deformation. With one trial the
Rosenbluth and local energy terms cancel, leaving the density ratio.
The trial selection and the two acceptance tests are independent of the
choice of CPU or CUDA for the final MBX evaluation.

## Optional acceleration

Add these keys under `Systems[0]` in the flexible water MC deck. The example uses
SPC/E nonbonded parameters for screening, zero classical bond and angle force
constants, and the full MB-pol target. Keep the matching SPC/E force field and
Ewald settings when using this screening model. Export `MBX_GPU_ELECTROSTATICS=1`.
Keep these choices explicit on binary continuation, including the sampling options.

```json
{
  "MBXUseGPUPME": true,
  "MBXGPUFlexibleWaterElectrostatics": true,
  "MBXGPUInductionMolecularPCG": true,
  "MBXGPUInductionGeometryGuess": true,
  "MBXGPUInductionGraph": true,
  "MBXGPUInductionStreamOverlap": true,
  "MBXGPUInductionBatchedChecks": true,
  "MBXGPUInductionPollInterval": 0,
  "MBXGPUWaterPairTensorReuse": true,
  "MBXGPUWaterPermanentPairReuse": true,
  "MBXGPUWaterDampingTable": true,
  "MBXGPUPrelayoutInfluence": true,
  "MBXDelayedAcceptance": true,
  "MBXWaterOneBodyDA": true,
  "MBXWaterCBMCSharedNeighbors": true
}
```

- Graph replay schedules PCG iterations. The two streams overlap real and reciprocal fields.
  Batched checks start with one iteration and then schedule pairs. To test a fixed interval
  of one or two, disable batched checks. The device stops updating converged dipoles and
  the solver independently checks the physical residual. These controls do not loosen
  the tolerance.
- The permanent-field cache requires the dipole tensor cache. It reuses only geometry
  coefficients at unchanged pairs, including virtual sites. A flexible monomer can
  redistribute charge when only one atom moves. The kernel always uses the latest charges.
  Changes in box or interaction parameters invalidate the corresponding data. The
  damping table requires identical site parameters across molecules. Prelayout stores
  the PME influence function in FFT order.
- `MBXWaterOneBodyDA` requires unblocked delayed acceptance and the native MBX
  `potential/1b/energy1b.h` interface. It replaces $\Delta U_0$ in both tests above with
  $\Delta U_0+\Delta E_{1\mathrm{B}}$ for a bead displacement or selected H trial.
  Trial scores are unchanged. The full MB-pol energy still includes deformation once.
  The accepted path can change. Evaluate statistical efficiency separately.
- `MBXWaterCBMCSharedNeighbors` reuses the neighborhood and old-site contribution only
  within one move. An H outside the gathered sphere uses the original evaluation.
  Enable regrowth under `Components[0]` with `PartialReinsertionProbability` (e.g. 0.25)
  and `NumberOfTrialMolecules` (e.g. 4). Keep a positive `BeadDisplacementProbability`.
  The new controls are opt-in.

## Matched water electrostatics

Generate two runs with the same starting coordinates, seed and molecular PCG settings. The only difference between the generated systems is `MBXGPUWaterESP`. Run each in its own directory with the same RASPA3 executable and CUDA companion.

~~~sh
python3 prepare_gpu_npt.py w512-pme --preset pme
python3 prepare_gpu_npt.py w512-esp --preset esp
export MBX_GPU_ELECTROSTATICS=1 OMP_NUM_THREADS=32 RASPA_MBX_CACHE_STATS=1
export RASPA_MBX_TRACE_FLEX_TRIALS=1
for run in w512-pme w512-esp; do
  (cd "$run" && RASPA_DIR="$PWD" raspa3 > run.log 2>&1) || exit 1
done
~~~

Both presets enable partial reinsertion (weight 0.25, four trials), volume screening, the molecular PCG warm start and device convergence checks. They also enable the six [optional GPU optimizations](../../../docs/mbx-options.md) for reciprocal scheduling, polarizable sites, concurrent dimer and trimer evaluation, fused PCG operations, dimer scheduling and real-space field reuse. Omitting `--preset` retains the original example settings.

The ESP run uses the 20³ water mesh throughout the energy and polarization calculation. Check `MBX_WATER_ESP` in `run.log` for the mesh and evaluation counts. The two discretizations can yield different move energies. Use `tests/mbx-tests/verify_water_pcg_replay.py` with `--atol` for the box energies and `--trial-atol` for a separate bound on molecular trial energy differences (both in kcal/mol). The comparison requires matching trial sequences, acceptances and final coordinates. Turn off tracing for timings.
