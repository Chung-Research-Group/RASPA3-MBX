# Water adsorption at fixed occupancy with a mobile framework

Use one MonteCarloTransitionMatrix run per loading. During the guest sweep the framework stays fixed. The insertion and deletion proposals contribute their unbiased acceptance probabilities to the collection matrix, but the population stays at N. A conditional HMC move then propagates the framework while the water sites stay fixed. A separate optional cell move follows. Only the guest sweep updates the collection matrix.

The HMC trajectory uses UFF and an approximate host–guest guide. The Metropolis test includes the full endpoint potential and the change in framework kinetic energy. This is an equilibrium sampler. The short trajectories do not represent continuous molecular dynamics.

## Input

Start with a working single-box MBX water TMMC input, a charged CIF and the [UFF topology and CUDA build](mbx-joint-hmc.md). Use one explicit, reduced supercell with perpendicular widths greater than twice the core cutoff. Set the initial number of rigid `h2o` molecules equal to both bounds. Include water MC moves and nonzero swap probability. Use mutual induction, zero pre-initialization and initialization, a positive production length and a positive `WriteBinaryRestartEvery`. Keep out-of-window rejection enabled. Disable adaptive bias, fractional molecules, AutoTune and block moves.

Example fields for a `Systems[]` entry with 128 waters already placed in the input coordinates

```json
{
  "UseMBX": true,
  "MacroStateMinimumNumberOfMolecules": 128,
  "MacroStateMaximumNumberOfMolecules": 128,
  "MacroStateUseBias": false,
  "MacroStateUseWangLandau": false,
  "MBXFrameworkTopology": "host.dat",
  "MBXGPUFrameworkInternal": true,
  "MBXFrameworkAttempts": 1,
  "MBXFrameworkEquilibrationAttempts": 1,
  "MBXFrameworkMDSteps": 4,
  "MBXFrameworkMDTimeStepFs": 0.5,
  "MBXFrameworkTrace": true,
  "MBXFrameworkVerify": true,
  "MBXGPUJointIntegration": false,
  "MBXHMCDeferEwald": false,
  "MBXHMCDeferBareHost": false
}
```

Set `RASPA_WT_SAVE=1` before starting the executable. The topology also accepts angle type 6, with three atom indices and energy K(1 + cos θ). This term has its minimum at 180°.

## Independent model choices

- **Cell.** Leave `RASPA_MOF_TMMC_CELL_STRAIN` unset for fixed volume. A positive value up to 0.01 (for example 0.001) enables a separate strain proposal at zero applied stress. Use one explicit supercell with replication 1 × 1 × 1. The proposal changes a log diagonal length or a reduced tilt, scaling framework sites and water centers of mass. The log volume factor is (number of host sites + N + 1) ln(V′/V) for the chosen volume and shape measure. Reservoir pressure does not impose a mechanical pressure. This option samples a fluctuating cell.
- **Host–water dispersion.** The standard 10 Å calculation takes its cutoff and tail flags from the force field. For a truncated, unshifted 10 Å core with oxygen-only LJ, `RASPA_MOF303_CROSS_LJ_CUTOFF=14` adds all host–oxygen images in [10,14) Å to the full and trial energies. The HMC guide retains the core. Enabled cross-pair tails use 14 Å once. With `TailCorrections` false and no `TailCorrectionPairs`, the tail is zero at either cutoff. MB-pol water–water dispersion is unchanged.
- **Charge–dipole damping.** Off by default. Set `RASPA_MBX_HOST_THOLE_CD=1` and point `RASPA_MBX_HOST_THOLE_SITES` to a donor file. Only the field inducing water O and H dipoles from selected positive host charges changes. The permanent electrostatic potential and the reciprocal mesh stay unchanged. Use rigid MB-pol and a host PME field with a real-space cutoff of at least 9 Å. Analytic MBX gradients and direct polarization probes are unsupported with this correction. HMC uses guide forces and scalar MBX energy differences.

The donor file starts with `THOLE_CD_V1 host_count donor_count host_factor_A3`, followed by one `zero_based_host_index charge_e` row per donor in the explicit framework order. Indices must be unique and charges must agree with the input. The short-range correction subtracts exp(−k r⁴) times the bare charge field, where k = 0.4/(αᵢ αₕ)^(2/3), αᵢ = 1.310 Å³ (O) or 0.294 Å³ (H), and αₕ is the supplied host factor. Keep this table unchanged for the lifetime of the process. Its physical suitability must be assessed for the chosen framework.

## Checkpoints and diagnostics

Keep each segment in a fresh directory with the same input, topology, executable, site order and model settings. `RASPA_WT_STOP_AFTER` counts completed equilibration and production cycles together. `RASPA_WT_DEADLINE` is a Unix timestamp in seconds. An intentional pause returns 75 after committing a numbered binary archive and its `.ok` marker. Only the two most recent checkpoints written in the current segment are retained.

To continue, unset the old stop condition and set `RASPA_WT_RESUME` to the absolute path of the numbered `.bin` file. Keep `RASPA_WT_SAVE=1`. Do not use the ordinary binary restart switch. The driver checks the saved window, counters, model options and recomputed energy before sampling. This format is for continuation within the same build.

- `water-tmmc.csv` records energy components in kcal/mol and volume in Å³.
- `matrix-blocks.csv` records cumulative down, stay and up counts by stage. Use production increments for analysis. `exchanges.csv` contains only the starting occupancy.
- `uff-hmc.csv` records trial and acceptance diagnostics when tracing is enabled. `uff-cell.csv` records strain trials when enabled.

## Checks

```sh
python3 tests/mbx-tests/verify_water_cross_shell.py
python3 tests/mbx-tests/verify_framework_thole_cd.py /path/to/raspa3 --cuda
python3 tests/mbx-tests/verify_water_checkpoint.py full first resumed
```

For the last command, run the same seed continuously and in two segments. Stop the first segment partway into production and resume in a new directory with tracing enabled. Compare the time series, HMC and cell decisions, and checkpoint counters. The standalone shell test requires a C++20 compiler. The damping test can also run on CPU by omitting `--cuda`.
