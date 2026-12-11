# MBX options

## `simulation.json`

Set these keys in the relevant entry of `Systems`. Defaults below assume a fresh run with no environment overrides. The minimum MBX input is `"UseMBX": true` and `"MBXSettingsFile": "mbx.json"` in the same entry.

For local MB-pol two- and three-body updates, parallel CO₂ CBMC trials and CO₂ PME spline buffers, see the [per-system MC execution options](mbx-cbmc-block.md#mbx-monte-carlo-execution-options).

| Potential and Monte Carlo | Default | Effect |
| --- | --- | --- |
| `UseMBX` | `false` | Use MBX for the guest molecules. Requires an MBX-enabled build. |
| `MBXSettingsFile` | Required with `UseMBX` | MBX JSON file. Relative paths resolve from the directory containing `simulation.json`. |
| `MBXFlexibleWater` | `false` | Sample flexible bulk MB-pol water at fixed molecule count. Use a flexible three-site `h2o` component in O,H,H order and a positive `BeadDisplacementProbability` in MC. The target includes the MB-pol one-body deformation energy. The default uses native MBX on the CPU. |
| `MBXGPUFlexibleWaterElectrostatics` | `false` | Evaluate the permanent electrostatic energy and solve for the induced dipoles on CUDA for flexible bulk water. Requires `MBXFlexibleWater`, the CUDA companion library, and `MBX_GPU_ELECTROSTATICS=1`. Selects GPU PME when `MBXUseGPUPME` is omitted. This flag controls scalar trial energies. Native MBX computes forces. |
| `MBXGPUFlexibleWaterPressureVirial` | `false` | Sample the isotropic molecular pressure of flexible bulk water from two GPU MB-pol energies at fixed PME dimensions. Independent of the trial electrostatics switch. Requires a compatible CUDA build and `MBX_GPU_ELECTROSTATICS=1`. The native analytic route provides forces and the full pressure tensor. |
| `MBXMutualInduction` | `true` | Solve for mutually induced dipoles. Setting this to `false` selects a different potential with direct polarization only and precludes polarization blocks. |
| `MBXDelayedAcceptance` | `true` | Screen eligible moves with the classical force field, then apply the MBX correction. Inner block moves and TMMC swaps use their own acceptance rules. |
| `MBXCBMCBlockLength` | `0` | Zero selects per-move sampling. A positive integer groups that many **attempted molecular moves** into one proposal with a full-energy endpoint correction. Requires single-box Monte Carlo. |
| `MBXBlockDuringEquilibration` | `false` | Also use the configured blocks during equilibration. |
| `MBXBlockGuestEwald` | `false` | Use incremental permanent-charge Ewald sums inside a block for rigid CO₂ (bulk, or with a cached rigid framework field) or pure bulk rigid MB-pol water. The full endpoint energy corrects the reference. |
| `MBXBlockWasteRecycling` | `false` | Average candidate and starting loadings and energies with their acceptance weights at production block endpoints. The sampled trajectory follows the usual accept/reject decisions. |
| `TrackMBXInductionFraction` | `true` for positive block length, otherwise `false` | Report the signed induction fraction, `100 × Σ E_ind / Σ U_interaction`, from retained production configurations. |

| Energy and field evaluation | Default | What is reused or calculated |
| --- | --- | --- |
| `MBXReuseStateEnergy` | `true` | Reuse a previously evaluated energy for a matching configuration, including species, coordinates, cell, framework and MBX settings. Full and reference energies have separate entries. |
| `MBXCacheFrameworkField` | `false` | Store the reciprocal potential grid of a rigid, fixed-charge framework. Evaluate its potential and field at guest sites, including the real-space contribution. |
| `MBXReuseFrameworkSiteFields` | `false` | With the framework cache, reuse the host potential and field at unchanged guest-site coordinates on supported paths. Guest-induced dipoles still respond to the full configuration. |
| `MBXUseGPUPME` | `false` | Enable supported guest electrostatics on the GPU. The CUDA companion can offload reciprocal-space PME alone. See the process options below for full guest electrostatics and framework fields. A binary restart with molecular PCG retains its CUDA setting. For ordinary CG, set this key again on restart. |
| `MBXGPUInductionMolecularPCG` | `false` | Use a molecular block-Jacobi preconditioner in the full CUDA mutual-induction solve. Requires `MBXUseGPUPME`, `MBX_GPU_ELECTROSTATICS=1` and a compatible CUDA companion. |

Molecular PCG supports pure bulk MB-pol water (up to 512 molecules) and rigid CO₂ in a rigid framework with a cached host field. For deformable water, enable `MBXFlexibleWater` and `MBXGPUFlexibleWaterElectrostatics`. At each solve, the preconditioner uses the current geometry of the four electrostatic sites and the current intramolecular dipole tensors. The flexible route uses the native-CG starting dipoles and also applies the selected solver to GPU isotropic pressure probes. The full CUDA electrostatics requirements, including order-6 splines, still apply. Each full solve checks the squared norm of the independently reconstructed residual against the MBX dipole tolerance. Ordinary CG and PCG can give different energies at finite tolerance. Binary restarts keep the original solver. To switch solvers, start a new simulation from saved coordinates.

| PME override | Electrostatics | Dispersion | Accepted values |
| --- | --- | --- | --- |
| Ewald splitting parameter | `MBXEwaldAlphaElectrostatics` | `MBXEwaldAlphaDispersion` | Positive, in Å⁻¹ |
| Mesh density | `MBXGridDensityElectrostatics` | `MBXGridDensityDispersion` | Positive, in grid points per Å. Leave the corresponding `grid_fftdim_elec` or `grid_fftdim_disp` empty or unset in the MBX file. |
| B-spline order | `MBXSplineOrderElectrostatics` | `MBXSplineOrderDispersion` | Integer ≥ 4 for electrostatics, ≥ 3 for dispersion |

Omitted PME overrides inherit the MBX settings. A binary continuation keeps the saved PME values and mutual-induction model. [Restart and block options](mbx-cbmc-block.md#input-options)

Two related system flags default to `false`. `PrintEnergyTerms` (alias `WriteEnergyLog`) writes accepted-move and conventional Widom energies. `ComputeZeroLoadingHeatOfAdsorption` enables the Widom estimator for a rigid test molecule in an empty, rigid framework at fixed volume with positive `WidomProbability`. [Input manual](manual/commands.md)

### Checkpoints, output and timing

These flags are read from `Systems[]` in the current `simulation.json`, including on binary restart.

| Key | Default | Effect |
| --- | --- | --- |
| `MBXKeepCacheOnCheckpointWrite` | `false` | Keep the live MBX energy caches when writing a binary checkpoint. Loading a checkpoint starts with empty caches. |
| `MBXBufferedEnergyLog` | `false` | With `PrintEnergyTerms` enabled, buffer accepted-move CSV rows and flush at coordinate restart, binary checkpoint and normal shutdown. |
| `MBXPerformanceSummary` | `true` for MBX Monte Carlo | Report production and full-run wall time, uncached scalar evaluations, cache hits and gradient calls in the native text and JSON outputs. A resumed process reports its own interval. |
| `MBXWriteProductionFrames` | `false` | In ordinary MBX Monte Carlo with no polarization block, save coordinates and the simulation cell in `production_frames/` every `PrintEvery` completed production cycles. Each frame includes the accepted-energy CSV byte offset when that log is open. |

## Process environment

| Variable | Default | Effect |
| --- | --- | --- |
| `MBX_GPU_ELECTROSTATICS` | `0` | With `MBXUseGPUPME`, enable real- and reciprocal-space guest electrostatics and the induced-dipole solver for supported water and CO₂ systems. |
| `MBX_GPU_FRAMEWORK_FIELD` | `0` | With full GPU guest electrostatics and `MBXCacheFrameworkField`, evaluate the rigid framework potential and field at CO₂ sites on the GPU. |
| `MBX_GPU_FULL_SETUP_REUSE` | `1` | Reuse compatible full-solver PME setup and site parameters. The solver uses the current coordinates at each evaluation. |
| `MBX_DISPERSION_ENERGY_ONLY` | `0` | Use the CPU energy-only reciprocal dispersion routine for scalar MC energies in a prepared MBX build. |
| `RASPA_MBX_GPU_DEVICE` | Automatic | Select the RASPA device backend with `metal`, `cuda` or `opencl`. |

`RASPA_MBX_CBMC_BLOCK`, `RASPA_MBX_HOST_CACHE` and `RASPA_MBX_OLD_CACHE` are fallbacks for block length, framework-field caching and state-energy reuse, respectively. Explicit JSON values take precedence. `RASPA_MBX_STEPS_PER_CYCLE` overrides the production cycle length in attempted moves, independently of block length.

Set `RASPA_MBX_CACHE_STATS=1` for cache and GPU counters, `RASPA_MBX_TRACE_BLOCKS=1` for block decisions, `MBX_DISPERSION_STATS=1` for dispersion plan reuse, or `MBX_GPU_PME_REUSE_STATS=1` for standalone CUDA mesh and parameter-transfer counters. [Supported GPU paths and examples](../src/raspakit/mbx/gpu-pme/README.md)

## Build options

The CMake defaults for `BUILD_MBX`, `BUILD_MBX_GPU_PME`, `RASPA_USE_SYSTEM_MBX` and `BUILD_TESTING_MBX` are all `OFF`. Enable `BUILD_MBX` to build with MBX and `BUILD_MBX_GPU_PME` for GPU electrostatics support. An MBX build fetches the pinned library unless `MBX_ROOT` specifies an installation prefix or `RASPA_USE_SYSTEM_MBX` selects an installed library. The Linux `raspa-mbx` preset selects an installed MBX. `BUILD_TESTING_MBX` enables the MBX tests when the general test suite is disabled. [Installation](../INSTALLATION.md#optional-mbx-support)

## Experimental CUDA options

| Systems[] key | Fresh-run default | Evaluation path |
| --- | --- | --- |
| `MBXGPUCO2ESP` | `false` | Use Ewald summation with prolates (ESP) for scalar CO₂ electrostatics in a rigid, charged framework. The default uses the configured PME operator. |
| `MBXGPUPrelayoutInfluence` | `false` | Store Hermitian-symmetrized reciprocal influence multipliers in cuFFT order during cell/mesh setup. Applies to full GPU water and CO₂ electrostatics, including rigid-CO₂ ESP when selected. |
| `MBXGPUWaterDampingTable` | `false` | Precompute the repeated water-site damping factors for the real-space GPU permanent field. Nonuniform factors use the native kernel. |
| `MBXGPUCO2PairTensorReuse` | `false` | Reuse real-space dipole interaction tensors for unchanged site pairs between native-CG evaluations of rigid framework `co2cm590`. Requires the GPU electrostatics and framework-field paths. |
| `MBXGPUCO2PermanentPairReuse` | `false` | Also reuse unchanged real-space permanent-field pair coefficients. Requires `MBXGPUCO2PairTensorReuse`. |
| `MBXGPUWaterTrimers` | `false` | Evaluate changed MB-pol trimers in FP64 on the CUDA device. Supports pure rigid or flexible bulk MB-pol water with `MBXWaterTrimerCache`. |
| `MBXGPUInductionGraph` | `false` | Capture and replay GPU iterations for mutual induction. Rigid water and standard framework CO₂ use molecular PCG. Framework `co2cm590` also supports native CG. |
| `MBXGPUInductionPollInterval` | `0` | Select native convergence polling (0), every iteration (1), or every two iterations (2). Device convergence and final residual checks still apply. |
| `MBXGPUCBMCBufferedTransfers` | `false` | Reuse a content-checked guest background and stage sparse uploads for rigid CO₂ trial evaluation. Requires `MBXGPUCBMCTrialEnergies`. |

Build the [CUDA companion](../src/raspakit/mbx/gpu-pme/README.md) with ESP support. The same Coulomb split applies to guest electrostatics, the framework field and mutual induction. For scalar energies of a single rigid framework guest, select molecular PCG for `co2`, or set `MBXGPUInductionMolecularPCG: false` for native CG with `co2cm590`. Enable `UseMBX`, `MBXUseGPUPME`, `MBXCacheFrameworkField` and `MBXMutualInduction`, and set `MBX_GPU_ELECTROSTATICS=1` and `MBX_GPU_FRAMEWORK_FIELD=1`. Real- and reciprocal-space induction can run concurrently with `MBXGPUInductionStreamOverlap`. Change the electrostatic operator when starting from coordinates. ESP supports scalar energies only. [ESP method](https://doi.org/10.1038/s41467-026-73232-8)

Read branch-specific v16 and experimental v18 checkpoints with the executable that wrote them. Use a coordinate restart to move those runs between branches. Version 23 also preserves the last isotropic excess pressure, scalar pressure blocks, and the local-cluster and direct GPU dimer settings. Version 22 saves the flexible-water isotropic GPU pressure option. Earlier checkpoints use the native pressure estimator. Version 21 also saves `MBXGPUFlexibleWaterElectrostatics`. Older checkpoints default to CPU flexible-water electrostatics. Version 20 saves `MBXFlexibleWater`. Use the same water model on binary continuation. Version 19 records the two CO₂ pair-reuse settings, the water damping table and the reciprocal influence layout. Repeat the CBMC inline-rotation flag in the input for a binary continuation.

Electrostatic and dispersion PME meshes, Ewald parameters and mesh densities are defined in the MBX settings file. Changing any mesh changes the discretization. See the [smooth-grid input generator](../src/raspakit/mbx/gpu-pme/README-grid.md).

A binary continuation inherits an active buffered CBMC path when its options are omitted. Explicitly disabling GPU trial scoring also disables inherited buffering. An explicit request for buffering requires GPU trial scoring on the resumed run.

### Water and rigid CO₂ trial energies

Set these keys in `simulation.json` under `Systems[]`. The defaults apply to fresh runs. A binary continuation inherits saved settings unless overridden.

| Key | Default | Calculation |
| --- | --- | --- |
| `MBXGPUInductionGraphReuse` | `false` | Reuse an induction CUDA Graph across supported CO₂ population changes within its allocated capacity. Requires `MBXGPUInductionGraph`. |
| `MBXWaterTrimerIncidentList` | `false` | Construct the ordered trimers containing the changed MB-pol water molecule and update the accepted trimer ledger. Requires the water trimer cache. |
| `MBXGPUWaterTrimerParallelPIP` | `false` | Distribute each changed water three-body polynomial across a CUDA block. Used with `MBXGPUWaterTrimers`. |
| `MBXGPUCO2Trimers` | `false` | Evaluate changed CO₂ trimers from resident site coordinates and trimer indices when the CUDA companion supports this path. |
| `MBXGPUFrameworkPairDifference` | `false` | Evaluate explicit framework–CO₂ van der Waals and real-space Coulomb energy changes for supported rigid translations and rotations. |
| `MBXGPUCBMCReusePacking` | `false` | Reuse checked framework data and gather CPU neighbors on demand when scoring rigid CO₂ CBMC trials. |
| `MBXGPUCBMCTrialGeometry` | `false` | Place rigid CO₂ trial sites on GPU using the rotations drawn by the host. Used with GPU trial scoring. |
| `MBXGPUCBMCInlineRotations` | `false` | Pass host-drawn rotations as kernel arguments for eligible rigid CO₂ trial batches. Enable `MBXGPUCBMCTrialGeometry`, GPU trial scoring and parallel CO₂ CBMC. |
| `MBXGPUFusedDimerRows` | `false` | Build the changed dimer row and reduce the accepted pair ledger in two CUDA kernels on the supported full-sum path (MBXGPUIncrementalDimerSum disabled). |
| `MBXGPUPackedTermResults` | `false` | Transfer changed dimer and dispersion energies together for eligible scalar evaluations. The water path also includes changed trimer energies. For flexible water, the dimer, trimer and dispersion caches track all three atomic positions of each molecule and the cell. The rigid CO₂ path requires local monomer energies, an inactive three-body polynomial and disabled four-body terms. Electrostatics is evaluated separately. Use matching MBX and CUDA libraries. |
| `MBXLocalMonomerEnergy` | `false` | Reuse unchanged one-body terms, skip a disabled four-body evaluation and reuse the accepted energy within eligible fixed-population trial moves. |