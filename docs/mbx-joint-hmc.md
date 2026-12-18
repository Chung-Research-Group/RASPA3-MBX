# Fixed-cell UFF framework sampling with MBX

This experimental mode updates the host before each guest sweep. It supports one fixed-cell Monte Carlo system with one rigid adsorbate species, a CIF with charges, and MBX mutual induction. Joint hybrid Monte Carlo (HMC) currently requires a rigid triatomic guest. The initial test used CO₂. The framework is a rigid snapshot only during the guest sweep. The UFF topology remains fixed throughout.

## Build and input

For a CUDA build, add `-DBUILD_MBX_UFF_CUDA=ON -DRASPA_UFF_ARCH=sm_90` to the existing MBX build options for a Hopper GPU. Set the architecture for the target device. The build requires `BUILD_MBX=ON`, the CUDA toolkit with nvcc and a compatible host compiler. The optional UFF evaluator and the MBX GPU PME companion are separate build options.

Set `WriteBinaryRestartEvery` to zero. Binary continuation, AutoTune, induction blocks, interpolation grids, external fields and volume changes are incompatible with this path. Supported guest moves are translation, rotation, swap, CBMC swap and CBMC reinsertion. Use a separate directory for each run. Keep the guest and host input structures consistent.

An example addition to a compatible MBX `Systems[]` entry follows. This example requests 12 one-step HMC proposals per production sweep. Each equilibration sweep has one proposal.

```json
{
  "MBXFrameworkTopology": "host.dat",
  "MBXFrameworkAttempts": 12,
  "MBXFrameworkMDSteps": 1,
  "MBXFrameworkMDTimeStepFs": 1.0,
  "MBXGPUFrameworkInternal": true,
  "MBXFrameworkVerify": true,
  "MBXGPUJointIntegration": true,
  "MBXHMCReuseUFFEnergy": true,
  "MBXHMCRollback": true,
  "MBXHMCDeferEwald": true,
  "MBXHMCDeferBareHost": true,
  "MBXGPUHMCHostGuest": true,
  "MBXHMCReuseEngineSlots": false
}
```

The seven execution controls from `MBXGPUJointIntegration` through `MBXHMCReuseEngineSlots` default to false. See the [switch inventory](mbx-acceleration-audit.csv) for the role of each option. Disable GPU CBMC trial energies, resident guest data, repeated CBMC packing, GPU framework pair differences, induction warm starts and graph reuse. The host changes invalidate the static-host assumptions of those paths.

To select local host MC, omit both MD keys and the seven HMC switches. Set `MBXFrameworkMaxDisplacement` to the half-width of the Cartesian trial displacement in Å (default 0.03, maximum 0.25). In this mode `MBXFrameworkAttempts` counts random single-atom proposals under the UFF energy before one correction for all other energy changes. The CPU implementation can evaluate UFF without CUDA.

## Topology file

The input is whitespace-delimited text in the following order. All indices start at zero. Energy units are kcal/mol, lengths are Å and charges are elementary charges.

1. Supply `n a h c` for the framework atom count and the cell vectors `(a,0,0), (-a/2,h,0), (0,0,c)`. All three lengths must exceed 20 Å. The box must match the expanded CIF. The implementation supports at most 16,384 framework atoms.
2. Supply one row `type x y z charge sigma epsilon` per host atom. The integer type must be nonnegative. The loader matches CIF atoms by periodic position and charge. The host–host LJ interaction uses geometric mixing for both parameters and a 10 Å cutoff. Host partial charges enter the host–guest MBX treatment. The internal UFF potential contains no host–host Coulomb sum.
3. Supply the count of excluded host LJ pairs followed by one `i j` row per distinct exclusion.
4. Supply the number of bonded terms followed by `kind i j k l K p`. Fill unused indices with -1. Supply the full prefactor K, including any symmetry or one-half factors. The implementation evaluates these terms directly.

| Kind | Term |
|---|---|
| 1 | Bond, K (r − p)² |
| 2 | Threefold angle at j, K (1 − cos 3θ) |
| 3 | Angle at j, K (cos θ − p)² |
| 4 | Torsion, K (1 + p cos 2φ) |
| 5 | Inversion at i, K (1 − cos ω), with ω the angle of the i–j vector to the plane through i, k and l |

## Acceptance and checks

Each HMC proposal draws Gaussian momenta. A reversible velocity Verlet guide moves the host and translates and rotates the rigid guests using an isotropic auxiliary rotational inertia. The guide includes UFF and classical pair forces. Its pair cutoffs are 10 Å for host–guest and 14 Å for guest–guest forces, with screened electrostatics at 0.24 Å⁻¹. The guide defines the proposal. Acceptance uses the full target energy change including MBX polarization, the host internal energy and the host–guest pair terms, plus the kinetic energy change. The code restores rejected configurations. Count rejected states when accumulating equilibrium statistics. Resampling momenta and exchanging molecules preclude a continuous dynamical interpretation.

The host–guest CUDA endpoint supports unshifted 10 Å Lennard-Jones and Morse interactions at full coupling. Unsupported interactions and ambiguous cutoff cases use CPU evaluation. `MBXFrameworkVerify` enables repeated energy replay tests and writes `uff-perf.csv` in HMC mode. `uff-hmc.csv` records every joint proposal. Local host MC writes `uff-host.csv`. The host frames in `uff-host.xyz` precede each associated guest sweep. The guest restart alone cannot reproduce a moving host.

For a short paired replay, enable `PrintEnergyTerms`, `MBXPerformanceSummary` and `MBXWriteProductionFrames`. Use the same seed, loaded coordinates and force field in two fresh run directories. Only vary the seven HMC switches. Run `python tests/mbx-tests/verify_joint_hmc.py BASE CANDIDATE` to check decisions, energies and saved coordinates. Agreement on one replay tests implementation consistency. It does not establish thermodynamic convergence.

## Per-cycle energy components for the Mg and CO₂ model

Add `"PrintHostGuestTerms": true` to the corresponding object in `Systems` to write
`output/host_guest_terms.s0.csv` for system zero. For a supported system, omitting the
option follows `PrintEnergyTerms`. Set it to `false` to disable only this output.
`PrintEnergyTerms` continues to control the existing accepted-move file.

The component CSV contains one retained state per production cycle, after the joint
HMC proposals and the guest sweep. Cycle indices start at 1. Keep repeated states,
including empty pores. Divide by the change in the mean **absolute molecule count**
when estimating a differential energy. Dividing each sample by its instantaneous
loading gives a different observable. The columns use kJ per mole of simulation boxes
and include no kinetic term. Temperature and input pressure use K and Pa.

| Columns (energy names end in `_kJ_mol`) | Contribution |
| --- | --- |
| `cycle,N,T_K,P_Pa` | Production cycle, retained CO₂ count, temperature and input pressure |
| `Mg_Morse` | Mg–O angular Morse energy, including an optional angle-dependent equilibrium distance |
| `Mg_wall_C,Mg_core_O,Mg_local` | Full radial Mg–C and Mg–O pair terms, plus the separate local Mg–O attraction |
| `link_r12,link_r6,link_exp` | Signed linker inverse-power repulsion, dispersion and exponential repulsion |
| `link_radial,link_P2` | Isotropic Gaussian correction and its second Legendre angular contribution |
| `E2b,E3b,E4b,Edisp,Eelec_perm,Eelec_ind` | MBX terms as returned for the retained state. Electrostatic terms include the coupled field |
| `U_host,hg_VDW,hg_tail,mbx_tot,U_total` | UFF host, sum of nine framework–guest terms, retained tail, MBX sum and total potential |
| `hg_residual,mbx_residual,total_residual` | Stored energy minus the sum of the corresponding components |

The first nine components sum to `hg_VDW`. The six MBX components sum to `mbx_tot`.
Adding these sums to `U_host` and `hg_tail` recovers `U_total`. Count each once.
The writer stops on a nonfinite residual or a magnitude above 1e-5 kJ/mol of boxes.
A site assignment, orientational histogram or a separate host-only induction energy
cannot be inferred from this file.

Use one rigid C,O,O guest with the Mg angular Morse and explicit unshifted Final FF pair
tables, full coupling and direct pair evaluation. The tested configuration has
`MBXGPUFrameworkPairDifference`, `MBXGPUCBMCTrialEnergies` and `MBXGPUHMCHostGuest`
off and no interpolation grids. It retains GPU MBX, host internal energies and joint
integration. An explicit request rejects incompatible evaluation paths. An inherited
request skips unsupported aggregate paths with a warning. The observer accumulates
signed pair contributions during evaluation. It never initiates a coordinate pass for
a logged sample. On binary continuation of a rigid system it reconstructs the
diagnostics once. An existing CSV must end at the checkpoint. For a new segment use
a separate directory and preserve the previous CSV.

For a short Final FF replay use `MBXWriteProductionFrames`, then run
`python tests/mbx-tests/verify_host_guest_terms.py CANDIDATE --reference BASE`.
This NumPy check uses a short hexagonal P1 fixture and independently evaluates all nine
terms on synchronized host and guest frames. The reference must have the same input,
seed and accepted-move logging. The check also works without a reference.
