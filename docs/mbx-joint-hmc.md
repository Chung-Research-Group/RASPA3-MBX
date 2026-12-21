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

## Angular Morse cutoffs

Each `FrameworkMoleculeAngularMorse.Terms` entry lists the framework site,
guest center and guest terminal in `names`. The first ten values in
`parameters` are `[D, a, r0, kappa, c0, A, beta, rref, localKappa, cutoff]`.
Energies use K, lengths use Å and inverse lengths use Å⁻¹. The angle is at
the terminal site, with `c0` expressed as a cosine.

| Values | Extra parameters | Effect |
|---|---|---|
| 10 | None | Truncate the angular interaction at the cutoff. |
| 11 | `switchOn` in Å | Smooth both angular energy terms from this radius to the cutoff. |
| 13 | `dr0, centerCos, widthCos` | Apply the existing angle-dependent equilibrium distance to the Morse term. |

The 11-value form requires `0 < switchOn < cutoff`. For example, a row ending
in `5.0, 3.25` retains the full interaction through 3.25 Å and reaches zero at
5 Å. Within this interval, set `t = (r - switchOn) / (cutoff - switchOn)`.
The multiplier $S(t) = 1 - 10t^3 + 15t^4 - 6t^5$ applies to both `X_Morse`
and `X_local`, including their separate log entries. The radial gradient
includes the derivative of $S$. Radial pair and linker terms keep their own
cutoffs. Use a 13-value row for `AngleDependentR0: true`. The two options
cannot be combined in one row.

A force field with a switched row uses binary archive version 4. All other
inputs retain their previous layouts. Restart from the same build when using
an experimental binary that stored the switch radius in a custom v3 layout.

## Per-cycle energy components for angular Morse sites

For MBX Monte Carlo, enable `FrameworkMoleculeAngularMorse` in the force field and
set `"PrintHostGuestTerms": true` in the corresponding entry of `Systems`. The file
for system zero is `output/host_guest_terms.s0.csv`. If omitted, the switch follows
`PrintEnergyTerms`. Set it to `false` to disable only this output. With no active
angular Morse rows, no component CSV is created, even if the switch is true.
A linker-only `FrameworkMoleculeOrientation` table does not activate the output.
`PrintEnergyTerms` continues to control the existing accepted-move file.

The first type in each active angular Morse row defines X. For example, an entry
`["Mg1", "Cco2", "Oco2"]` selects the framework type `Mg1`. Its
`PseudoAtoms` entry supplies `element`, so the value of `X_element` is `Mg`.
Column names remain the same when the element changes. Multiple X types with the
same element are summed. Each system supports a single X element and a single
rigid C,O,O guest species. X types and linker types must be disjoint.

The CSV contains one retained state per production cycle, after the joint HMC
proposals and the guest sweep. Cycle indices start at 1. Keep repeated states,
including empty pores. Use the change in the mean **absolute molecule count** for
a differential energy. Dividing each sample by its instantaneous loading gives a
different observable. Energies are in kJ per mole of simulation boxes and exclude
kinetic energy. Temperature and input pressure are in K and Pa.

| Columns (energy names end in `_kJ_mol`) | Contribution |
| --- | --- |
| `cycle,N,T_K,P_Pa,X_element` | Cycle, retained CO₂ count, temperature, input pressure and framework element at X |
| `X_Morse` | Angular X–O Morse term including the optional angle-dependent equilibrium distance |
| `X_wall_C,X_core_O,X_local` | Radial X–C and X–O pair energies and the separate local X–O correction |
| `link_r12,link_r6,link_exp` | Signed linker inverse-power repulsion, dispersion and exponential repulsion |
| `link_radial,link_P2` | Isotropic Gaussian correction and its second Legendre angular contribution |
| `E2b,E3b,E4b,Edisp,Eelec_perm,Eelec_ind` | Retained MBX terms including the permanent and induced totals |
| `U_host,hg_VDW,hg_tail,mbx_tot,U_total` | UFF host, sum of nine framework–guest terms, retained tail, MBX sum and total potential |
| `hg_residual,mbx_residual,total_residual` | Stored energy minus the sum of the corresponding components |
| `Eperm_hg,Eperm_gg` | Framework–guest permanent electrostatics and the remaining guest permanent energy |
| `Eind_host_field,Eind_guest_field` | Induced dipoles projected onto the permanent fields of framework and guest sites |
| `Eind_solver` | Variational residual correction when using Hylleraas PCG, otherwise zero |
| `field_split_valid` | 1 for a resolved split, 0 when the five projection columns are empty |

The nine short-range terms sum to `hg_VDW`. The six MBX terms sum to `mbx_tot`.
Adding these sums to `U_host` and `hg_tail` recovers `U_total`. Count each once.
The writer stops on a nonfinite energy residual or a magnitude above
1e-5 kJ/mol of boxes. The five electrostatic subterms partition the two MBX
electrostatic totals. Never add them again to the potential.

### Interpretation of the electrostatic split

The framework supplies fixed charges at the current geometry. The permanent
cross term includes the **whole framework**. It equals twice the external
contribution reported by MBX, since that getter holds half of the cross term.
The guest remainder retains the MBX periodic and exclusion conventions.

For a single converged dipole vector $\boldsymbol{\mu}$ in the combined
permanent field, the diagnostic applies the same energy convention as MBX,

$$
 U_{\rm ind}^{(h)}=-\tfrac12 \boldsymbol{\mu}\cdot\mathbf{E}_h,\qquad
 U_{\rm ind}^{(g)}=-\tfrac12 \boldsymbol{\mu}\cdot\mathbf{E}_g .
$$

The fields use the same electrostatic units as the energy evaluation.
The guest contribution is obtained by subtraction. Check
`Eelec_perm = Eperm_hg + Eperm_gg` and
`Eelec_ind = Eind_host_field + Eind_guest_field + Eind_solver`.
This source decomposition shares the mixed polarization response between the
two fields. Neither projection gives the change in induction energy on removing
the framework. No independently polarizable framework is introduced. A
guest-only reference at the same coordinates would require a separate solve.

Use `MBXCacheFrameworkField: true` for a resolved source field. The CPU path
uses the field sent to MBX and the dipoles in the same site order. Full CUDA
CO₂ electrostatics adds one dot product to the existing scalar transfer.
Rebuild the CUDA companion with RASPA. With explicit host charges instead of a
separate field, or an older GPU companion that cannot return the projection,
the five diagnostics can be unavailable. Check `field_split_valid` before
averaging. A genuinely empty pore yields a valid zero split. When supported
with polarization disabled, the permanent split remains available and the
induced terms are zero.

### Scope and reproducibility

Use explicit unshifted supported pair tables, fully coupled sites, and direct
pair evaluation. The tested configuration has `MBXGPUFrameworkPairDifference`,
`MBXGPUCBMCTrialEnergies` and `MBXGPUHMCHostGuest` off and no interpolation
grids. It retains GPU MBX, host internal energies and joint integration.
An explicit request rejects incompatible evaluation paths. An inherited request
skips unsupported aggregate paths with a warning. The observer uses signed
contributions and retained-state updates. It does not replay coordinates at
each sample. A memo entry without diagnostics can require an energy refresh
when logging starts. Binary continuation reconstructs the diagnostics once.
An existing CSV must match the current header and X element and end at the
checkpoint. Preserve an earlier Mg-prefixed CSV separately and start a new
output segment when upgrading.

For a short Final FF replay use `MBXWriteProductionFrames`, then run
`python tests/mbx-tests/verify_host_guest_terms.py CANDIDATE --reference BASE`.
This NumPy check independently evaluates the nine terms on synchronized
host and guest frames for the hexagonal P1 fixture. The reference must have
the same input, seed and accepted-move logging.

For an independent field test use a fixed host and converged mutual induction.
Run three otherwise identical cases scaling all framework CIF charges by
0.9999, 1 and 1.0001. Run
`python tests/mbx-tests/verify_host_guest_terms.py MID --charge-scan MINUS PLUS`.
At matched nonempty coordinates the derivative of the permanent energy with
respect to that scale is `Eperm_hg`. Half the induction derivative gives
`Eind_host_field` because the linear dipole response is stationary at the
self-consistent solution. Check the number of matched samples.
