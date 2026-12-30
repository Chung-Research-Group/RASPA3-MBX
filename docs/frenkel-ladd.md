# Frenkel-Ladd free energy of a flexible framework

`"SimulationType": "FrenkelLadd"` calculates the classical Helmholtz free energy of a flexible periodic framework.
The driver switches the framework between its force field and an Einstein crystal, in both directions, with
molecular dynamics in a fixed cell [1, 2]. It adds the correction for the fixed centre of mass [3] and reports the
Gibbs free energy `G = F + PV` at the external pressure.

The driver has its own force-field engine for bonded frameworks. It reads a CIF file and assigns UFF4MOF
parameters [4-6], or it reads LAMMPS data and force-field files. It does not use the `Systems`, `Components` or
`ForceField` sections of a RASPA3 input.

## Quick start

Put the `FrenkelLadd` object in `simulation.json`:

```json
{
  "SimulationType": "FrenkelLadd",
  "FrenkelLadd": {
    "Mode": "FullPipeline",
    "CIFFile": "IRMOF-1.cif",
    "Temperature": 300.0,
    "ExternalPressureAtm": 1.0,
    "NumIndependentPairs": 3,
    "Threads": 8,
    "OutputDirectory": "fl_irmof1"
  }
}
```

Run `raspa3` in that directory. The result is printed as JSON and written to `fl_irmof1/summary.json`.

The same object can be given directly on the command line. The file can contain the object itself, or a
`FrenkelLadd` member:

```bash
raspa3 --frenkel-ladd fl.json          # add --gpu or --cpu to select the device
raspa3 --frenkel-ladd-replay fl_irmof1/pair1
```

Paths in the input are relative to the directory of the input file. Option names are not case-sensitive. An
unknown option is an error.

The default run lengths are 2 x 100 ps for the cell and 2 x 50 ps for the springs, then 2 x 30 ps + 2 x 400 ps of
switching for each pair, on a supercell of at least 5000 atoms. Use a GPU or many threads for production runs.

## Modes

| `Mode` | Purpose | Necessary input |
| --- | --- | --- |
| `FullPipeline` | Prepare the structure, the cell and the springs, then do the switching | `CIFFile`, or `DataFile` + `StylesFile` + `CoefficientsFile` |
| `FixedCellFromReference` | Do the switching again from a stored pair directory, for example with new seeds | `ReferencePairDirectory` |
| `Replay` (default) | Integrate the stored switching records of one or more pair directories again | `PairDirectory` or `PairDirectories` |
| `SinglePoint` | Calculate the energy terms and the pressure tensor of one configuration | Same as `FullPipeline` |
| `BenchmarkNVE` | Measure the speed and the energy drift of the force engine | Same as `FullPipeline`, or `ReferencePairDirectory` |

`FixedCellFromReference` uses the temperature and the pressure of the stored reference when `Temperature` or a
pressure option is not given. A run does not write into a directory that already contains switching records
(`forward.dat` or `numerical.json`). Use a new `OutputDirectory`.

## What `FullPipeline` does

1. **Topology and force field.** A CIF file is expanded with its space group. Bonds are found from the
   distances, or read from `_geom_bond` records. Each atom gets a UFF4MOF type. The topology and the force field
   are written to `static/` as LAMMPS files. You can examine these files and use them as input.
2. **Relaxation at 0 K** (`RunZeroKelvinRelaxation`). The atoms and the cell are minimized.
3. **Supercell** (`RunExplicitReplication`). The cell is replicated until it has `MinimumAtoms` atoms, a
   perpendicular height of `MinimumHeightA` and an aspect ratio below `MaxAspectRatio`. The energy and the
   forces of the supercell are compared with those of the input cell.
4. **Cell at temperature.** An isothermal-isobaric run gives the mean cell. `BarostatMode` selects a
   `Triclinic`, `Anisotropic` or `Isotropic` barostat. `FixedCell` keeps the relaxed cell.
5. **Reference positions and springs.** The atoms are minimized in the mean cell. These positions are the
   Einstein lattice. A run in the fixed cell gives the mean square displacement of each atom type, and the
   spring constant is `k = max(10 kcal/mol/A^2, 3 R T / MSD)`.
6. **Switching.** For each pair: equilibration at `lambda = 0`, forward switching to the Einstein crystal,
   equilibration at `lambda = 1`, backward switching. The centre of mass is held with a mass-weighted projection
   of the forces. The switching function is `lambda(t) = t^5 (70 t^4 - 315 t^3 + 540 t^2 - 420 t + 126)`.
7. **Checks.** The final configuration is minimized and compared with the reference
   (`RunPostSwitchQuench`).

## Equations

With `D = U_real - U_Einstein` recorded at each step of the switching, the integrals along the forward and the
backward paths are `I_f` and `I_b` (the integral of `D` over `lambda`, in the direction of each path). Then

```
W      = (I_f - I_b) / 2                                  work, real crystal minus Einstein crystal
Q      = -(I_f + I_b) / 2                                 dissipation
F_EC   = 3 k_B T  sum_a n_a ln(hbar omega_a / k_B T)      omega_a = sqrt(k_a / m_a)
F_COM  = k_B T ln[ (n_rep / V) (2 pi k_B T S)^(3/2) ]     S = sum_a (n_a m_a^2 / k_a) / M^2
F      = (F_EC + W + F_COM) / N
G      = F + P V / N
```

`n_a`, `m_a` and `k_a` are the number of atoms, the mass and the spring constant of atom type `a`. `M` is the
total mass, `N` the number of atoms, `V` the volume of the mean cell and `n_rep` the number of copies of the
input cell in the supercell. The nuclei are classical.

## Options

### Structure and force field

| Option | Default | Meaning |
| --- | --- | --- |
| `CIFFile` (`FrameworkFile`) | | CIF file of the framework |
| `DataFile`, `StylesFile`, `CoefficientsFile` | | LAMMPS data file and the two force-field files, as an alternative to a CIF file |
| `DumpFile` | | LAMMPS dump frame with the coordinates to use (`SinglePoint`, `BenchmarkNVE`) |
| `ForceField` | `UFF4MOF` | Force field for a CIF file |
| `FitFile` (`ForceFieldFile`) | | JSON file with changes to the force field, see below |
| `ForceFieldOverrides` | | The same changes as an object in the input. It has priority over the file |
| `Cutoff` | `12.5` | Lennard-Jones cutoff in A |
| `MixingRule` | `geometric` | `geometric` or `lorentz_berthelot` |
| `ShiftPotential` | `true` | Shift the pair potentials to zero at the cutoff |
| `CoulombStyle` | `none` | `none`, `cut`, `dsf` or `wolf`. The charges come from `_atom_site_charge` in the CIF file, or from the data file |
| `CoulombCutoff`, `CoulombAlpha`, `Dielectric` | `Cutoff`, `0.20`, `1.0` | Cutoff in A, damping in 1/A, dielectric constant |
| `SpecialBonds`, `SpecialBondsLJ`, `SpecialBondsCoul` | `[0, 0, 1]` | Weights of the 1-2, 1-3 and 1-4 pairs |

The changes to the force field can contain `atom_types`, `pair_overrides`, `charge_overrides`,
`bond_overrides`, `angle_overrides`, `dihedral_overrides` and `improper_overrides`. Each rule selects atom types
with `types` and gives new parameters or a different functional form. Tail corrections are not available.
The atom types for the hMOF building blocks (`hmof_typing`) are in [frenkel-ladd-hmof.md](frenkel-ladd-hmof.md).

### State and dynamics

| Option | Default | Meaning |
| --- | --- | --- |
| `Temperature` | `300` | Temperature in K |
| `ExternalPressureAtm` (`PressureAtm`, `PressureBar`, `PressureMPa`) | `0` | External pressure |
| `TimeStepFs` | `1.0` | Time step in fs. Each duration must be a whole number of steps |
| `Thermostat` | `ProjectedLangevin` | Thermostat of the switching: `ProjectedLangevin` or `GlobalCSVR` [7] |
| `MsdThermostat` | `GlobalCSVR` | Thermostat of the run for the springs. `Match` uses `Thermostat` |
| `ThermostatTauFs`, `BarostatTauFs` | `100`, `1000` | Time constants in fs |
| `BarostatMode` | `Triclinic` | `Triclinic`, `Anisotropic`, `Isotropic` or `FixedCell` |
| `NPTDurationPsEach` | `100` | Equilibration, then averaging of the cell, each of this length in ps |
| `MSDDurationPsEach` | `50` | Equilibration, then averaging of the displacements, each in ps |
| `EndpointEquilibrationPs` | `30` | Equilibration at each end of the switching in ps |
| `SwitchDurationPsEach` | `400` | Length of the forward and of the backward switching in ps |
| `Optimizer` | `FIRE` | `FIRE` or `LBFGS`, for the minimizations in a fixed cell |

### Supercell and sampling

| Option | Default | Meaning |
| --- | --- | --- |
| `RunZeroKelvinRelaxation`, `RunExplicitReplication`, `RunPostSwitchQuench` | `true` | Steps 2, 3 and 7 |
| `MinimumAtoms`, `MinimumHeightA`, `MaxAspectRatio`, `MaxReplicationFactor` | `5000`, `25`, `2.0`, `16` | Conditions for the supercell |
| `SupercellFactors` | | `[nx, ny, nz]`, in place of the automatic selection |
| `Nrep` | `1` | Number of copies of the unit cell in the input, for a run with `RunExplicitReplication` set to `false` |
| `Seed` | `29511404` | Seed of the first pair |
| `NumIndependentPairs` | `1` | Number of forward and backward pairs. The other seeds are derived from `Seed` |
| `Seeds` | | A list of seeds, in place of `Seed` and `NumIndependentPairs` |
| `IndependentThermalPreparation` | `false` | Prepare the cell and the springs again for each pair |

### Run control

| Option | Default | Meaning |
| --- | --- | --- |
| `OutputDirectory` | `frenkel_ladd_output` | Directory for the results |
| `ReferencePairDirectory` | | Stored pair directory for `FixedCellFromReference` |
| `PairDirectory`, `PairDirectories` | | Pair directories for `Replay`. A directory with `pair1`, `pair2`, ... is accepted |
| `StrictReplay` | `true` | Compare the stored records with `conditions.json` in `Replay` |
| `Threads` (`NumberOfThreads`) | `1` | Number of threads |
| `Device` | `CPU` | `CPU`, `GPU` or `Auto`. `"UseGPU": true` is the same as `GPU` |
| `Steps` | `1200` | Number of steps of `BenchmarkNVE` |
| `Model` | | Label of the switching protocol, stored with the results. It must agree with `Thermostat` |

The GPU backend loads the CUDA driver at run time. A CUDA toolkit is not necessary to build RASPA3.

## Output

`summary.json` contains the mean of `F` and `G` over the pairs, the standard error (two or more pairs), the
dissipation of each pair and the results of the checks.

| Location | Files |
| --- | --- |
| `static/` | `start.from_cif.data`, `forcefield.styles.in`, `forcefield.coefficients.in`, `cif_topology.json`, `minimum.data`, `replicated.explicit.data`, `equivalence.json` |
| `pairN/`, preparation | `npt_blocks.dat`, `cell_average.dat`, `volume.dat`, `thermal_reference.data`, `force_k.dat`, `switching_reference.data`, `spring_reference.dump` |
| `pairN/`, switching | `forward.dat`, `backward.dat`, `conditions.json`, `numerical.json`, `COM_check.json`, `einstein_endpoint.json`, `geometry.json`, `post_switch_quenched.data` |

A pair directory has all the files that `Replay` and `FixedCellFromReference` need. If a run stops with an
error, `failure.json` gives the stage and the last completed step.

## Checks before you use a result

Each result has `"validated_F": false`. The driver does not decide that a free energy is correct. Examine these
items:

- `abs_dissipation_kJ_mol_atom` must be small in comparison with the precision that you need. If it is not,
  increase `SwitchDurationPsEach`.
- `SE_kJ_mol_atom` is the standard error over the pairs. With shared preparation
  (`"shares_cell_and_springs": true`) it does not include the uncertainty of the cell and of the springs.
- `all_com_passed` must be `true`. The centre of mass stayed in position.
- `all_basins_preserved` must be `true`. The framework came back to the reference structure after the
  switching. If it did not, the framework changed its structure, and one Einstein crystal cannot describe it.
- `einstein_endpoint.total_ratio` must be near 1. The Einstein crystal had the correct mean energy at
  `lambda = 1`. This item is sampled each 100 steps in the second half of the equilibration at `lambda = 1`.

## References

1. D. Frenkel and A. J. C. Ladd, *J. Chem. Phys.* **81**, 3188 (1984).
2. R. Freitas, M. Asta and M. de Koning, *Comput. Mater. Sci.* **112**, 333 (2016),
   [DOI](https://doi.org/10.1016/j.commatsci.2015.10.050).
3. J. M. Polson, E. Trizac, S. Pronk and D. Frenkel, *J. Chem. Phys.* **112**, 5339 (2000).
4. A. K. Rappé, C. J. Casewit, K. S. Colwell, W. A. Goddard III and W. M. Skiff, *J. Am. Chem. Soc.* **114**,
   10024 (1992).
5. M. A. Addicoat, N. Vankova, I. F. Akter and T. Heine, *J. Chem. Theory Comput.* **10**, 880 (2014),
   [DOI](https://doi.org/10.1021/ct400952t).
6. D. E. Coupry, M. A. Addicoat and T. Heine, *J. Chem. Theory Comput.* **12**, 5215 (2016),
   [DOI](https://doi.org/10.1021/acs.jctc.6b00664).
7. G. Bussi, D. Donadio and M. Parrinello, *J. Chem. Phys.* **126**, 014101 (2007).
