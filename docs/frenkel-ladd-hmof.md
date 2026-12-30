# Frenkel-Ladd calculations for hMOFs

The full workflow uses FIRE and projected Langevin switching by default.
Set the MSD thermostat separately. Existing settings that explicitly select
GlobalCSVR (including its legacy model ID) retain that switching protocol.

## Reading a framework CIF

The example below runs a single-point calculation. Use a P1 CIF with
unambiguous labels and a periodic bond list when available. The hMOF profile
uses UFF4MOF and follows the neighbor- and hybridization-based assignment
used by lammps-interface, with explicit building-block conventions for this
library. It does not invoke the Python package.

```json
{
  "SimulationType": "FrenkelLadd",
  "FrenkelLadd": {
    "Mode": "SinglePoint",
    "CIFFile": "framework.cif",
    "ForceField": "UFF4MOF",
    "ForceFieldOverrides": {"hmof_typing": true}
  }
}
```

For the TiM2 fit, supply the numerical R2-P parameter file using `FitFile`.
The profile is enabled when both `Ti_mu3` and `MII_mu3` are present. A
top-level `hmof_typing` boolean in the overrides can select or disable it
explicitly. For Cr3F controls use the profile without the TiM2 fit.

* An oxo bridge shared by Ti and two Mg atoms identifies framework Mg6f3.
  Explicit atom types and final atom type overrides take precedence.
* R2-P carboxylate corrections require two O atoms each bound to a metal
  and the same trigonal carboxylate carbon. A terminal amide C=O uses C_2
  and O_2 with order 2. The amide C-N order is 1.5. Ether oxygen is O_3.
* The profile normalizes aromatic and coordinated carboxylate C-O orders
  to 1.5, even for Kekule bond lists. It assigns order 0.5 to metal-O and
  order 1 to terminal Cr-F and porphyrin Zn-N. The four-coordinate porphyrin
  center uses Zn4+2. These choices can supersede CIF bond-order labels.
* These graph rules are specific to the hMOF building blocks. Inspect the
  assigned types, periodic edges and coefficients before extending them to
  new chemistries. A CIF does not uniquely specify a force field.

For regression checks, compare energy components, atom-resolved forces and
stress at identical cell vectors and Cartesian coordinates in the same
engine. Check coordinate precision and cross-engine arithmetic separately.
Passing a single-point test does not establish finite-temperature sampling
or a converged free energy.
