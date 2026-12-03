# Antiferromagnet: NiO (AFM-II)

The magnetic cell is the 4-atom rhombohedral cell (2 Ni, 2 O), with
alternating Ni moments along [111]. The moments are per site, so they come
from the structure file: `NiO_afm.xyz` is an extended-xyz file with an
`initial_magmoms` column (ASE reads it; a POSCAR or CIF does not carry
moments). `pyrspthon init` writes them as the `up`/`dn` labels:

```
atoms
 4
 0.000000000000000   0.000000000000000   0.000000000000000  28 l up # Ni up
 0.500000000000000   0.500000000000000   0.500000000000000  28 l dn # Ni dn
 0.250000000000000   0.250000000000000   0.250000000000000  8 l a # O a
 0.750000000000000   0.750000000000000   0.750000000000000  8 l a # O a
```

Do not set `primitive = true` here: spglib reduces by element only and would
collapse the magnetic cell to 2 atoms.

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], atomdens
pyrspthon kpts grid
pyrspthon scf
```

`[basis.types.Ni]` applies to both Ni types (`up` and `dn`); O keeps symt's
basis. `fourier_grid = [40, 40, 40]` replaces symt's 32×32×32 interstitial
FFT mesh: with it the Fourier argument of the small O spheres is only 4, and
`pyrspthon scf` stops with "Fourier mesh is not dense enough" (it needs 6;
36×36×36 gives 5).

To make the file from ASE: set `atoms.set_initial_magnetic_moments([...])`
and `ase.io.write("NiO_afm.xyz", atoms, format="extxyz")`. Alternatively
write `sym/symt.inp` with `up`/`dn` labels yourself; see
[05-existing-symt-inp](../05-existing-symt-inp).
