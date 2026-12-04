# Antiferromagnet: NiO (AFM-II)

The magnetic cell is the 4-atom rhombohedral cell (2 Ni, 2 O), with
alternating Ni moments along [111]. A conventional rocksalt CIF (8 atoms,
all Ni alike) cannot express this order: start from a file with the
magnetic cell. `NiO_afm.xyz` holds it; any format ASE reads will do.

The moments are set per site, by the site's number in the structure file
(1-based):

```toml
[structure]
moments = { 1 = 2.0, 2 = -2.0 }
```

`pyrspthon init` writes their signs as symt's `up`/`dn` labels:

```
atoms
 4
 0.000000000000000   0.000000000000000   0.000000000000000  28 l up # Ni up
 0.500000000000000   0.500000000000000   0.500000000000000  28 l dn # Ni dn
 0.250000000000000   0.250000000000000   0.250000000000000  8 l a # O a
 0.750000000000000   0.750000000000000   0.750000000000000  8 l a # O a
```

symt builds a spin-polarized starting atom for each label, and the size of the
moment sets its spin split. `[atoms.Ni]` replaces symt's Ni 3d9 4s1 atom with
3d8 4s2. The moment of 2 then splits the 3d shell into 5 majority and 3 minority
electrons (`atom/data_28.up` and `atom/data_28.dn`; symt's own files stay
next to them as `*.symt`):

```toml
[atoms.Ni]
configuration = "[Ar] 3d=8 4s=2"     # or "[Ar] 3d=5,3 4s=2": majority,minority
```

Other ways to give the same order:

- `moments = { 1 = "up", 2 = "dn" }`: symt's own tags. symt fills the open
  shell by Hund's rule (with symt's atom: 3d 5 + 4, a moment of 1).
- An `initial_magmoms` column in an extended-xyz file (ASE reads it; a POSCAR
  or CIF does not carry moments). It counts like numeric site moments.
- A `sym/symt.inp` with `up`/`dn` labels written by hand; see
  [05-existing-symt-inp](../05-existing-symt-inp).

A per-element moment (`moments = { Ni = 2.0 }`) sets both Ni alike. It is
refused when the structure file already gives them opposite moments.

Do not set `reduce = true` here: spglib reduces by element only and would
collapse the magnetic cell to 2 atoms.

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], starting atoms, atomdens
pyrspthon kpts grid
pyrspthon scf
```

After changing `[atoms]` or the moment sizes,
`pyrspthon init --atomdens-only` rewrites the atom inputs and rebuilds
`atomdens` without rerunning symt. Changing a moment's sign changes the
labels, which needs a full `pyrspthon init`.

`[basis.types.Ni]` applies to both Ni types (`up` and `dn`). Both tables are
pyrspthon's default basis (all-negative tails, three for every valence orbital);
without `[basis.types.O]`, `pyrspthon init` would write it into the file. `fourier_grid = [40, 40, 40]` replaces symt's 32×32×32 interstitial
FFT mesh. With symt's mesh, the Fourier argument of the small O spheres is
only 4, and `pyrspthon scf` stops with "Fourier mesh is not dense enough"
(it needs 6; 36×36×36 gives 5).
