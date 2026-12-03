# DOS and projected DOS with the Green's function method

The Green's function machinery is switched on by a `green.inp` in the
calculation directory. It needs Fermi smearing (`kmetho = 0` in
`dta/brillouin_zone_integration`, see [../README.md](../README.md)); the
LMTO DOS in [08-dos-pdos-lmto](../08-dos-pdos-lmto) needs tetrahedra
instead. Converge the SCF first. Examples 01-04 use the tetrahedron method,
so switch the converged directory to Fermi smearing and converge again:

```bash
pyrspthon init --smearing fermi        # symt, data, [basis] again; pot and spts stay
pyrspthon scf                          # a few iterations from the converged pot
```

then:

```bash
cp ../07-dos-pdos-green/green.inp .    # adapt the clusters to your types
pyrspthon verify                       # checks types, l, energy sets, ...
pyrspthon run                          # one run; pot/eparm restored after
pyrspthon plot dos                     # dos.dat
pyrspthon plot pdos                    # pdos-<id>.dat, clusters from the toml
mv green.inp green.inp.dos             # before continuing any SCF
```

`green.inp` blocks:
- `energymesh`: number of points, energy window (Ry, E_F = 0) and the
  imaginary part `eim` (the broadening; 0.01 is a good start, too small
  gives noise).
- `spectrum`: `Dos` writes `dos.dat` and one `pdos-<id>.dat` per cluster
  (spin-resolved when spin-polarized); `Proj` adds orbital-resolved columns.
  (`Pdos`, seen in older inputs, is not a flag: RSPt ignores it.)
- `cluster`, one per set of orbitals: `norb U? Id<name>`, then
  `type l energy-set site basis`. Types are numbered as in `data` (and
  `symt.out`); the site picks one of the equivalent sites of the type
  (1, unless you have a reason); basis 0 is spherical harmonics, 3 cubic harmonics for d. The name
  after `Id` names the output file: `IdNiUp_d` gives `pdos-NiUp_d.dat`.

For non-magnetic or ferromagnetic setups, one cluster per element and l is
enough, e.g. `1 2 1 1 3` for the d states of type 1.
