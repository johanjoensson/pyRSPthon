# Spin-polarized ferromagnet: bcc Fe

`spinpol = true` makes a spin-polarized setup. `moments = { Fe = 2.2 }` sets
the starting moment of every Fe atom. In `symt.inp` a positive moment
becomes the identity label `up` (negative: `dn`), which makes symt build
spin-polarized starting densities. The size goes into the starting atom:
`pyrspthon init` splits the open Fe 3d shell of `atom/data_26.up` into 4.6
majority and 2.4 minority electrons (symt's own `up` atom has the full Hund's
rule split, 5 and 2). Use `moments = { Fe = "up" }` for symt's split, and an
`[atoms.Fe]` table for another configuration:

```toml
[atoms.Fe]
configuration = "[Ar] 3d=6 4s=2"     # instead of symt's 3d7 4s1
```

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], atomdens
pyrspthon kpts grid
pyrspthon scf
```

The `[basis]` is pyrspthon's default basis (all-negative tails, three for
4s, 4p and 3d), and the basis channels get `iest = -1` (band centre), as in
[01-nonmagnetic-Cu](../01-nonmagnetic-Cu).

An element key sets all atoms of an element alike; a site number (1-based, in
the order of the structure file) sets one atom and overrides its element:
`moments = { 1 = 2.2, 2 = -2.2 }`. For an antiferromagnet see
[03-antiferromagnet-NiO](../03-antiferromagnet-NiO).
