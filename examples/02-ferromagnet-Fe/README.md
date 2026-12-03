# Spin-polarized ferromagnet: bcc Fe

`spinpol = true` makes a spin-polarized setup. `moments = ["Fe=2.2"]` sets
the starting moment of every Fe atom; in `symt.inp` a positive moment
becomes the identity label `up` (negative: `dn`), which makes symt build
spin-polarized starting densities.

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], atomdens
pyrspthon kpts grid
pyrspthon scf
```

The `[basis]` pins the Fe 3d and semicore energy parameters to their band
centres, as in [01-nonmagnetic-Cu](../01-nonmagnetic-Cu).

`moments` sets all atoms of an element alike. For different moments on atoms
of the same element (an antiferromagnet), see
[03-antiferromagnet-NiO](../03-antiferromagnet-NiO).
