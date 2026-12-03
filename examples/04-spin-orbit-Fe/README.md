# Spin-orbit coupling (`fullrel`): bcc Fe

`fullrel = true` makes symt set up a fully relativistic calculation (the
`f-rel` flag in `data`). The spin axis sets the magnetization direction;
symt removes the symmetry operations that do not preserve it, so `symcof`
(and with it the k-mesh reduction) has fewer operations than the crystal.

`spinaxis` is written in **lattice coordinates** of the cell in `symt.inp`.
This example keeps the conventional cubic cell, where lattice `[0, 0, 1]` is
cartesian z. In the primitive bcc cell (`primitive = true`) the same
direction is `[1, 1, 0]`, because the primitive vectors are (-1,1,1)/2,
(1,-1,1)/2 and (1,1,-1)/2. Without `spinaxis`, a spin-polarized `fullrel`
setup gets lattice `[0, 0, 1]`.

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], atomdens
pyrspthon kpts grid         # without time reversal
pyrspthon scf
```

Non-magnetic spin-orbit (e.g. Pt): `fullrel = true` without `spinpol`,
`moments` and `spinaxis`. Without a spin axis symt keeps the full group (48
operations for fcc Pt); with one it keeps only the operations that preserve
it (4 for lattice `[0, 0, 1]` of the primitive fcc cell), which only makes
the calculation more expensive.

Check `symt.out` (or `pyrspthon init --make-all`, which prints the number of
operations symt kept) to see what a spin axis costs.
