# Non-spin-polarized fcc Cu from a CIF

`Cu.cif` holds the conventional cubic cell (4 atoms). `primitive = true`
reduces it to the 1-atom fcc cell; without it the structure is used exactly
as given. Spin polarization is off unless asked for (`spinpol`, or nonzero
moments).

```bash
pyrspthon init              # sym/symt.inp, symt -all, tetrahedra, data,
                            # [basis], atomdens
pyrspthon kpts grid         # spts + tetra (16x16x16, reduced with symcof)
pyrspthon scf
```

`smearing = "tetrahedron"` is symt's linear tetrahedron method; `pyrspthon
kpts grid` writes the `tetra` file it needs next to `spts`. The `[basis]`
section is symt's default basis with the Cu 3d and semicore 3s/3p energy
parameters pinned to the centre of their bands (`iest = -1`); with symt's
own flags they can drift out of the band in the second iteration and
`pyrspthon scf` stops with "Wrong node count" (`--warn-node-count` makes
that a warning instead).

Check the first iterations in `out` (MT overlap `2S/d`, energy parameters,
boundary densities); `pyrspthon scf` stops on the problems it can detect.

Variations:
- Keep the conventional cell: remove `primitive = true`.
- Generate this file instead: `pyrspthon config init Cu.cif --primitive`.
- Denser or coarser mesh: change `nk`, or `pyrspthon kpts grid -n 12 12 12`.
