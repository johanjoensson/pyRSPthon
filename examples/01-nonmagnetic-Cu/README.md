# Non-spin-polarized fcc Cu from a CIF

`Cu.cif` holds the conventional cubic cell (4 atoms). `reduce = true`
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
section is symt's default basis. pyrspthon gives the energy parameters of
all basis channels `iest = -1` (the band centre, recomputed every
iteration), except 4s/4p, which keep symt's 20/21. With symt's own 0,
RSPt sets them only in the first run and then mixes them towards the
centre of gravity of the occupied l character. The Cu 3d energy then goes
from 0.559 to 0.571 Ry, which in the second iteration's potential has a node
too many, and `pyrspthon scf` stops with "Wrong node count"
(`--warn-node-count` makes that a warning instead).

Check the first iterations in `out` (MT overlap `2S/d`, energy parameters,
boundary densities); `pyrspthon scf` stops on the problems it can detect.

Variations:
- Keep the conventional cell: remove `reduce = true`.
- Generate this file instead: `pyrspthon config init Cu.cif --reduce`.
- Denser or coarser mesh: change `nk`, or `pyrspthon kpts grid -n 12 12 12`.
