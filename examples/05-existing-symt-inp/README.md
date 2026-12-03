# Starting from an existing `sym/symt.inp`

`pyrspthon init` reads structure files through ASE, which does not read
`symt.inp`. With a hand-written (or inherited) `sym/symt.inp`, keep it as the
source of truth and run the RSPt setup steps directly, the same ones
`pyrspthon init --make-all` runs:

```bash
cd sym && symt -all && cd ..       # symcof, dta/, atom/, bz/, Makefile
cp dta/length_scale dta/strain_matrix .
make data                          # dataForm and data from dta/
(cd atom && make)                  # atomdens: the starting atomic densities
```

Everything after that works as usual, since `pyrspthon kpts` reads the cell
from `sym/symt.inp`:

```bash
pyrspthon kpts grid                # spts + tetra, reduced with symcof
pyrspthon kpts path                # spts.band + green.inp spectrum block
pyrspthon scf
```

symt's `data` uses the tetrahedron method, which takes the `tetra` file
`kpts grid` writes. For smearing, see [../README.md](../README.md).

`symt.inp` keywords (new block format, RSPt manual): `lengthscale` (a.u.),
`latticevectors` (columns are the vectors), `atoms` (position, Z, `l`attice
or `c`artesian, identity label), `mtradii`, `lmax`, `spinpol`, `fullrel`,
`spinaxis` (x y z and `l`/`c`). The labels `up`/`dn` seed spin-polarized
starting densities; equal labels let symt treat atoms of one element as
equivalent, different labels keep them apart.

To keep a `[basis]` for this calculation in the toml, start it from what
symt made: `pyrspthon basis show >> pyrspthon.toml` (once: a second
`[basis]` table makes the file invalid), then edit it and run
`pyrspthon basis apply`. A type with `orbitals` gets `iest = -1` on its
basis channels unless `iest` names them. symt's 0 flags (shown as `3d = 0`
etc. by `basis show` on a file `pyrspthon init` did not write) can be
deleted for that. Run `pyrspthon basis apply` again after every `make data`.

The legacy positional `symt.inp` format works too, for both symt and
`pyrspthon kpts`.
