# Example setups

Each directory is a small, self-contained starting point: a `pyrspthon.toml`
(checked by `pyrspthon config show`), a structure file or RSPt input where
needed, and a README with the commands. Copy a directory and adapt it.

| Directory | What it shows |
|---|---|
| [01-nonmagnetic-Cu](01-nonmagnetic-Cu) | Start from a `.cif`: non-spin-polarized fcc Cu, cell reduced on request, MT radii method |
| [02-ferromagnet-Fe](02-ferromagnet-Fe) | Spin-polarized ferromagnet (bcc Fe), starting moments per element |
| [03-antiferromagnet-NiO](03-antiferromagnet-NiO) | Antiferromagnet: per-site moments from an extended-xyz file (AFM NiO) |
| [04-spin-orbit-Fe](04-spin-orbit-Fe) | Fully relativistic (spin-orbit, `fullrel`) with a spin axis |
| [05-existing-symt-inp](05-existing-symt-inp) | Start from an existing `sym/symt.inp` |
| [06-existing-directory](06-existing-directory) | Use pyrspthon in a calculation directory that already exists |
| [07-dos-pdos-green](07-dos-pdos-green) | DOS and projected DOS with the Green's function method (`green.inp`) |
| [08-dos-pdos-lmto](08-dos-pdos-lmto) | DOS and l-projected DOS in the LMTO basis (prnt flags 64/65, tetrahedra) |
| [09-bands-green](09-bands-green) | Band structure / spectral function with `green.inp` |

## The usual sequence

```bash
pyrspthon config init structure.cif   # or copy one of these pyrspthon.toml files
pyrspthon init                        # sym/symt.inp, symt -all, BZ integration,
                                      # data (+ [basis]), atomdens
pyrspthon kpts grid                   # spts + tetra, reduced with symcof only
pyrspthon scf                         # SCF to convergence
```

With `make_all = true`, `pyrspthon init` runs symt, writes the
Brillouin-zone integration (`smearing`, below), runs `make data`, writes
pyrspthon's default basis into `[basis]` for the types it does not cover,
applies `[basis]` and builds `atomdens` (the atomic starting densities, with the
Makefile symt wrote in `atom/`). It needs the RSPt binaries (`symt`,
`stick`, `atom`, and `make`), found through `rspt_bin_dir`, `$RSPTHOME/bin`
or the `PATH` (`atom` only next to `stick` or in those directories). Every setting in a `pyrspthon.toml` can also be given on the
command line, which overrides the file. `pyrspthon config show` lists what
each command gets from the file.

## Things to know

**Brillouin-zone integration.** The examples use symt's default, the
linear tetrahedron method (`smearing = "tetrahedron"`, `kmetho = 1` in
`dta/brillouin_zone_integration`). It needs a `tetra` file next to `spts`:
`pyrspthon kpts grid -n N1 N2 N3` writes both, numbered as cub numbers them
(same files as cub for the same mesh, shift and supercell map; `--cub-map`
uses the map in `bz/cub.inp`, `--no-tetra` writes `spts` only). A kpLib
mesh (`--min-distance`) has no tetrahedra and needs smearing. `pyrspthon
scf`/`run` stop before RSPt when `tetra` is missing or belongs to another
`spts`.

Any `green.inp` in the directory switches on the Green's function code,
which requires Fermi smearing (`kmetho = 0`), so the `green.inp` examples
(07, 09) switch the converged directory over first, see there. In
`[structure]` (or `init --smearing ...`):

| Setting | `kmetho` | Meaning |
|---|---|---|
| `smearing = "tetrahedron"` | 1 | symt's default; `config init` writes it |
| `smearing = "fermi"` | 0 | Fermi–Dirac smearing, `smearing_width` = kT (needed for `green.inp`/DMFT) |
| `smearing = "gaussian"` | 2 | Gaussian smearing of width `smearing_width` |
| `smearing = "methfessel-paxton"` | 2 | Methfessel–Paxton of order `mp_order` (default 1) |

`smearing_width` is in Ry, or a string with a unit: `"2.5mRy"`, `"0.03eV"`,
`"400K"` (default 0.0025 Ry). The cutoff (`dE/W`) is written as 64 widths.
In a directory set up otherwise (05, 06), edit
`dta/brillouin_zone_integration` by hand, e.g. for Fermi smearing:

```
 (i6)
     0
 (/ 2f12.0, i6)
       W(Ry)        dE/W     .
      0.0025         64.     0
```

then run `make data` and `pyrspthon basis apply` (see the next point).

**Fourier mesh.** `fourier_grid = [n1, n2, n3]` in `[structure]` (or
`init --fourier-grid`) replaces symt's interstitial FFT mesh in
`dta/fourier_grid`. `pyrspthon scf` stops with "Fourier mesh is not dense
enough" when the Fourier argument of an MT radius is below 6; small spheres
need a finer mesh, see [03-antiferromagnet-NiO](03-antiferromagnet-NiO).

**Wrong node count.** RSPt marks an energy parameter whose radial solution
has the wrong number of nodes (`npr(mt) .ne. npr` in "Energy parameters" in
`out`); `pyrspthon scf`/`run`/`relax` then stop with "Wrong node count for
type T, energy set E, l L" when that channel has basis functions (or has
fewer nodes than expected); on a channel without basis functions a node too
many is only a warning, since such a channel only augments its set inside
the sphere. With symt's default flags, 3d (and semicore
3s/3p) energy parameters of transition metals can drift out of their band
in the first iterations. The examples 01-04 pin them to the band centre in
`[basis]` (`iest = -1`). `--warn-node-count` (`warn_node_count = true` in
`[scf]`, `[run]` or `[relax]`) turns the stop into a warning.

**`make data` rebuilds `dataForm` from `dta/`.** Changing a file in `dta/` and
running `make data` overwrites what `pyrspthon basis apply` changed in
`dataForm` and `data`. With a `[basis]` section in the toml, run
`pyrspthon basis apply` again after every `make data`.

**MT radii** (`mtradii` in `[structure]`, written to `symt.inp`; from symt's
source, `sym/symt_etc.c` — the RSPt manual is out of date here):

| `mtradii` | Method |
|---|---|
| 0 | Smallest radius that keeps the core leakage acceptable (small spheres) |
| 1 | Slater atomic radii, shrunk where neighbours would come within 95 % of touching |
| 2 | Slater atomic radii without any overlap check |
| 3 | Elk's algorithm, R ∝ 1 + 0.25 Z^(1/3), grown until spheres are 95 % of touching (symt's default) |

Check the `2S/d` column of "Nearest neighbors" in `out` after the first
iteration: it must stay below 1, and about 0.95 is good.

**The structure is used exactly as given.** A CIF usually holds the
conventional cell (4 atoms for fcc). Only `reduce = true` /
`--reduce` reduces it, by element only, so never for a magnetic supercell.

**Rounded coordinates are completed.** symt compares positions to machine
precision, so a special position rounded in a CIF (`0.333333`) breaks the
symmetry it should find (hcp Mg: 4 operations instead of 12). `pyrspthon
init` writes coordinates within `pad_tol` (default 1e-4) of a multiple of
1/24 as that fraction in full and says how many it changed; `pad_tol = 0`
writes them as given. Operations with a fractional translation (screw axes,
glide planes) are never in `symcof`; `init` lists them separately from
operations symt dropped.

**k-points.** Meshes are reduced only with the operations in `symcof`, plus
time reversal only with `time_reversal = true`. Time reversal is exact
without spin-orbit coupling (collinear magnets included) and for non-magnetic
spin-orbit runs; `kpts grid` refuses it for spin-polarized `fullrel` runs
without inversion, where E(k) and E(-k) differ.
