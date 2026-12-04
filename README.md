# pyRSPthon

Utilities for setting up, managing, running and analyzing DFT (and DFT+DMFT)
calculations with the FP-LMTO code [RSPt](http://fplmto-rspt.org/).

Parts of this package reimplement helper tools that ship with RSPt
(`runs`, `cub`, `kpath`, `evconv`, plotting scripts) in Python, to make them
easier to use, script and modify.

## Installation

We recommend installing `pyRSPthon` inside a virtual environment (e.g. using `venv` or `uv`).

```sh
# Standard installation
pip install .

# Install with optional dependencies (note the quotes, which are required for zsh/macOS)
pip install ".[symmetry]"  # + spglib-based symmetry validation
pip install ".[kpoints]"   # + kpLib generalized k-point grids
pip install ".[symmetry,kpoints]"

# For development (installs in editable mode)
pip install -e ".[dev]"
```

Requires Python >= 3.10.

## Architecture & Design

`pyRSPthon` follows a layered architectural design separating business logic from the presentation layer:

1. **Layer 1 (Core)**: `orbitals.py` provides underlying data structures.
2. **Layer 2 (I/O & Adapters)**: `read/`, `write/`, and `ase/`. The `read()` functions return custom Data Transfer Objects (e.g. `NamedTuple` or `dataclass` representations of spectra). The `ase` module provides adapters converting core RSPt data to ASE `Atoms` objects.
3. **Layer 3 (Business Logic)**: `kpts/`, `verify/`, `run/`, `relax/`, `basis/` and `setup/`. Contains the core algorithmic logic for k-point generation, green.inp verification, and SCF loop execution.
4. **Layer 4 (Presentation)**: `cli/`. Command-line entry points: `cli/main.py` is the `pyrspthon` dispatcher; every command module provides `add_arguments(parser)` and `run(args)`, and `cli/_app.py` turns `pyrspthon.toml` sections into parser defaults.

**Strict CLI Rule**: CLI scripts in `src/pyRSPthon/cli/` are strictly thin wrappers that handle `argparse` and direct standard I/O. All heavy lifting and logic lives in the core library. This ensures that users can programmatically invoke all functionality by importing from `pyRSPthon.read`, `pyRSPthon.run`, etc.

## Command line tools

Everything is available through one command, `pyrspthon <command>` (also
`python -m pyRSPthon <command>`):

| Command | Purpose |
|---|---|
| `pyrspthon init` | Structure file (CIF, POSCAR, ...) to `sym/symt.inp` (`--reduce` reduces the cell by symmetry); with `--make-all` also `symt -all`, the BZ integration (`--smearing`, `--smearing-width`), the FFT mesh (`--fourier-grid`), `make data`, the `[basis]` of the input file, the starting atoms (`[atoms]`, moments) and `atomdens`; `--atomdens-only` only redoes the last two |
| `pyrspthon kpts grid` / `kpts path` | k-point meshes (`spts`, with cub's tetrahedra in `tetra`) and band paths (`spts.band`) |
| `pyrspthon basis show` / `diff` / `apply` | Show and change the LMTO basis and core configuration (see below) |
| `pyrspthon scf` | SCF (and DMFT) cycles to convergence |
| `pyrspthon run` | A single RSPt run, e.g. post-processing (DOS, bands, fatbands, spectral functions) after setting the `data` prnt flags or `green.inp` yourself; `--keep-density` restores `pot`/`eparm`/`sig` afterwards |
| `pyrspthon relax info` / `check-forces` / `run` | Structural relaxation |
| `pyrspthon verify` | Check `green.inp` against the other input files |
| `pyrspthon plot dos` / `pdos` / `band` / `pband` / `dat` | Plots |
| `pyrspthon config init` / `template` / `show` | Write an input file pre-filled from a structure file / write the commented template / check one and show what each command gets from it |

The command is deliberately not called `rspt`, which is RSPt's own executable.

Worked setups (non-magnetic, ferro- and antiferromagnetic, spin-orbit, from a
CIF or an existing `symt.inp`, DOS/pDOS and bands with `green.inp` or the
LMTO basis) are in [examples/](examples/README.md).

### Input file: `pyrspthon.toml`

Every command reads its settings from `pyrspthon.toml` in the calculation
directory (or `--input FILE`); command line flags override them. Keys are the
long option names (`fsq_conv` or `fsq-conv`); relative paths are relative to
the file. Typos, wrong types and invalid choices are errors.

```toml
[launcher]                 # shared by scf, run and relax
command = "mpirun -n 64 rspt"

[scf]
fsq_conv = 1e-9
max_iter = 80

[kpoints.grid]             # pyrspthon kpts grid
nk = [12, 12, 12]

[relax]                    # all relax subcommands ...
fix = ["1", "3:z"]
[relax.run]                # ... or only one
cell = true

[plot]                     # style of all plot commands
dpi = 200
[plot.band]
emin = -0.5
```

Repeatable options (`--fix`) add to the file's list. `pyrspthon config show`
validates the whole file.

#### Starting from a structure file

`pyrspthon config init` writes the commented template with the settings that
follow from a structure file filled in, as a starting point:

```bash
pyrspthon config init Fe.cif     # writes pyrspthon.toml
pyrspthon init                   # sym/symt.inp, symt -all, smearing, data, atomdens
pyrspthon kpts grid              # spts + tetra, reduced with symcof
pyrspthon scf                    # (pyrspthon kpts path: spts.band for bands)
```

- `[structure]`: the structure file and `make_all = true`. The structure is
  used exactly as given; `--reduce` reduces it by symmetry to the primitive
  cell with spglib and writes `reduce = true` (a CIF usually holds the conventional
  cell, e.g. 4 atoms for fcc, whose band path is the simple-cubic one). `spinpol`/`moments` (3d, 4f, 5f
  magnets) and `fullrel` (Z >= 57) are suggested as comments.
- `smearing = "tetrahedron"`: symt's default, the linear tetrahedron method
  (`kpts grid` writes the `tetra` file). `green.inp` needs Fermi smearing:
  `--smearing fermi|gaussian|methfessel-paxton`, with
  `--smearing-width 2.5mRy|400K|...` (default 0.0025 Ry) and `--mp-order`.
- `[kpoints.grid] nk` from a k-point spacing (`--kspacing`, default 0.03 1/Å
  without 2π). The mesh is only reduced later, with symcof.
- `[kpoints.path] path`: the first continuous segment of ASE's path for the
  Bravais lattice.
- `--with-basis` runs `symt` and `stick` in a scratch directory and writes
  pyrspthon's default basis (symt's orbitals, the default tails) into
  `[basis]` (needs the RSPt binaries). Without it, `pyrspthon init` writes
  `[basis]` into the file itself.

Coordinates within `--pad-tol` (default 1e-4) of a multiple of 1/24 are
written as that fraction in full (`0.333333` -> 1/3): symt compares
positions to machine precision and would miss symmetry otherwise.

#### Magnetic order and starting atoms

`moments` takes a moment per element or per site (1-based, in the order of
the structure file; a site overrides its element):

```toml
[structure]
moments = { Fe = 2.2 }             # all Fe atoms
moments = { 1 = 2.0, 2 = -2.0 }    # per site (an antiferromagnet)
moments = { 1 = "up", 2 = "dn" }   # symt's own tags
```

Its sign becomes the `up`/`dn` label of `symt.inp`; for these labels symt
builds spin-polarized starting atoms (`atom/data_<Z>.<label>`, majority by
Hund's rule). The size of a numeric moment then sets the split of the open
shell (f, else d, else the outermost p or s) in those atoms: (n + m)/2
majority and (n - m)/2 minority electrons. The tags keep symt's atoms. Moments
in the structure file (extended-xyz `initial_magmoms`) count as numeric.

`[atoms.<element>]` (or `[atoms.<element>.<label>]`, e.g. `[atoms.Ni.up]`)
replaces shells of symt's neutral starting atom:

```toml
[atoms.Ni]
configuration = "[Ar] 3d=8 4s=2"   # symt: 3d9 4s1; "3d=5,3" gives the split
```

The atoms must stay neutral. symt's own inputs are kept as `*.symt`, and
`pyrspthon init --atomdens-only` redoes the starting atoms and `atomdens`
after a change. See [examples/03-antiferromagnet-NiO](examples/03-antiferromagnet-NiO).

Disordered (partially occupied) sites are refused, and so are
`--reduce`/`--symmetrize` for a structure that carries per-site magnetic
moments (spglib works by element and would drop them).

The output checks of `scf`, `run` and `relax` stop RSPt when the energy
parameter of a basis channel has the wrong number of radial nodes;
`--warn-node-count` (`warn_node_count = true`) makes that a warning. A
channel without basis functions (an l that its energy set has no orbital
for) only augments that set's basis functions inside the sphere. When its
energy, which follows the occupied centre of gravity, gives it a node too
many, pyrspthon only warns: RSPt never uses the node count, the augmentation
is continuous across that boundary. In the case tested (Cu at +3 %, symt's
tails) the flag appeared in one iteration only, and the run converged
0.2 mRy below the one with that channel pinned to -1. A channel pulled *below* its n window, towards a
deeper shell, still stops the run. See
[examples/README.md](examples/README.md) for a basis that avoids it.

### LMTO basis and core configuration

symt chooses the orbitals and the core from Z. The `[basis]` section of
`pyrspthon.toml` is the source of truth for the basis: `pyrspthon init`
writes pyrspthon's default basis into it for every type it does not cover
(the whole section when there is none, the default `tails` when it has
none), then applies it. `pyrspthon basis apply` writes it to both `dataForm`
and `data` (`make data` regenerates `data` from `dataForm`), with `*.orig`
backups. Start from the current basis:

```bash
pyrspthon basis show >> pyrspthon.toml   # the current basis, as [basis]
# edit it, then
pyrspthon basis diff                     # what would change
pyrspthon basis apply --reset            # write it; start the SCF afresh
```

```toml
[basis]
tails = [-0.3, -1.5, -2.3]         # tail energies kappa^2 (Ry), numbered from 1

[basis.types.Ni]                   # element, type label, or type number
orbitals = ["4s", "4p", "3d", "3s", "3p"]          # the default tails
iest = { 4s = 20, 4p = 21 }        # the other basis channels: -1
```

- **Default tails.** pyrspthon's default is `tails = [-0.3, -1.5, -2.3]`,
  all negative; symt writes `[0.3, -2.3, -1.5]`. A positive κ² puts a pole in
  the structure constants on the sphere |k+G|² = κ². A k-point within about
  1e-5 Ry of it gives ghost states (eigenvalue sums of -1e8 Ry), and within
  about 3e-5 Ry the SCF does not converge. The chance of a mesh hitting that
  grows with the number of k-points and the cell volume: for one-atom fcc/bcc
  cells about 2-3 % at 32³ and 7-9 % at 48³ for κ² = 0.3; supercells and
  lattice-constant scans hit it more often. Negative tails have no pole.

- **Core states.** `"[Ar]"` is a noble-gas core, `"3d"` a full shell, `"3p=0"` an empty
  (reference) state, `"5f5/2=2"` one j with an occupation, and
  `{ state = "5f5/2=2", flag = 2 }` sets a core flag. `zval` is updated.
- **Orbitals.** A list gives the default tails: every orbital in energy set
  1 (valence s, p, d, f) gets tails 1-3, semicore orbitals (set 2 and up)
  tails 1-2 (symt gives d and f only two). The third tail lowers the total
  energy by 0.1-0.9 mRy/atom for d (Na, Si, Cu, Al, Fe) and 0.1-0.5 for f
  (Gd, Ce, U), and outweighs dropping symt's positive tail. f needs the
  shallow tail too: without -0.3 it loses 0.1-1.4 mRy/atom. A table
  gives the tails yourself: `{ 4s = [1, 2, 3], 3d = [1, 2] }`. Semicore orbitals (set 2 and higher)
  that the core lists as occupied leave the core, with a warning.
- **Energy sets.** For each l the highest n goes in energy set 1 and the next
  n in set 2 (semicore), and so on. A set has a single principal quantum
  number per l (`nqu`), so two n of one l always need different sets.
  `sets = [["4s", "4p", "4d"], ["3d", "3s", "3p"]]` groups them yourself, set 1
  first. Every orbital goes in exactly one set. A state named only in `sets`
  (3s, 3p above) gets no basis functions: it only sets that set's n, and
  `iest` may name it.
- **Energy-parameter flags.** By default every basis channel gets `iest = -1`:
  the band centre, recomputed in every RSPt run. symt writes 0, which RSPt
  treats as -1 only in the first run (without an `eparm` file). After that
  RSPt mixes a 0 channel, together with the potential, towards the centre
  of gravity of the occupied l character in its set. For the 3d of Cu and
  Fe, and the Ni 3s, the second iteration then has a node too many ("Wrong
  node count"). The basis `pyrspthon init` writes therefore has -1 on symt's basis
  channels. An explicit `iest` (including 0) is kept. Channels without basis functions keep 0, so they follow that centre
  of gravity. Forcing them to -1 raised the total energy (Cu, Fe and NiO:
  18-72 mRy).
- **Explicit arrays.** `bases`, `nqu` and `iest` can be given instead; `basis show`
  uses them only when the compact form cannot reproduce a file.
- **Tails are global and numbered by position.** Changing the κ² of tail 2 changes it
  for every type that uses tail 2, including types `[basis]` does not mention.
  Appending tails is safe.
- **Types not mentioned keep their basis** in `pyrspthon basis apply`
  (`pyrspthon init` writes a table for them first). Element settings apply to
  all types of that element, and a type label or number overrides them.
- **Checks.** The edit is checked before anything is written. It catches an occupied
  core state that is also a valence orbital, tail numbers out of range, and
  RSPt's own core-flag rules.
- **Flags.** Core flags and `iest` are checked against what RSPt's `cored`/`valcore`,
  `readin` and `seteparm`/`senenus` actually do with them (summarised in
  `pyRSPthon/basis/flags.py`). Settings RSPt would stop on, or that would overfill
  a shell, are errors. Settings RSPt silently ignores or reinterprets produce
  warnings, for example flag 3 (scalar, no SIC), flag -2, unknown values, and
  iest 9 on a basis channel.
- **Restart files.** `--reset` moves `pot`, `eparm`, their `*_last` copies, `convergence` and
  `jacob*` aside, so the next SCF starts from atomic densities.
- **`init --make-all`.** It first writes pyrspthon's default basis into the input file for
  the types `[basis]` does not cover (and the default `tails` if it has none), then applies
  `[basis]` after regenerating the files, so the input file stays the source of truth.

### Standalone scripts

The original scripts remain and share the same code (and input file):

| Script | Same as |
|---|---|
| `py_runs` | `pyrspthon scf`: drive RSPt SCF (and DMFT) cycles to convergence (replacement for `runs`) |
| `plot_dos` / `plot_pdos` | `pyrspthon plot dos` / `pdos`: plot total / cluster-projected density of states (`dos.dat`, `pdos-*.dat`) |
| `plot_band` / `plot_pband` | `pyrspthon plot band` / `pband`: plot (projected) band structures / spectral functions (`band.data`, `pband-*.data`, `bandfile_*`, `fatbands.*`, `eigenvalues`) |
| `plot_dat` | `pyrspthon plot dat`: plot DMFT real/imag datasets (`real-*.dat`, `imag-*.dat`, hybridization, self-energies, ...) |
| `rspt_structure` | `pyrspthon init`: convert any ASE-readable structure (CIF, POSCAR, ...) to `sym/symt.inp`, optionally driving `symt -all` + `stick` to a runnable calculation directory |
| `rspt_kpts` | `pyrspthon kpts`: generate k-point meshes (`spts`, `tetra`) and band paths (`spts.band`) — a non-interactive replacement for `cub`/`kpath` |
| `rspt_verify` | `pyrspthon verify` |
| `rspt_relax` | `pyrspthon relax`: structural relaxation: symmetry-allowed internal positions (via `deltatau`, with RSPt forces or energy-only) and/or cell (volume + shape, energy-only). Subcommands `info`, `check-forces`, `run` |

`rspt_relax` notes: use `--restart-density reset` (restarting from the previous
density with `keep` can falsely converge in 2-3 iterations on a wrong state);
run `rspt_relax check-forces` on a new system before trusting forces (they are
refused for fully relativistic, spin-polarised and DFT+U/DMFT runs); RSPt forces are noisy at
the ~1e-3 Ry/Bohr level, so use `--fmax` accordingly. Every evaluation is
cached in `relax/evaluations.json`, so an interrupted run resumes for free. The
muffin-tin radii are kept (`--mt-radii keep`); a cell change makes `v`-type radii
follow the volume, `--mt-radii fixed` makes them absolute (backups `*.orig`). The reference cell is stored in `relax/reference.json` so cell runs restart correctly.

Position optimisers (`--method`): with RSPt forces the default (`auto`) is ASE's
BFGS (`ase-bfgs`; `ase-fire` also available) on Atoms kept in the symcof-allowed
space; `--fmax` (Ry/Bohr) is then the largest per-atom cartesian force, and a
failed SCF stops the run at the last good geometry. This needs `sym/symt.inp` in
the cartesian frame of `symcof`, otherwise `auto` falls back to `trust-bfgs`: a
trust-region BFGS that rejects bad steps and recovers from failed SCFs (`--fmax`
per deltatau coefficient). Energy-only runs use finite-difference `trust-bfgs`;
`--method nelder-mead` is derivative-free (robust against noisy gradients, more SCFs).
Logs and trajectory of the ASE optimisers are in `relax/ase.log` and `relax/ase.traj`.

An ASE calculator is available as `pyRSPthon.ase.calculator.RSPt` (`forces="fd"`
gives finite-difference forces where RSPt forces are refused). Attach
`calc.constraint(atoms, fix_atoms=..., ase_constraints=[FixAtoms(...), ...])`
(an `RSPtConstraint`) to use any ASE optimiser: it projects onto the intersection
of the symcof symmetry and the constraints. `relax(..., ase_constraints=[FixAtoms([0]),
FixCartesian(2, mask=(False, False, True))])` takes the same ASE objects (0-based
indices of `sym/symt.inp`) alongside the `fix_atoms` strings. ASE's own `FixSymmetry` must not be
used: spglib can find a larger group than symcof.

Degrees of freedom can be frozen with `--fix` and `--fix-cell` (both repeatable, values keep
their starting values):

```bash
rspt_relax run --fix 1 --fix 3:z rspt          # atom 1 of sym/symt.inp fixed, z of atom 3 fixed
rspt_relax run --fix 2-4:xy --fix type:5 rspt  # atoms 2-4 in x,y; every site of symcof type 5
rspt_relax run --fix 1:c rspt                  # fractional coordinate along lattice vector c
rspt_relax run --cell --fix-cell volume rspt   # shape relaxation at constant volume
rspt_relax run --cell --fix-cell c rspt        # keep the length of lattice vector c
rspt_relax info --fix 3:z --fix-cell a         # dry run: what the constraints leave free
```

RSPt moves symmetry-equivalent atoms together, so a constraint on one atom also constrains its
equivalents (and fixing `a` in a tetragonal cell fixes `b`); this is logged, and to avoid it the
symmetry must be lowered first. Fixing a lattice length is only possible when the allowed cell
deformations do not rotate that vector (orthorhombic/tetragonal/hexagonal axes); otherwise fix
`volume`/`shape` instead.

All plot tools accept `--output FILE` for non-interactive figure export and
`-d DIR` to point at a calculation directory.

## Library

```python
from pyRSPthon.read import read            # auto-dispatch on filename
from pyRSPthon.read import extract_dos, extract_pdos, extract_dat
from pyRSPthon.ase import read_symt, write_symt   # ASE Atoms <-> symt.inp
from pyRSPthon.run import runs             # SCF driver, importable
from pyRSPthon.datafile import DataFile    # lossless data/dataForm editing
from pyRSPthon.basis import spec_from_table, build, apply   # [basis] specs
```

**Important k-point invariant**: `rspt_kpts` reduces meshes using only the
symmetry operations RSPt itself knows (parsed from `symcof`); see
`pyRSPthon/kpts/` before changing that.

## License

GPL-3.0-or-later.
