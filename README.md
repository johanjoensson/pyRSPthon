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
3. **Layer 3 (Business Logic)**: `kpts/`, `verify/`, and `run/`. Contains the core algorithmic logic for k-point generation, green.inp verification, and SCF loop execution.
4. **Layer 4 (Presentation)**: `cli/`. Command-line entry points. 

**Strict CLI Rule**: CLI scripts in `src/pyRSPthon/cli/` are strictly thin wrappers that handle `argparse` and direct standard I/O. All heavy lifting and logic lives in the core library. This ensures that users can programmatically invoke all functionality by importing from `pyRSPthon.read`, `pyRSPthon.run`, etc.

## Command line tools

| Command | Purpose |
|---|---|
| `py_runs` | Drive RSPt SCF (and DMFT) cycles to convergence (replacement for `runs`) |
| `plot_dos` / `plot_pdos` | Plot total / cluster-projected density of states (`dos.dat`, `pdos-*.dat`) |
| `plot_band` / `plot_pband` | Plot (projected) band structures / spectral functions (`band.data`, `pband-*.data`, `bandfile_*`, `fatbands.*`, `eigenvalues`) |
| `plot_dat` | Plot DMFT real/imag datasets (`real-*.dat`, `imag-*.dat`, hybridization, self-energies, ...) |
| `rspt_structure` | Convert any ASE-readable structure (CIF, POSCAR, ...) to `sym/symt.inp`, optionally driving `symt -all` + `stick` to a runnable calculation directory |
| `rspt_kpts` | Generate k-point meshes (`spts`) and band paths (`spts.band`) — a non-interactive replacement for `cub`/`kpath` |
| `rspt_relax` | Structural relaxation: symmetry-allowed internal positions (via `deltatau`, with RSPt forces or energy-only) and/or cell (volume + shape, energy-only). Subcommands `info`, `check-forces`, `run` |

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
```

**Important k-point invariant**: `rspt_kpts` reduces meshes using only the
symmetry operations RSPt itself knows (parsed from `symcof`); see
`pyRSPthon/kpts/` before changing that.

## License

GPL-3.0-or-later.
