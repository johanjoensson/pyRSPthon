"""
Set up an RSPt calculation directory from a structure: sym/symt.inp, then
(optionally) symt -all and stick to produce dataForm and data.
"""

import os
import shutil
import subprocess

from numpy import array

from pyRSPthon.run.binaries import find_rspt_binary


def check_ordered(atoms, path="structure"):
    """
    Raise ValueError for partially occupied or mixed sites (as ASE reads
    them from a CIF): RSPt needs an ordered crystal.
    """
    occupancy = atoms.info.get("occupancy") or {}
    for site, species in occupancy.items():
        if len(species) > 1 or any(abs(occ - 1.0) > 1e-6 for occ in species.values()):
            mixed = ", ".join(f"{sym} {occ:g}" for sym, occ in species.items())
            raise ValueError(
                f"{path}: site {site} is disordered ({mixed}); RSPt needs an "
                "ordered structure (make a supercell or a virtual-crystal input first)"
            )


def load_structure(path, primitive=False, symmetrize=False, symprec=1e-5):
    """
    Read a structure file (anything ASE reads: CIF, POSCAR, ...) the way
    `pyrspthon init` and `pyrspthon config init` both see it: optionally
    refined with spglib, optionally reduced to the primitive cell. Moments
    and RSPt settings are added later by prepare_atoms.
    """
    import ase.io

    from pyRSPthon.ase.atoms import primitive_atoms, symmetrize_atoms

    atoms = ase.io.read(path)
    check_ordered(atoms, path)
    n_given = len(atoms)
    changed = []
    if symmetrize:
        _refuse_magnetic(atoms, path, "--symmetrize / symmetrize = true")
        atoms = symmetrize_atoms(atoms, symprec=symprec)
        changed.append("symmetrized")
    if primitive:
        _refuse_magnetic(atoms, path, "--primitive / primitive = true")
        atoms = primitive_atoms(atoms, symprec=symprec)
        changed.append("reduced to the primitive cell")
    if changed and len(atoms) != n_given:
        atoms.info["reduced_from"] = (n_given, " and ".join(changed))
    return atoms


def _refuse_magnetic(atoms, path, option):
    """
    spglib works by element only and drops the moments: refuse to change
    the cell of a structure that carries per-site magnetic moments.
    """
    if (abs(atoms.get_initial_magnetic_moments()) > 0).any():
        raise ValueError(
            f"{path} carries per-site magnetic moments; {option} would look at the "
            "elements only and drop them (e.g. collapse an antiferromagnetic cell). "
            "Use the structure as given, or remove the moments from the file and "
            "set them afterwards with moments = [...]"
        )


def reduction_note(atoms):
    """
    A one-line notice when load_structure changed the number of atoms
    (None otherwise). spglib works by element only, so a supercell made
    for magnetic order is collapsed too.
    """
    reduced = atoms.info.get("reduced_from")
    if reduced is None:
        return None
    n_given, how = reduced
    return (
        f"The cell went from {n_given} to {len(atoms)} atoms ({how}, by element "
        "only, as asked); without --symmetrize/--primitive the cell is used as "
        "given, e.g. a supercell for antiferromagnetic order"
    )


def parse_moments(moment_args, atoms):
    """
    Apply --moments SYMBOL=VALUE settings to the initial magnetic moments.
    """
    magmoms = atoms.get_initial_magnetic_moments()
    symbols = atoms.get_chemical_symbols()
    for setting in moment_args:
        symbol, _, value = setting.partition("=")
        if not value:
            raise ValueError(f"--moments takes SYMBOL=VALUE, got {setting!r}")
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"--moments {setting!r}: {value!r} is not a number") from None
        indices = [i for i, s in enumerate(symbols) if s == symbol]
        if not indices:
            raise ValueError(f"No atoms with symbol {symbol!r} in the structure")
        signs = {int(m > 0) - int(m < 0) for m in magmoms[indices]} - {0}
        if len(signs) > 1:
            raise ValueError(
                f"--moments {setting}: the structure file gives the {symbol} atoms "
                "moments of both signs (e.g. antiferromagnetic order); one moment "
                f"per element would make them all equal. Leave {symbol} out of moments"
            )
        magmoms[indices] = value
    atoms.set_initial_magnetic_moments(magmoms)


def write_fourier_grid(path, grid):
    """
    Set the interstitial FFT mesh (ft1 ft2 ft3) in dta/fourier_grid,
    keeping the rest of symt's line ((/ 3i6, 4x, 2i1, 2i6)).
    """
    grid = [int(n) for n in grid]
    if len(grid) != 3 or min(grid) < 1:
        raise ValueError(f"fourier_grid takes three positive integers, got {grid}")
    with open(path) as f:
        lines = f.read().splitlines()
    if len(lines) < 3 or "3i6" not in lines[0]:
        raise ValueError(f"{path}: not symt's fourier_grid block")
    rest = lines[2][18:] or "    00     2     0"
    lines[2] = "".join(f"{n:6d}" for n in grid) + rest
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def make_all(rundir, bin_dir=None, bz=None, atomdens=True, fourier_grid=None):
    """
    Run the RSPt setup chain in rundir: symt -all in rundir/sym, then
    stick form > dataForm (in dta/) and stick dataForm > data, then the
    atomic densities (atom/ -> atomdens) RSPt starts from.

    bz: optional dict(method=..., width=..., mp_order=...) for
        dta/brillouin_zone_integration (see setup.bz), written before
        `make data`. None keeps symt's (the tetrahedron method).
    fourier_grid: optional [n1, n2, n3] FFT mesh for dta/fourier_grid
        (None keeps symt's).
    Returns a list of one-line descriptions of what was done.
    """
    symt = find_rspt_binary("symt", bin_dir)
    stick = find_rspt_binary("stick", bin_dir)
    if symt is None or stick is None:
        raise RuntimeError(
            "Could not find the RSPt binaries 'symt' and 'stick'. "
            "Set $RSPTHOME or pass --rspt-bin-dir."
        )
    symdir = os.path.join(rundir, "sym")
    subprocess.run([symt, "-all"], cwd=symdir, check=True)

    # `data` is built by the Makefile symt generated (dta/Makefile sticks
    # panel_data and form into dataForm, then `stick dataForm > data`). It
    # needs a top-level length_scale file (runsl rewrites it per volume) and
    # stick on the PATH.
    dta_dir = os.path.join(rundir, "dta")
    length_scale = os.path.join(rundir, "length_scale")
    if not os.path.exists(length_scale) and os.path.exists(
        os.path.join(dta_dir, "length_scale")
    ):
        shutil.copy(os.path.join(dta_dir, "length_scale"), length_scale)
    done = ["symt -all"]
    if bz is not None:
        from pyRSPthon.setup.bz import FILENAME, describe, write_bz_integration

        kmetho, width, _, nsmw = write_bz_integration(os.path.join(dta_dir, FILENAME), **bz)
        done.append(f"BZ integration: {describe(kmetho, width, nsmw)}")
    if fourier_grid is not None:
        write_fourier_grid(os.path.join(dta_dir, "fourier_grid"), fourier_grid)
        done.append(f"Fourier grid {' x '.join(map(str, fourier_grid))}")
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(stick) + os.pathsep + env.get("PATH", "")
    subprocess.run(["make", "data"], cwd=rundir, env=env, check=True)
    done.append("make data")
    if atomdens:
        build_atomdens(rundir, stick, bin_dir)
        done.append("atomdens (atom/)")
    return done


def build_atomdens(rundir, stick, bin_dir=None):
    """
    Build rundir/atomdens with the Makefile symt wrote in atom/ (runs
    $(RSPTHOME)/bin/atom per element, then stick). The atom program is
    taken from next to stick or from bin_dir / $RSPTHOME/bin, never from
    the PATH alone (other programs are called atom too). A failed build
    leaves no empty atomdens behind.
    """
    import tempfile

    atom_dir = os.path.join(rundir, "atom")
    if not os.path.exists(os.path.join(atom_dir, "Makefile")):
        raise RuntimeError(f"{atom_dir}/Makefile not found: did symt -all run?")
    candidates = [os.path.join(os.path.dirname(stick), "atom")]
    if bin_dir:
        candidates.insert(0, os.path.join(bin_dir, "atom"))
    if "RSPTHOME" in os.environ:
        candidates.append(os.path.join(os.environ["RSPTHOME"], "bin", "atom"))
    atom = next((c for c in candidates if os.path.isfile(c) and os.access(c, os.X_OK)), None)
    if atom is None:
        raise RuntimeError(
            "Could not find RSPt's 'atom' program (looked next to stick, in "
            "--rspt-bin-dir and $RSPTHOME/bin) to build atomdens. Everything else "
            f"is set up; build it later with: (cd {atom_dir} && make)"
        )
    target = os.path.join(rundir, "atomdens")
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(stick) + os.pathsep + env.get("PATH", "")
    with tempfile.TemporaryDirectory() as home:
        # the Makefile runs $(RSPTHOME)/bin/atom: point RSPTHOME at the atom found
        os.symlink(os.path.dirname(os.path.abspath(atom)), os.path.join(home, "bin"))
        env["RSPTHOME"] = home
        result = subprocess.run(["make"], cwd=atom_dir, env=env,
                                capture_output=True, text=True)
    if result.returncode or not os.path.exists(target) or os.path.getsize(target) == 0:
        if os.path.exists(target) and os.path.getsize(target) == 0:
            os.remove(target)
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-5:])
        raise RuntimeError(
            f"Building atomdens in {atom_dir} failed (make exited with "
            f"{result.returncode}):\n{tail}"
        )


def prepare_atoms(
    atoms,
    spinpol=False,
    fullrel=False,
    spinaxis=None,
    mtradii=None,
    lmax=None,
    moments=(),
):
    """
    Store the RSPt settings in atoms.info (read by write_symt) and set the
    initial magnetic moments from SYMBOL=VALUE strings. Modifies atoms.
    """
    parse_moments(moments, atoms)
    if spinpol:
        atoms.info["spinpol"] = True
    if fullrel:
        atoms.info["fullrel"] = True
    if spinaxis is not None:
        atoms.info["spinaxis"] = array(spinaxis)
    if mtradii is not None:
        atoms.info["mtradii"] = mtradii
    if lmax is not None:
        atoms.info["lmax"] = lmax
    return atoms


def write_input(atoms, rundir=".", pad_tol=None, report=None):
    """
    Write rundir/sym/symt.inp. Returns its path. pad_tol: see
    pyRSPthon.ase.atoms.pad_coordinates (None: the default); report: a
    dict that receives what write_symt did (padded, max_shift).
    """
    from pyRSPthon.ase import write_symt
    from pyRSPthon.ase.atoms import PAD_TOL

    symdir = os.path.join(rundir, "sym")
    os.makedirs(symdir, exist_ok=True)
    done = write_symt(atoms, prefix=symdir, pad_tol=PAD_TOL if pad_tol is None else pad_tol)
    if report is not None:
        report.update(done)
    return os.path.join(symdir, "symt.inp")
