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


def load_structure(path, reduce=False, symmetrize=False, symprec=1e-5):
    """
    Read a structure file (anything ASE reads: CIF, POSCAR, ...) the way
    `pyrspthon init` and `pyrspthon config init` both see it: optionally
    refined with spglib, optionally reduced by symmetry (reduce). Moments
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
    if reduce:
        _refuse_magnetic(atoms, path, "--reduce / reduce = true")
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
            "set them afterwards per site: moments = { 1 = 2.0, 2 = -2.0 }"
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
        "only, as asked); without --symmetrize/--reduce the cell is used as "
        "given, e.g. a supercell for antiferromagnetic order"
    )


TAGS = {"up": 1, "+": 1, "dn": -1, "down": -1, "-": -1}


def _moment_value(setting):
    """KEY=VALUE -> (key, (sign, size or None)); a tag has no size."""
    key, _, value = str(setting).partition("=")
    key, value = key.strip(), value.strip()
    if not key or not value:
        raise ValueError(f"moments take KEY=VALUE (element or site number = moment or up/dn), got {setting!r}")
    if value.lower() in TAGS:
        return key, (TAGS[value.lower()], None)
    try:
        m = float(value)
    except ValueError:
        raise ValueError(
            f"moments {setting!r}: {value!r} is not a number or up/dn"
        ) from None
    return key, ((m > 0) - (m < 0), abs(m) or None)


def parse_moments(moment_args, atoms):
    """
    Apply the moments settings ELEMENT=VALUE or SITE=VALUE (1-based site
    number, in the order of the structure file) to atoms; a site setting
    overrides its element's. VALUE is a moment (its sign gives the up/dn
    label of symt.inp, its size the spin split of the starting density) or
    one of symt's own tags up/dn (Hund's rule, as symt fills it).

    Moments in the structure file count as numeric moments. Stores the
    sizes per site (None: a tag or no moment) in atoms.info["moment_sizes"].
    """
    magmoms = atoms.get_initial_magnetic_moments()
    # an up/dn label read from a symt.inp is a tag, not a moment of 1
    labels = atoms.info.get("labels") or [None] * len(atoms)
    sizes = list(atoms.info.get("moment_sizes") or [
        None if label in ("up", "dn") else (abs(m) or None) for m, label in zip(magmoms, labels)
    ])
    symbols = atoms.get_chemical_symbols()
    by_element, by_site = [], []
    for setting in moment_args:
        key, value = _moment_value(setting)
        (by_site if key.isdigit() else by_element).append((key, value, setting))
    for symbol, (sign, size), setting in by_element:
        indices = [i for i, s in enumerate(symbols) if s == symbol]
        if not indices:
            raise ValueError(f"moments {setting!r}: no {symbol!r} atoms in the structure")
        signs = {int(m > 0) - int(m < 0) for m in magmoms[indices]} - {0}
        if len(signs) > 1:
            raise ValueError(
                f"moments {setting}: the structure file gives the {symbol} atoms "
                "moments of both signs (e.g. antiferromagnetic order); one moment "
                f"per element would make them all equal. Set them per site "
                f"(site number = moment) or leave {symbol} out"
            )
        for i in indices:
            magmoms[i] = sign * (size or 1.0)
            sizes[i] = size
    for key, (sign, size), setting in by_site:
        i = int(key) - 1
        if not 0 <= i < len(atoms):
            raise ValueError(f"moments {setting!r}: site {key} outside 1..{len(atoms)}")
        magmoms[i] = sign * (size or 1.0)
        sizes[i] = size
    atoms.set_initial_magnetic_moments(magmoms)
    atoms.info["moment_sizes"] = [s if m else None for s, m in zip(sizes, magmoms)]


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


def make_all(rundir, bin_dir=None, bz=None, atomdens=True, fourier_grid=None, starts=None):
    """
    Run the RSPt setup chain in rundir: symt -all in rundir/sym, then
    stick form > dataForm (in dta/) and stick dataForm > data, then the
    atomic densities (atom/ -> atomdens) RSPt starts from.

    bz: optional dict(method=..., width=..., mp_order=...) for
        dta/brillouin_zone_integration (see setup.bz), written before
        `make data`. None keeps symt's (the tetrahedron method).
    fourier_grid: optional [n1, n2, n3] FFT mesh for dta/fourier_grid
        (None keeps symt's).
    starts: optional {(Z, label): setup.atomdens.Start}: the atom/ inputs
        to rewrite (occupations, moments) before atomdens is built.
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
    # symt just wrote fresh atom inputs: drop the copies of older ones
    import glob

    for stale in glob.glob(os.path.join(rundir, "atom", "data_*.symt")):
        os.remove(stale)
    if starts:
        from pyRSPthon.setup.atomdens import write_starts

        changed = write_starts(rundir, starts)
        if changed:
            done.append(f"starting configurations ({', '.join(changed)})")
    if atomdens:
        build_atomdens(rundir, stick, bin_dir)
        done.append("atomdens (atom/)")
    return done


def remake_atomdens(rundir, bin_dir=None, starts=None):
    """
    Rewrite the atom/ inputs from starts (see make_all) and rebuild
    atomdens, without running symt again. Returns the rewritten inputs.
    """
    stick = find_rspt_binary("stick", bin_dir)
    if stick is None:
        raise RuntimeError("Could not find the RSPt binary 'stick'. Set $RSPTHOME or pass --rspt-bin-dir.")
    from pyRSPthon.setup.atomdens import write_starts

    changed = write_starts(rundir, starts or {})
    build_atomdens(rundir, stick, bin_dir)
    return changed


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
