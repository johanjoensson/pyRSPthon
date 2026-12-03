"""
Default settings derived from a structure: the values `pyrspthon config
init` fills into a fresh pyrspthon.toml.

Everything here is a starting point, not a converged choice: the k-mesh
follows from a k-point spacing, the band path from ASE's special points for
the Bravais lattice, and magnetism/relativity are only suggested (as
comments) from the elements present.
"""

import math
import os

import numpy as np

# Default k-point spacing (1/Å, reciprocal lattice without the 2π factor).
DEFAULT_KSPACING = 0.03

# Rough starting moments (μ_B) for elements that are usually magnetic; the
# f elements get symt's "up" tag (Hund's rule on the open f shell).
_MOMENT_3D = {"Cr": 2.0, "Mn": 3.0, "Fe": 2.2, "Co": 1.6, "Ni": 0.6}
_MOMENT_4F = "up"
_MOMENT_5F = "up"
_LANTHANIDES = (
    "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb".split()
)
_ACTINIDES = "Pa U Np Pu Am Cm Bk Cf".split()

# Z from which spin-orbit coupling (fullrel) is suggested.
FULLREL_Z = 57


def kmesh(cell, kspacing=DEFAULT_KSPACING):
    """
    Monkhorst-Pack divisions n_i = ceil(|b_i| / kspacing), b_i the
    reciprocal lattice vectors (1/Å, no 2π) of cell (Å, rows).
    """
    if kspacing <= 0:
        raise ValueError(f"the k-point spacing must be positive, got {kspacing}")
    reciprocal = np.linalg.inv(np.asarray(cell, dtype=float)).T
    lengths = np.linalg.norm(reciprocal, axis=1)
    return [max(1, math.ceil(length / kspacing - 1e-9)) for length in lengths]


def band_path(cell):
    """
    A band path for cell from ASE's special points.

    Returns (path, lattice name, ASE's full path). path is the first
    continuous segment of ASE's path, comma-separated so that multi-letter
    labels (X1, M2, ...) survive; pyRSPthon.kpts.path writes one continuous
    path only.
    """
    from ase.cell import Cell
    from ase.dft.kpoints import parse_path_string

    bandpath = Cell(np.asarray(cell, dtype=float)).bandpath(npoints=0)
    segments = parse_path_string(bandpath.path)
    lattice = Cell(np.asarray(cell, dtype=float)).get_bravais_lattice().name
    # green.inp takes one character per point: stop before the first
    # multi-character label (X1, M2, ...) and keep at most 20 segments
    labels = []
    for lab in segments[0]:
        if len(lab) != 1:
            break
        labels.append(lab)
    labels = labels[:21]
    path = ",".join(labels) if len(labels) >= 2 else None
    return path, lattice, bandpath.path


def suggested_moments(symbols):
    """{SYMBOL: moment} starting moments for the usually magnetic elements present."""
    moments = {}
    for symbol in dict.fromkeys(symbols):
        if symbol in _MOMENT_3D:
            moments[symbol] = _MOMENT_3D[symbol]
        elif symbol in _LANTHANIDES:
            moments[symbol] = _MOMENT_4F
        elif symbol in _ACTINIDES:
            moments[symbol] = _MOMENT_5F
    return moments


def space_group(atoms, symprec=1e-5):
    """The spglib space group symbol of atoms, or None without spglib."""
    try:
        import spglib
    except ImportError:
        return None
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.get_atomic_numbers())
    return spglib.get_spacegroup(cell, symprec=symprec)


def suggest_settings(
    atoms,
    structure_path,
    toml_dir=".",
    kspacing=DEFAULT_KSPACING,
    reduce=False,
    symmetrize=False,
    symprec=1e-5,
    smearing="tetrahedron",
    smearing_width=None,
    mp_order=None,
):
    """
    The settings to fill into a pyrspthon.toml for atoms (as read by
    load_structure with the same reduce/symmetrize/symprec).

    Returns (values, notes, hints):
    - values: {(section, key): value} set in the file;
    - notes: {(section, key): comment} replacing the line's comment;
    - hints: {(section, key): value} written commented out (suggestions).
    """
    rel = os.path.relpath(os.path.abspath(structure_path), os.path.abspath(toml_dir))
    values = {
        ("structure", "structure"): rel,
        ("structure", "make_all"): True,
    }
    if reduce:
        values[("structure", "reduce")] = True
    if symmetrize:
        values[("structure", "symmetrize")] = True
    if symprec != 1e-5:
        values[("structure", "symprec")] = symprec
    notes = {}
    hints = {}
    if smearing is not None:
        from pyRSPthon.setup.bz import DEFAULT_WIDTH, _K_PER_RY

        values[("structure", "smearing")] = smearing
        if smearing == "tetrahedron":
            notes[("structure", "smearing")] = (
                "BZ integration; kpts grid writes spts + tetra (green.inp: \"fermi\")"
            )
        else:
            width = DEFAULT_WIDTH if smearing_width is None else smearing_width
            values[("structure", "smearing_width")] = width
            what = "kT" if smearing == "fermi" else "width"
            notes[("structure", "smearing_width")] = (
                f"Ry ({what}; {width * _K_PER_RY:.0f} K); or \"2.5mRy\", \"400K\""
            )
            notes[("structure", "smearing")] = (
                "BZ integration (symt's default: tetrahedron)"
            )
        if smearing == "methfessel-paxton":
            values[("structure", "mp_order")] = 1 if mp_order is None else mp_order

    symbols = atoms.get_chemical_symbols()
    file_moments = atoms.get_initial_magnetic_moments()
    from_file = {s for s, m in zip(symbols, file_moments) if m != 0}
    if from_file:
        # The structure file sets per-site moments: symt.inp gets them as
        # up/dn labels and is spin polarized anyway; say so explicitly.
        values[("structure", "spinpol")] = True
        notes[("structure", "spinpol")] = (
            f"the structure file sets moments on {', '.join(sorted(from_file))}"
        )
    moments = {s: m for s, m in suggested_moments(symbols).items() if s not in from_file}
    if moments:
        if not from_file:
            hints[("structure", "spinpol")] = True
        hints[("structure", "moments")] = moments
        notes[("structure", "moments")] = "magnetic elements present; starting guesses"
    if max(atoms.get_atomic_numbers()) >= FULLREL_Z:
        heavy = sorted({s for s, z in zip(symbols, atoms.get_atomic_numbers()) if z >= FULLREL_Z})
        hints[("structure", "fullrel")] = True
        notes[("structure", "fullrel")] = f"heavy elements ({', '.join(heavy)}): spin-orbit"

    values[("kpoints.grid", "nk")] = kmesh(atoms.cell[:], kspacing)
    notes[("kpoints.grid", "nk")] = f"k-point spacing {kspacing:g} 1/Å (no 2π); converge this"

    path, lattice, full = band_path(atoms.cell[:])
    if path is None:
        hints[("kpoints.path", "path")] = "G,X"
        notes[("kpoints.path", "path")] = (
            f"{lattice}: ASE's path {full} has multi-character labels, which "
            "green.inp cannot hold; pick single-letter points"
        )
        return values, notes, hints
    values[("kpoints.path", "path")] = path
    note = f"{lattice} lattice"
    if not reduce:
        note += " of the cell as given"
    if full.replace(",", "") != path.replace(",", "") or "," in full:
        note += f"; ASE's full path is {full}"
    notes[("kpoints.path", "path")] = note
    return values, notes, hints


def header_lines(atoms, structure_path, reduce, symprec=1e-5):
    """Comment lines describing the structure the file was made from."""
    lines = [
        f"Generated by `pyrspthon config init` from {os.path.basename(structure_path)}",
        f"Formula {atoms.get_chemical_formula()}, {len(atoms)} atom{'' if len(atoms) == 1 else 's'} in the "
        f"{'reduced' if reduce else 'given'} cell",
    ]
    group = space_group(atoms, symprec)
    if group is not None:
        lines.append(f"Space group (spglib): {group}")
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    lines.append(
        f"Cell: a={a:.4f} b={b:.4f} c={c:.4f} Å, "
        f"α={alpha:.2f} β={beta:.2f} γ={gamma:.2f}°"
    )
    return lines
