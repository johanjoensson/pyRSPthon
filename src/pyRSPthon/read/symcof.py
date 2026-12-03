"""
Parser for RSPt symcof files (written by `symt` as symt.out).

Only the header and the symmetry-operation matrices are parsed; the per-type
Euler-angle and harmonics blocks are left to the RSPt tools themselves.

The rotation matrices in symcof are in CARTESIAN coordinates. These are the
only symmetry operations RSPt knows about at runtime — any k-point mesh must
be reduced with exactly these (see pyRSPthon.kpts).
"""

from collections import namedtuple
import numpy as np

SymcofGroup = namedtuple("SymcofGroup", ["rotations", "spins"])


def read_symcof(fname="symcof"):
    """
    Read the group header and rotation matrices of a symcof file.

    Parameters:
    ===========
    fname: str - path to the symcof file (or symt.out)

    Returns:
    ========
    SymcofGroup with
      rotations: (ngrp, 3, 3) float array - CARTESIAN rotation matrices
      spins: int - 1 (non spin polarized) or 2 (spin polarized/relativistic)
    """
    with open(fname, "rt") as f:
        next(f)  # format line " (2i6)"
        fields = next(f).split()
        ngrp, spins = int(fields[0]), int(fields[1])
        next(f)  # format line " (/ 3f18.14 / ...)"
        rotations = np.empty((ngrp, 3, 3))
        for i in range(ngrp):
            comment = next(f)
            if not comment.lstrip().startswith("c"):
                raise ValueError(
                    f"Expected 'c Element' comment line in {fname}, got {comment!r}"
                )
            for row in range(3):
                rotations[i, row] = [float(x) for x in next(f).split()[:3]]
    return SymcofGroup(rotations=rotations, spins=spins)


def rotations_in_lattice_basis(rotations, cell):
    """
    Convert cartesian rotation matrices to (integer) matrices acting on
    fractional (lattice) coordinates: H = A^-1 P A with A columns = lattice
    vectors (cell rows are the lattice vectors, so A = cell.T).

    Returns an (ngrp, 3, 3) integer array; raises if any matrix is not
    integer within tolerance (which would mean ops incompatible with cell).
    """
    A = np.asarray(cell).T
    Ainv = np.linalg.inv(A)
    frac = np.einsum("ij,njk,kl->nil", Ainv, rotations, A)
    rounded = np.rint(frac)
    if not np.allclose(frac, rounded, atol=1e-6):
        raise ValueError(
            "Symmetry operations are not integer in the lattice basis; "
            "the symcof file does not match this cell."
        )
    return rounded.astype(int)


def validate_against_spglib(atoms, group: SymcofGroup, symprec=1e-5):
    """
    Cross-check a symcof group against spglib's analysis of the structure.

    Returns a dict report with the spglib space group, the two group orders,
    the rotations that spglib finds only with a fractional translation
    (screw axes, glide planes in this origin: symt does not keep those,
    e.g. 12 of the 24 of hcp) and the other rotations symt did not keep
    ("weeded_ops": a spin axis, up/dn labels, or positions that are not
    exact). Requires spglib.
    """
    import spglib

    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.get_atomic_numbers())
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    spg_rotations = np.unique(dataset.rotations, axis=0)
    shifts = np.asarray(dataset.translations, dtype=float)
    shifts = np.abs(shifts - np.rint(shifts))
    pure = {tuple(r.flatten()) for r, t in zip(dataset.rotations, shifts) if np.all(t < 1e-4)}

    symcof_frac = rotations_in_lattice_basis(group.rotations, atoms.cell[:])
    symcof_set = {tuple(r.flatten()) for r in symcof_frac}
    spglib_set = {tuple(r.flatten()) for r in spg_rotations}

    return {
        "spacegroup": f"{dataset.international} ({dataset.number})",
        "symcof_order": len(symcof_set),
        "spglib_order": len(spglib_set),
        "weeded_ops": sorted((spglib_set & pure) - symcof_set),
        "nonsymmorphic_ops": sorted(spglib_set - pure - symcof_set),
        "extra_ops": sorted(symcof_set - spglib_set),
    }


SymcofSite = namedtuple("SymcofSite", ["tau", "euler", "inversion"])
SymcofType = namedtuple("SymcofType", ["sites", "harmonics"])


def read_symcof_types(fname="symcof"):
    """
    Read the per-type blocks of a symcof file (sites, Euler angles and
    harmonics), the part read_symcof skips.

    Returns:
    ========
    list (one entry per type) of SymcofType with
      sites: list of SymcofSite(tau (3,) cartesian in units of the length
             scale, euler (3,) angles (alpha, beta, gamma), inversion bool)
      harmonics: list of (l, [(m, complex c)]) in file order
    """
    with open(fname, "rt") as f:
        lines = f.read().splitlines()

    pos = 0
    ngrp = int(lines[1].split()[0])
    pos = 2 + 1 + 4 * ngrp  # (2i6), header, format, 4 lines per element
    while "types, nthdim" not in lines[pos]:
        pos += 1
    ntype = int(lines[pos].split()[0])
    pos += 1
    while not lines[pos].lstrip().startswith("Harmonics for type"):
        pos += 1

    types = []
    for _ in range(ntype):
        pos += 1  # "Harmonics for type n"
        nsites = int(lines[pos].split()[0])
        pos += 1
        sites = []
        for _ in range(nsites):
            tau = [float(x) for x in lines[pos].split()[:3]]
            fields = lines[pos + 1].split()
            euler = [float(x) for x in fields[:3]]
            inversion = int(fields[3]) < 0
            sites.append(SymcofSite(np.array(tau), np.array(euler), inversion))
            pos += 2
        nharm = int(lines[pos].split()[0])
        pos += 1
        harmonics = []
        for _ in range(nharm):
            l = int(lines[pos].split()[0])
            ncomp = int(lines[pos + 1].split()[0])
            pos += 2
            comps = []
            for _ in range(ncomp):
                fields = lines[pos].split()
                comps.append(
                    (int(fields[0]), complex(float(fields[1]), float(fields[2])))
                )
                pos += 1
            harmonics.append((l, comps))
        types.append(SymcofType(sites=sites, harmonics=harmonics))
        while pos < len(lines) and not lines[pos].lstrip().startswith(
            "Harmonics for type"
        ):
            if lines[pos].startswith("#"):
                break
            pos += 1
    return types
