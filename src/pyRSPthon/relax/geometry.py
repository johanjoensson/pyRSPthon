"""
Mapping between reduced coordinates (x, v, a) and ASE structures.
"""

import os

import numpy as np
from ase.units import Bohr

from ..read import read_symcof_types


class SymmetryError(ValueError):
    pass


def reference_sites(directory, basis, cell_params, reference, tol=1e-3):
    """
    Index of the `reference` atom for every symcof site (order of the basis),
    allowing for a global origin shift between symt.inp and symcof.
    """
    types = read_symcof_types(os.path.join(directory, "symcof"))
    L = cell_params.length_scale0
    raw = np.array([s.tau for t in types for s in t.sites])
    ref = reference.positions
    cell = reference.cell[:]
    # symcof positions are cartesian (units of the length scale) for some
    # cells and lattice coordinates for others (e.g. hexagonal): try both
    candidates = [raw * L * Bohr, raw @ np.asarray(cell)]
    last_err = None
    for taus in candidates:
        for shift in [np.zeros(3)] + [ref[i] - taus[0] for i in range(len(ref))]:
            try:
                return basis.site_map(ref, taus + shift, cell=cell, tol=tol)
            except ValueError as err:
                last_err = err
    raise SymmetryError(f"Reference atoms do not match symcof: {last_err}")


def deformation(cell_params, v, a):
    """Deformation gradient F (new = F @ old, columns) for the cell (v, a)."""
    strain0_inv = np.linalg.inv(cell_params.strain0)
    return np.exp(v / 3.0) * cell_params.strain_matrix(a) @ strain0_inv


def atoms_at(reference, sites, basis, cell_params, x, v=0.0, a=()):
    """Atoms (reference order) for coefficients x and cell parameters (v, a)."""
    F = deformation(cell_params, v, a if len(a) else np.zeros(cell_params.nshape))
    atoms = reference.copy()
    atoms.set_cell(np.asarray(reference.cell[:]) @ F.T, scale_atoms=False)
    pos = reference.positions.copy()
    pos[sites] = reference.positions[sites] @ F.T
    u = basis.to_cartesian(x) * Bohr * (cell_params.length_scale(v) / cell_params.length_scale0)
    pos[sites] += u
    atoms.set_positions(pos)
    return atoms


def forces_from_gradient(basis, sites, natoms, gradient, length_ratio=1.0):
    """
    Cartesian forces (natoms, 3; eV/Angstrom) for an energy gradient w.r.t.
    the deltatau coefficients (Ry per unit coefficient). A unit coefficient
    moves the sites by B * length_ratio Bohr (length_ratio = L(v)/L0), so
    F = -pinv(B * length_ratio)^T g. basis.gradient(forces_h) is expressed
    in the reference metric: use length_ratio=1 for it.
    """
    from ase.units import Ry

    f_sites = -np.linalg.pinv(basis.B).T @ np.asarray(gradient, float) / length_ratio
    forces = np.zeros((natoms, 3))
    forces[sites] = f_sites.reshape(-1, 3) * Ry / Bohr
    return forces
