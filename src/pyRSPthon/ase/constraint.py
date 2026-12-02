"""
ASE constraint keeping an Atoms object inside the geometries RSPt can
represent: the symcof-allowed site displacements (deltatau harmonics) and
cell deformations (volume + invariant shape modes), intersected with the
user constraints (relax.constraints.Constraints).

ase.constraints.FixSymmetry cannot be used instead: it derives the group with
spglib from the Atoms, which can be larger than the symcof group (magnetic
order, labels), and RSPt then silently runs in the wrong symmetry. Stacking
FixAtoms etc. on top of a symmetry projector is not a substitute for the
combined constraint either: projecting one after the other does not give the
intersection of the allowed spaces.
"""

import numpy as np
from ase.constraints import FixConstraint
from ase.geometry import find_mic
from ase.units import Bohr

from ..relax.geometry import deformation


class RSPtConstraint(FixConstraint):
    """
    Parameters:
    ===========
    reference: Atoms in the geometry the directory was set up for
    sites: index of the reference atom of every symcof site
           (relax.geometry.reference_sites)
    basis: DisplacementBasis
    cell_params: CellParameters
    Q: (ndof, nfree) orthonormal free directions of the deltatau coefficients
       (Constraints.Q); all coefficients when None
    Pc: (1 + nshape, nfree_cell) free directions of the cell parameters
        (Constraints.Pc); all when None
    x0: deltatau coefficients the fixed directions keep (default zeros)
    p0: cell parameters (v, a...) the fixed directions keep (default zeros)
    adjust_cell: when False the cell is kept at p0

    Atoms that are not symcof sites keep their (deformed) reference position.
    A rigid rotation of the cell cannot be represented and is dropped.

    The constraint has no `todict`: ASE can only read back its built-in
    constraints, so trajectory writers skip it (the file stays readable).
    """

    def __init__(self, reference, sites, basis, cell_params, Q=None, Pc=None,
                 x0=None, p0=None, adjust_cell=True):
        self.reference = reference.copy()
        self.reference.set_constraint()
        self.sites = np.asarray(sites, int)
        self.basis = basis
        self.cell_params = cell_params
        ndof = basis.ndof
        ncell = 1 + cell_params.nshape
        self.Q = np.eye(ndof) if Q is None else np.asarray(Q, float).reshape(ndof, -1)
        self.Pc = np.eye(ncell) if Pc is None else np.asarray(Pc, float).reshape(ncell, -1)
        self.x0 = np.zeros(ndof) if x0 is None else np.asarray(x0, float)
        self.p0 = np.zeros(ncell) if p0 is None else np.asarray(p0, float)
        if not adjust_cell:
            self.Pc = np.zeros((ncell, 0))
        self.M = basis.B @ self.Q  # (3 nsites, nfree) cartesian free directions
        self.M_pinv = np.linalg.pinv(self.M) if self.M.size else self.M.T
        self.P_sites = self.M @ self.M_pinv  # orthogonal projector (cartesian)

    # -- todict is deliberately absent (see class docstring) ------------
    @property
    def todict(self):
        raise AttributeError("RSPtConstraint cannot be serialised")

    def copy(self):
        import copy

        return copy.deepcopy(self)

    # -- cell -----------------------------------------------------------
    def cell_parameters(self, cell):
        """Allowed (v, a...) closest to `cell` (rows, Angstrom)."""
        ref_cell = np.asarray(self.reference.cell[:], float)
        F = np.asarray(cell, float).T @ np.linalg.inv(ref_cell.T)
        v, a, _, _ = self.cell_params.decompose(F)
        p = np.concatenate([[v], a])
        return self.p0 + self.Pc @ (self.Pc.T @ (p - self.p0))

    def _cell_at(self, p):
        F = deformation(self.cell_params, p[0], p[1:])
        return np.asarray(self.reference.cell[:], float) @ F.T, F

    def adjust_cell(self, atoms, cell):
        new, _ = self._cell_at(self.cell_parameters(cell[:]))
        cell[:] = new

    def adjust_stress(self, atoms, stress):
        """
        Keep the components conjugate to the allowed (v, a): the gradient
        g_p = <sigma, dG/dp> with dG/dv = I/3, dG/da_k = E_k, projected on Pc.
        Accepts Voigt (6) or full (3, 3) stress, modified in place.
        """
        voigt = np.shape(stress) == (6,)
        if voigt:
            s = np.asarray(stress, float)
            full = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
        else:
            full = np.asarray(stress, float)
        gens = [np.eye(3) / 3.0] + list(self.cell_params.modes)
        duals = [np.eye(3)] + list(self.cell_params.modes)  # <dual_i, gen_j> = delta_ij
        g = np.array([np.sum(full * m) for m in gens])
        g = self.Pc @ (self.Pc.T @ g)
        out = sum((gi * d for gi, d in zip(g, duals)), np.zeros((3, 3)))
        if voigt:
            stress[:] = [out[0, 0], out[1, 1], out[2, 2], out[1, 2], out[0, 2], out[0, 1]]
        else:
            stress[:] = out

    # -- positions --------------------------------------------------------
    def coefficients(self, positions, cell):
        """(x, p): allowed deltatau coefficients and cell parameters closest
        to the geometry."""
        p = self.cell_parameters(cell)
        x, _, _ = self._project(positions, p)
        return x, p

    def _project(self, positions, p):
        new_cell, F = self._cell_at(p)
        ref = self.reference.positions[self.sites] @ F.T
        d_raw = np.asarray(positions, float)[self.sites] - ref
        d, _ = find_mic(d_raw, new_cell, pbc=self.reference.pbc)
        image = d_raw - d  # lattice vectors the sites were wrapped by
        scale = Bohr * self.cell_params.length_scale(p[0]) / self.cell_params.length_scale0
        u = d.reshape(-1) / scale
        if self.M.shape[1]:
            z = self.M_pinv @ (u - self.basis.B @ self.x0)
        else:
            z = np.zeros(0)
        x = self.x0 + self.Q @ z
        disp = self.basis.to_cartesian(x) * scale
        return x, ref + image + disp, F

    def adjust_positions(self, atoms, new):
        p = self.cell_parameters(atoms.cell[:])
        _, site_pos, F = self._project(new, p)
        other = np.setdiff1d(np.arange(len(new)), self.sites)
        new[self.sites] = site_pos
        if other.size:
            new[other] = self.reference.positions[other] @ F.T

    def adjust_forces(self, atoms, forces):
        f = np.asarray(forces[self.sites], float).reshape(-1)
        projected = (self.P_sites @ f).reshape(-1, 3)
        forces[:] = 0.0
        forces[self.sites] = projected

    def get_removed_dof(self, atoms):
        rank = np.linalg.matrix_rank(self.M) if self.M.size else 0
        return 3 * len(atoms) - int(rank)

    def __repr__(self):
        return (f"RSPtConstraint(nfree={self.M.shape[1]}, "
                f"nfree_cell={self.Pc.shape[1]})")
