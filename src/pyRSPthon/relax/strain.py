"""
Symmetry-allowed cell deformations.

RSPt keeps the point group of `symcof` fixed, so only deformations that are
invariant under that group can be applied without re-running symt. They are
parametrised as
    length_scale = L0 * exp(v/3)             (v = ln(V/V0): volume)
    strain_matrix = expm(sum_i a_i E_i) @ S0 (unit determinant: shape)
where the E_i are orthonormal (Frobenius) symmetric traceless matrices
invariant under all symcof rotations R (R E R^T = E) and S0 is the strain
already present in the calculation. The matrix acts on the lattice vectors
(columns of the Bravais basis): a_new = S a_old, as in readin.F.
"""

import numpy as np
from scipy.linalg import expm, logm, polar


def _sym_basis():
    """Orthonormal basis of the 6-dim space of symmetric 3x3 matrices."""
    basis = []
    for i in range(3):
        e = np.zeros((3, 3))
        e[i, i] = 1.0
        basis.append(e)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        e = np.zeros((3, 3))
        e[i, j] = e[j, i] = 1.0 / np.sqrt(2)
        basis.append(e)
    return basis


def allowed_shape_modes(rotations, tol=1e-6):
    """
    Orthonormal symmetric traceless matrices invariant under every
    rotation (cartesian) in `rotations`. Cubic: none, hexagonal/tetragonal:
    one, orthorhombic: two, ...
    """
    basis = _sym_basis()
    rots = np.asarray(rotations, dtype=float)
    # matrix of the group-averaged map eps -> <R eps R^T> in the basis
    M = np.zeros((6, 6))
    for a, ea in enumerate(basis):
        avg = np.mean([r @ ea @ r.T for r in rots], axis=0)
        for b, eb in enumerate(basis):
            M[b, a] = np.sum(eb * avg)
    w, v = np.linalg.eigh(0.5 * (M + M.T))
    inv = v[:, w > 1.0 - tol]  # invariant subspace (M is a projector)
    mats = [sum(c * e for c, e in zip(col, basis)) for col in inv.T]
    # remove the isotropic part and orthonormalise
    iso = np.eye(3) / np.sqrt(3)
    traceless = [m - np.sum(m * iso) * iso for m in mats]
    flat = np.array([m.reshape(-1) for m in traceless])
    if flat.size == 0:
        return []
    u, s, vt = np.linalg.svd(flat, full_matrices=False)
    modes = [vt[k].reshape(3, 3) for k in range(len(s)) if s[k] > 1e-8]
    return [0.5 * (m + m.T) for m in modes]


class CellParameters:
    """Maps (v, a) <-> (length_scale, strain_matrix) for one calculation."""

    def __init__(self, length_scale, rotations, strain0=None):
        self.length_scale0 = float(length_scale)
        self.modes = allowed_shape_modes(rotations)
        self.strain0 = np.eye(3) if strain0 is None else np.asarray(strain0, float)

    @property
    def nshape(self):
        return len(self.modes)

    def length_scale(self, v):
        return self.length_scale0 * np.exp(v / 3.0)

    def strain_matrix(self, a):
        a = np.asarray(a, dtype=float)
        if a.size != self.nshape:
            raise ValueError(f"expected {self.nshape} shape parameters")
        gen = sum((ai * e for ai, e in zip(a, self.modes)), np.zeros((3, 3)))
        return expm(gen) @ self.strain0

    def cell(self, v, a):
        return self.length_scale(v), self.strain_matrix(a)

    def decompose(self, deformation):
        """
        Express a deformation gradient F (new = F @ old, columns) relative
        to the reference calculation as (v, a, residual, rotation_angle).
        `residual` measures the part outside the allowed subspace (a
        symmetry-breaking deformation); `rotation_angle` (rad) is the rigid
        rotation which RSPt cannot represent.
        """
        F = np.asarray(deformation, dtype=float)
        R, U = polar(F, side="right")  # F = R U
        angle = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        L = np.real(logm(U))
        v = float(np.trace(L))
        dev = L - np.trace(L) / 3 * np.eye(3)
        a = np.array([np.sum(dev * e) for e in self.modes])
        rec = sum((ai * e for ai, e in zip(a, self.modes)), np.zeros((3, 3)))
        return v, a, float(np.linalg.norm(dev - rec)), angle
