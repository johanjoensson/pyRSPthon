"""
The linear map between RSPt's `deltatau`/`forces` harmonic coefficients and
cartesian displacements/forces of every site.

This is a port of rsptDir/src/readtau.F. For each type the l=1 harmonics
(sum_m chcof(m) Y_1m) give one real coefficient d_h each; with
c = i*d_h*length_scale, cv(m) = sum_h c * chcof, the displacement in the
site frame is
    v = ( (cv(-1)-cv(+1))/sqrt2, Re(-i (cv(-1)+cv(+1))/sqrt2), cv(0) )
and every site of the type is moved by R_site @ v (R from setcom(Euler),
negated for inversion sites). Only the real part is kept, as in Fortran.
"""

import numpy as np

from ..read.symcof import read_symcof_types


def setcom(al, be, ga):
    """Port of rsptDir/src/setcom.F (row-major 3x3)."""
    cb, sb = np.cos(be), np.sin(be)
    ca, sa = np.cos(al), np.sin(al)
    cg, sg = np.cos(ga), np.sin(ga)
    return np.array(
        [
            [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
            [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
            [-sb * cg, sb * sg, cb],
        ]
    )


def first_harmonics(harmonics):
    """
    Indices of the l=1 harmonics RSPt moves atoms with: after skipping
    harmonics with l < 1, the consecutive run with l == 1 (readtau.F).
    """
    h = 0
    while h < len(harmonics) and harmonics[h][0] < 1:
        h += 1
    start = h
    while h < len(harmonics) and harmonics[h][0] == 1:
        h += 1
    return list(range(start, h))


class DisplacementBasis:
    """
    Real matrix B (3*nsites, ndof): column h is the cartesian displacement
    (Bohr) of every site for a unit deltatau coefficient h.

    Attributes:
      nharm_per_type: list - number of coefficients per type
      type_of_site: (nsites,) int array
    """

    def __init__(self, B, nharm_per_type, type_of_site):
        self.B = np.asarray(B, dtype=float)
        self.nharm_per_type = list(nharm_per_type)
        self.type_of_site = np.asarray(type_of_site, dtype=int)

    @property
    def ndof(self):
        return self.B.shape[1]

    @property
    def nsites(self):
        return self.B.shape[0] // 3

    @classmethod
    def from_symcof(cls, types, lengthscale):
        """
        types: result of read_symcof_types (or a path to a symcof file)
        lengthscale: RSPt length scale in Bohr (`rbleng`)
        """
        if isinstance(types, str):
            types = read_symcof_types(types)
        nsites = sum(len(t.sites) for t in types)
        columns = []
        nharm = []
        type_of_site = []
        site0 = 0
        for it, t in enumerate(types):
            hidx = first_harmonics(t.harmonics)
            nharm.append(len(hidx))
            type_of_site += [it] * len(t.sites)
            rot = []
            for s in t.sites:
                r = setcom(*s.euler)
                rot.append(-r if s.inversion else r)
            for h in hidx:
                _, comps = t.harmonics[h]
                cv = np.zeros(3, dtype=complex)
                for m, ch in comps:
                    cv[m + 1] += 1j * lengthscale * ch  # c = i*d, d = 1
                v = np.array(
                    [
                        (cv[0] - cv[2]) / np.sqrt(2),
                        -1j * (cv[0] + cv[2]) / np.sqrt(2),
                        cv[1],
                    ]
                ).real
                col = np.zeros(3 * nsites)
                for k, r in enumerate(rot):
                    col[3 * (site0 + k) : 3 * (site0 + k) + 3] = r @ v
                columns.append(col)
            site0 += len(t.sites)
        B = np.array(columns).T if columns else np.zeros((3 * nsites, 0))
        return cls(B, nharm, type_of_site)

    # -- maps -----------------------------------------------------------
    def to_cartesian(self, x):
        """Displacements (nsites, 3) in Bohr for coefficients x."""
        return (self.B @ np.asarray(x, dtype=float)).reshape(-1, 3)

    def project(self, dcart):
        """
        Least-squares coefficients for a cartesian displacement (nsites, 3,
        Bohr). Returns (x, residual_norm); a residual that is not ~0 means
        the displacement breaks the symmetry.
        """
        d = np.asarray(dcart, dtype=float).reshape(-1)
        if self.ndof == 0:
            return np.zeros(0), float(np.linalg.norm(d))
        x, *_ = np.linalg.lstsq(self.B, d, rcond=None)
        return x, float(np.linalg.norm(self.B @ x - d))

    def force_scale(self):
        """
        Energy change (Ry) per unit coefficient and unit RSPt force F_h:
        dE/dx_h = -force_scale[h] * F_h, with
            force_scale[h] = (number of sites of the type) * |displacement of
                             one site per unit coefficient (Bohr)|.
        RSPt's F_h is the force on a representative site of the type
        (writeforce1.F/ibspar.F:326 average over `sitesof`), in Ry/Bohr,
        projected on the harmonic; all equivalent sites move together.
        Sign and (for Si, 2 types of 1 site) magnitude verified against
        finite differences; the per-site averaging is to be confirmed with
        a multi-site type (`rspt_relax check-forces` does this).
        """
        scale = []
        site0 = 0
        col = 0
        types = np.asarray(self.type_of_site)
        for it, nh in enumerate(self.nharm_per_type):
            n_t = int(np.sum(types == it))
            first = int(np.argmax(types == it)) if n_t else 0
            for _ in range(nh):
                d = self.B[3 * first : 3 * first + 3, col]
                scale.append(n_t * float(np.linalg.norm(d)))
                col += 1
        return np.array(scale)

    def gradient(self, forces_h):
        """
        Energy gradient w.r.t. the coefficients (Ry per unit coefficient)
        from RSPt's `forces` harmonic coefficients (flat, all types).
        """
        return -self.force_scale() * np.asarray(forces_h, dtype=float)

    def split(self, x):
        """Split a flat coefficient vector into per-type arrays."""
        out, i = [], 0
        for n in self.nharm_per_type:
            out.append(np.asarray(x[i : i + n], dtype=float))
            i += n
        return out

    def flatten(self, per_type):
        return (
            np.concatenate([np.asarray(p, dtype=float) for p in per_type])
            if per_type
            else np.zeros(0)
        )

    # -- zero modes -----------------------------------------------------
    def translation_modes(self, tol=1e-9):
        """
        Orthonormal basis (nmodes, ndof) of the coefficient combinations
        that move all sites rigidly by the same vector (free directions of
        the energy). Found as the null space of [B | -T] with T the (3n, 3)
        stack of identities, keeping solutions with a non-zero translation.
        """
        n = self.ndof
        if n == 0:
            return np.zeros((0, 0))
        T = np.tile(np.eye(3), (self.nsites, 1))
        M = np.hstack([self.B, -T])
        _, sv, vt = np.linalg.svd(M)
        rank = int(np.sum(sv > tol * max(1.0, sv[0])))
        null = vt[rank:]  # rows: (x, u) with B x = T u
        modes = [v[:n] for v in null if np.linalg.norm(v[n:]) > 1e-7]
        if not modes:
            return np.zeros((0, n))
        q, r = np.linalg.qr(np.array(modes).T)
        keep = np.abs(np.diag(r)) > 1e-9
        return q[:, keep].T

    def translation_projector(self):
        """Projector (ndof, ndof) removing rigid-translation combinations."""
        modes = self.translation_modes()
        n = self.ndof
        if len(modes) == 0:
            return np.eye(n)
        return np.eye(n) - modes.T @ modes

    def site_map(self, positions, reference, cell=None, tol=1e-3):
        """
        Index array m with m[i] = index in `positions` of symcof site i,
        matching the cartesian `reference` positions (same units),
        modulo lattice vectors if `cell` is given.
        """
        from ase.geometry import find_mic

        pos = np.asarray(positions, float)
        ref = np.asarray(reference, float)
        out = []
        for r in ref:
            d = pos - r
            if cell is not None:
                _, dist = find_mic(d, np.asarray(cell, float), pbc=True)
            else:
                dist = np.linalg.norm(d, axis=1)
            j = int(np.argmin(dist))
            if dist[j] > tol:
                raise ValueError("Cannot match symcof site to structure")
            out.append(j)
        return np.array(out)
