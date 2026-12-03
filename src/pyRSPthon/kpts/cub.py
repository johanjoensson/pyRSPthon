"""
A port of RSPt's cub (rspt/cub/cub.c): k-points (spts) and linear
tetrahedra (tetra) on the same grid, with the same numbering, so that the
two files belong together and match what cub writes for the same input.

cub works in the index space of the grid: the supercell of the reciprocal
lattice G_super = G M (M: the supercell map of bz/cub.inp, identity by
default here) is divided N1 x N2 x N3, with an offset o/den. A grid point
n (0 <= n_i < N_i) is the k-point x = M (n + o/den) / N in reciprocal-
lattice coordinates. A symmetry operation acts on n as

    n -> NPN n + offv + T  (mod N)

with NPN = N P N^-1 (P the operation in the G_super basis), offv the change
of the offset and T one of the Nt translations that fold G_super back onto
G (Nt = |det M| when the grid is commensurate). Only the symcof operations
are used (plus time reversal when asked), as everywhere in pyRSPthon.

Numbering, exactly as cub's loops produce it:
- k-points: the first point of each orbit in the order (n1, n2, n3) with
  n3 fastest; points are numbered in that order.
- tetrahedra: every grid cube is split into 6 tetrahedra along its main
  diagonal; tetrahedron i = 6 * cube + t, cube = n1 + N1 (n2 + N2 n3) (n1
  fastest). Only operations that map this decomposition of the cube onto
  itself reduce the tetrahedra (cub's "tetrahedra rotation group").
Both orders give each orbit the smallest index among its members, because
the operations form a group; that is what is computed here, vectorized.
"""

import warnings
from fractions import Fraction

import numpy as np

from .grid import reciprocal_ops

EPS = 512 * np.finfo(float).eps  # cub's EPS

# cub's unit cube corners (ordered) and its 6 tetrahedra (corner indices)
CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
)
CUBTET = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 4, 5, 7], [0, 4, 6, 7], [0, 2, 6, 7], [0, 2, 3, 7]]
)


class CubMesh:
    """
    The k-points and tetrahedra of one grid, numbered as cub numbers them.

    Attributes:
    ===========
    kpoints: (nk, 3) floats, reciprocal-lattice coordinates, BZ folded
    weights: (nk,) ints; total_weight = N1 N2 N3 / Nt
    tetrahedra: (ntet, 4) ints, 1-based k-point numbers (ascending)
    tet_weights: (ntet,) ints; total_tet_weight = 6 N1 N2 N3 / Nt
    nk, shift_num, shift_den, map_matrix: the grid, as given
    n_ops, n_tet_ops, n_trans: operations used for the points and the
        tetrahedra, and the number of folding translations Nt
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)


def read_cub_inp(path):
    """(R, M) from a cub.inp: R as cub stores it (R(i, j) = row i, column j
    of the file, lattice vectors in the columns), M the supercell map."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip() and not line.lstrip().startswith("#")]
    if len(rows) < 6:
        raise ValueError(f"{path}: expected R and M (3 rows each)")
    R = np.array([[float(v) for v in r[:3]] for r in rows[:3]])
    M = np.array([[int(v) for v in r[:3]] for r in rows[3:6]], dtype=np.int64)
    return R, M


def cub_lattice(cell):
    """cub.inp's R for a cell (rows = lattice vectors): the vectors as
    columns, in units of |a1|, rounded to the 15 decimals symt prints."""
    A = np.asarray(cell, dtype=float)
    return np.round((A / np.linalg.norm(A[0])).T, 15)


def _recip_lat3(R):
    """cub's recip_lat3, in its floating-point order: G^T R = 1."""
    Rf = R.T.ravel()  # R[i + 3 j] = R(i, j)
    G = np.empty(9)
    for j in range(0, 9, 3):
        j1, j2 = (j + 3) % 9, (j + 6) % 9
        for i in range(3):
            i1, i2 = (i + 1) % 3, (i + 2) % 3
            G[i + j] = Rf[i1 + j1] * Rf[i2 + j2] - Rf[i2 + j1] * Rf[i1 + j2]
    t = 0.0
    for i in range(3):
        t += G[i] * Rf[i]
    return (G / t).reshape(3, 3).T  # G(i, j) = G[i + 3 j]


def _inbz(x, G):
    """cub's xmody + inbz + EPS cleanup, vectorized in cub's order."""
    t = np.fmod(x, 1.0)
    t = np.where(x < 0, t + 1.0, t)
    x = np.where(t >= 1.0, 0.0, t)
    half = 0.5
    x = np.where(x <= -half, x + 1.0, x)
    x = np.where(x > half, x - 1.0, x)

    def norm2(v):
        u = np.zeros(len(v))
        for i in range(3):
            c = G[i, 0] * v[:, 0]
            c = c + G[i, 1] * v[:, 1]
            c = c + G[i, 2] * v[:, 2]
            u = u + c * c
        return u

    best = norm2(x)
    shift = np.zeros_like(x)
    for i0 in range(-2, 3):
        for i1 in range(-2, 3):
            for i2 in range(-2, 3):
                s = np.array([i0, i1, i2], dtype=float)
                u = norm2(x + s)
                better = u < best
                best = np.where(better, u, best)
                shift[better] = s
    x = x + shift
    x[np.abs(x) < EPS] = 0.0
    return x


def _ops_on_grid(H_list, M, N, shift):
    """
    (NPN, offv) for every operation that maps the grid onto itself, and
    the number dropped (cub would stop; a subgroup is safe).
    """
    Minv = np.linalg.inv(M)
    ops = []
    dropped = 0
    for H in H_list:
        P = Minv @ H @ M
        Pr = np.rint(P)
        if not np.allclose(P, Pr, atol=1e-8):
            dropped += 1
            continue
        Pr = Pr.astype(np.int64)
        npn = np.empty((3, 3), dtype=np.int64)
        ok = True
        for i in range(3):
            for j in range(3):
                num = N[i] * Pr[i, j]
                if num % N[j]:
                    ok = False
                npn[i, j] = num // N[j]
        if not ok:
            dropped += 1
            continue
        off = [sum((npn[i, j] - (i == j)) * shift[j] for j in range(3)) for i in range(3)]
        if any(o.denominator != 1 for o in off):
            dropped += 1
            continue
        ops.append((npn, np.array([int(o) for o in off], dtype=np.int64)))
    return ops, dropped


def _translations(M, N):
    """cub's tranlist: the grid vectors t with M (t / N) integer."""
    d = int(np.prod(N))
    ndet = [d // n for n in N]
    trans = []
    for i0 in range(N[0]):
        for i1 in range(N[1]):
            for i2 in range(N[2]):
                v = M @ np.array([ndet[0] * i0, ndet[1] * i1, ndet[2] * i2])
                if not np.any(v % d):
                    trans.append((i0, i1, i2))
    return np.array(trans, dtype=np.int64)


def _tet_ops(ops):
    """
    cub's init_rotate_tetrahedra: for each operation that maps the unit
    cube with its 6 tetrahedra onto a (shifted) unit cube with the same
    tetrahedra, (index of the op, tet permutation Pt, corner shift Pk).
    """
    keys = {tuple(row): m for m, row in enumerate(CUBTET)}
    out = []
    for p, (npn, _) in enumerate(ops):
        b = CORNERS @ npn.T
        c = b.min(axis=0)
        b = b - c
        if np.any((b < 0) | (b > 1)):
            continue
        e = b[:, 0] + 2 * (b[:, 1] + 2 * b[:, 2])
        perm = []
        for t in range(6):
            m = keys.get(tuple(sorted(e[CUBTET[t]])))
            if m is None:
                break
            perm.append(m)
        if len(perm) == 6:
            out.append((p, np.array(perm), c))
    return out


def cub_mesh(
    cell,
    rotations,
    nk,
    shift_num=(0, 0, 0),
    shift_den=(1, 1, 1),
    map_matrix=None,
    time_reversal=False,
    tetrahedra=True,
    cub_R=None,
):
    """
    k-points and (optionally) tetrahedra as cub makes them.

    cell: direct lattice vectors as rows; rotations: the symcof operations
    (cartesian, read_symcof().rotations), or [identity] for no reduction;
    nk: N1 N2 N3; shift_num/shift_den: offset o/den in grid steps
    (0 <= o < den); map_matrix: cub.inp's M (rows as in the file); cub_R:
    cub.inp's R (read_cub_inp), only used to fold k-points to the shortest
    image with cub's exact arithmetic (zone-boundary ties); default
    cub_lattice(cell). Returns a CubMesh.
    """
    N = np.array([int(n) for n in nk], dtype=np.int64)
    if np.any(N < 1):
        raise ValueError(f"grid divisions must be positive, got {list(N)}")
    for num, den in zip(shift_num, shift_den):
        if den <= 0 or num < 0 or num >= den:
            raise ValueError(f"Invalid shift {num}/{den}: need 0 <= num < den")
    shift = [Fraction(int(o), int(d)) for o, d in zip(shift_num, shift_den)]
    M = np.eye(3, dtype=np.int64) if map_matrix is None else np.asarray(map_matrix, dtype=np.int64)
    if round(abs(np.linalg.det(M))) == 0:
        raise ValueError("The supercell map matrix is singular")

    H_list = [np.asarray(H, dtype=np.int64) for H in reciprocal_ops(rotations, cell)]
    if time_reversal and not any(np.array_equal(H, -np.eye(3, dtype=np.int64)) for H in H_list):
        H_list = H_list + [-H for H in H_list]  # cub adds the inverse
    ops, dropped = _ops_on_grid(H_list, M, N, shift)
    if dropped:
        warnings.warn(
            f"{dropped} symmetry operations do not map the k-grid onto itself and "
            "were not used (safe: the grid is reduced less; cub would refuse it)"
        )
    trans = _translations(M, N)
    nt = len(trans)
    ntot = int(np.prod(N))
    if ntot % nt:
        raise ValueError("cub: weights aren't reducible (grid and map do not fit)")

    # --- k-points ------------------------------------------------------------
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in N], indexing="ij"), axis=-1).reshape(-1, 3)

    def loop_key(v):  # n1 slowest, n3 fastest (cub's gensgrid loops)
        return (v[:, 0] * N[1] + v[:, 1]) * N[2] + v[:, 2]

    rep = loop_key(grid)
    for npn, off in ops:
        base = grid @ npn.T + off
        for t in trans:
            rep = np.minimum(rep, loop_key((base + t) % N))
    reps, label0, counts = np.unique(rep, return_inverse=True, return_counts=True)
    if np.any(counts % nt):
        raise ValueError("cub: weights aren't reducible")
    weights = counts // nt
    kv = np.stack([reps // (N[1] * N[2]), (reps // N[2]) % N[1], reps % N[2]], axis=1)
    # x = M (kv + o/den) / N mod 1, in cub's floating-point order
    o = np.array([float(s.numerator) / s.denominator for s in shift])
    X = (kv + o) / N
    x = np.empty_like(X)
    for j in range(3):
        x[:, j] = M[j, 0] * X[:, 0] + M[j, 1] * X[:, 1] + M[j, 2] * X[:, 2]
    R = cub_lattice(cell) if cub_R is None else np.asarray(cub_R, dtype=float)
    kpoints = _inbz(x, _recip_lat3(R))

    mesh = CubMesh(
        kpoints=kpoints,
        weights=weights.astype(int),
        total_weight=ntot // nt,
        nk=tuple(int(n) for n in N),
        shift_num=tuple(int(s) for s in shift_num),
        shift_den=tuple(int(s) for s in shift_den),
        map_matrix=M,
        n_ops=len(ops),
        n_trans=nt,
        tetrahedra=None,
        tet_weights=None,
        total_tet_weight=None,
        n_tet_ops=0,
    )
    if not tetrahedra:
        return mesh

    # --- tetrahedra ------------------------------------------------------------
    # label (1-based) of every grid point, indexed [n1, n2, n3]
    labels = (label0 + 1).reshape(tuple(N))
    tet_ops = _tet_ops(ops)
    ncube = ntot
    cubes = np.arange(ncube)
    # cube index = k1 + N1 (k2 + N2 k3): k1 fastest
    kc = np.stack([cubes % N[0], (cubes // N[0]) % N[1], cubes // (N[0] * N[1])], axis=1)

    def cube_index(v):
        return v[:, 0] + N[0] * (v[:, 1] + N[1] * v[:, 2])

    tet_rep = np.arange(6 * ncube).reshape(ncube, 6)  # [cube, t] -> 6 cube + t
    for p, perm, pk in tet_ops:
        npn, off = ops[p]
        base = kc @ npn.T + off + pk
        for t in trans:
            cimg = cube_index((base + t) % N)
            # tetrahedron t of the cube goes to tetrahedron perm[t] of cimg
            tet_rep = np.minimum(tet_rep, 6 * cimg[:, None] + perm[None, :])
    tet_reps, tet_counts = np.unique(tet_rep.ravel(), return_counts=True)
    if np.any(tet_counts % nt) or (6 * ncube) % nt:
        raise ValueError("cub: tetrahedron weights aren't reducible")
    rc, rt = tet_reps // 6, tet_reps % 6
    corners = kc[rc][:, None, :] + CORNERS[CUBTET[rt]]  # (ntet, 4, 3)
    corners %= N
    tets = np.sort(labels[corners[..., 0], corners[..., 1], corners[..., 2]], axis=1)
    mesh.tetrahedra = tets
    mesh.tet_weights = (tet_counts // nt).astype(int)
    mesh.total_tet_weight = 6 * ncube // nt
    mesh.n_tet_ops = len(tet_ops)
    return mesh


def write_tetra(fname, mesh):
    """Write the tetra file exactly as cub does (one set)."""
    N, M = mesh.nk, mesh.map_matrix
    o, d = mesh.shift_num, mesh.shift_den
    with open(fname, "w") as f:
        f.write(" (////i6)\n")
        f.write(f"# {N[0]} {N[1]} {N[2]}; {o[0]}/{d[0]} {o[1]}/{d[1]} {o[2]}/{d[2]}\n")
        for row in M:
            f.write(f"# {row[0]:6d} {row[1]:6d} {row[2]:6d}\n")
        f.write("     1\n")
        f.write(" (2i12)\n")
        f.write(f" {len(mesh.tetrahedra):11d} {mesh.total_tet_weight:11d}\n")
        f.write(" (5i8)\n")
        for tet, w in zip(mesh.tetrahedra, mesh.tet_weights):
            f.write(f" {tet[0]:7d} {tet[1]:7d} {tet[2]:7d} {tet[3]:7d} {w:7d}\n")


def read_tetra_header(fname):
    """
    (grid, shift_num, shift_den, ntet, max corner index) of a tetra file
    written by cub or write_tetra, for consistency checks against spts.
    grid etc. are None when the header has no grid line.
    """
    with open(fname) as f:
        lines = f.read().splitlines()
    grid = num = den = None
    if len(lines) > 1 and lines[1].startswith("#"):
        try:
            head, _, offs = lines[1][1:].partition(";")
            grid = tuple(int(v) for v in head.split())
            pairs = [p.split("/") for p in offs.split()]
            num = tuple(int(a) for a, _ in pairs)
            den = tuple(int(b) for _, b in pairs)
        except ValueError:
            grid = num = den = None
    i = next(k for k, line in enumerate(lines) if line.strip() == "(2i12)")
    ntet = int(lines[i + 1].split()[0])
    rows = lines[i + 3 : i + 3 + ntet]
    kmax = max((max(int(v) for v in r.split()[:4]) for r in rows), default=0)
    return grid, num, den, ntet, kmax
