"""
User constraints on the relaxation: fixed atoms, fixed coordinates of atoms
and fixed cell quantities.

Every constraint is linear in the reduced coordinates, so the free space is
affine and is handled by reparametrisation:
    x = x0 + Q z            (deltatau coefficients, Q orthonormal columns)
    (v, a) = Pc w           (cell parameters, Pc orthonormal columns)
"Fixed" means the quantity keeps its starting value. A fixed atom still
follows the cell when the cell is relaxed (its fractional coordinates are
kept), as in geometry.atoms_at.

RSPt moves all symmetry-equivalent sites of a type together (R_site @ v), so
constraining one site constrains its equivalents too; `implied_constraints`
reports this.

Atom specs (strings, comma separated lists allowed):
    3          atom 3 of sym/symt.inp (1-based), all directions
    3:z        only its cartesian z displacement
    3:xy       x and y
    3:c        its fractional coordinate along the third lattice vector
    1-4:z      atoms 1 to 4
    type:2     every site of symcof type 2 (1-based; no symt.inp needed)
    type:2:z   z of every site of type 2
Cell specs: volume, shape, a, b, c (lengths of the reference lattice vectors).
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

CARTESIAN = "xyz"
LATTICE = "abc"
CELL_NAMES = ("volume", "shape", "a", "b", "c")


@dataclass(frozen=True)
class AtomSpec:
    kind: str  # "atom" (symt.inp index, 0-based) or "type" (symcof type, 0-based)
    index: int
    components: str  # subset of "xyzabc"
    text: str


def _parse_range(text, spec):
    try:
        if "-" in text:
            lo, hi = (int(t) for t in text.split("-"))
        else:
            lo = hi = int(text)
    except ValueError:
        raise ValueError(f"Invalid index {text!r} in constraint {spec!r}") from None
    if lo < 1 or hi < lo:
        raise ValueError(f"Invalid index range {text!r} in constraint {spec!r} (1-based)")
    return range(lo - 1, hi)


def parse_atom_specs(specs):
    """Parse atom constraint strings (or lists of them) into AtomSpec objects."""
    if isinstance(specs, str):
        specs = [specs]
    out = []
    for item in specs:
        for spec in str(item).split(","):
            spec = spec.strip()
            if not spec:
                continue
            fields = spec.split(":")
            kind = "atom"
            if fields[0].lower() == "type":
                kind = "type"
                fields = fields[1:]
            if len(fields) not in (1, 2) or not fields[0]:
                raise ValueError(f"Invalid constraint {spec!r}")
            comps = fields[1].lower() if len(fields) == 2 else CARTESIAN
            if not comps or any(c not in CARTESIAN + LATTICE for c in comps):
                raise ValueError(
                    f"Invalid components in constraint {spec!r}: use x, y, z, a, b, c"
                )
            comps = "".join(dict.fromkeys(comps))  # unique, ordered
            for i in _parse_range(fields[0], spec):
                out.append(AtomSpec(kind, i, comps, spec))
    return out


def parse_cell_specs(specs):
    """Parse cell constraint names (strings, comma separated lists allowed)."""
    if isinstance(specs, str):
        specs = [specs]
    out = []
    for item in specs:
        for name in str(item).split(","):
            name = name.strip().lower()
            if not name:
                continue
            if name not in CELL_NAMES:
                raise ValueError(
                    f"Invalid cell constraint {name!r}: use {', '.join(CELL_NAMES)}"
                )
            if name not in out:
                out.append(name)
    return out


def specs_from_ase(constraints):
    """
    AtomSpec list for ASE constraints on the reference Atoms (atom indices of
    sym/symt.inp): FixAtoms (all directions), FixCartesian (masked cartesian
    components, True = fixed) and FixScaled (masked lattice components).
    """
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    if constraints is None:
        return []
    if not isinstance(constraints, (list, tuple)):
        constraints = [constraints]
    out = []
    for c in constraints:
        if isinstance(c, FixAtoms):
            comps = CARTESIAN
        elif isinstance(c, (FixCartesian, FixScaled)):
            axes = CARTESIAN if isinstance(c, FixCartesian) else LATTICE
            comps = "".join(ax for ax, m in zip(axes, np.asarray(c.mask, bool)) if m)
            if not comps:
                continue
        else:
            raise TypeError(
                f"Unsupported constraint {type(c).__name__}: use FixAtoms, "
                "FixCartesian or FixScaled (or string specs)"
            )
        index = np.asarray(getattr(c, "index", getattr(c, "a", [])))
        if index.dtype == bool:
            index = np.nonzero(index)[0]
        for i in index.reshape(-1):
            out.append(AtomSpec("atom", int(i), comps, f"{type(c).__name__}[{int(i)}]"))
    return out


def needs_reference(atom_specs, cell_specs=()):
    """True when symt.inp (atom numbering or lattice vectors) is needed."""
    return (
        any(s.kind == "atom" or set(s.components) & set(LATTICE) for s in atom_specs)
        or any(n in LATTICE for n in cell_specs)
    )


def _null_space(M, ncols, tol=1e-8):
    """Orthonormal basis (ncols, k) of the null space of M (m, ncols)."""
    if ncols == 0:
        return np.zeros((0, 0))
    M = np.asarray(M, float).reshape(-1, ncols)
    if M.shape[0] == 0:
        return np.eye(ncols)
    _, sv, vt = np.linalg.svd(M)
    rank = int(np.sum(sv > tol * max(1.0, sv[0])))
    return vt[rank:].T.copy()


def _rank(M, tol=1e-8):
    M = np.asarray(M, float)
    if M.size == 0:
        return 0
    sv = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(sv > tol * max(1.0, sv[0])))


# -- internal coordinates ------------------------------------------------------
def selected_sites(atom_specs, basis, sites=None):
    """
    {symcof site: components} for the specs. `sites[i]` is the reference
    (symt.inp) atom of symcof site i (geometry.reference_sites), needed for
    "atom" specs.
    """
    out = {}
    types = np.asarray(basis.type_of_site)
    ntypes = int(types.max()) + 1 if types.size else 0
    for s in atom_specs:
        if s.kind == "type":
            if s.index >= ntypes:
                raise ValueError(
                    f"Constraint {s.text!r}: there are only {ntypes} types in symcof"
                )
            idx = np.nonzero(types == s.index)[0]
        else:
            if sites is None:
                raise ValueError(
                    f"Constraint {s.text!r} needs sym/symt.inp matching symcof; "
                    "use type:N to select symcof types instead"
                )
            idx = np.nonzero(np.asarray(sites) == s.index)[0]
            if idx.size == 0:
                raise ValueError(
                    f"Constraint {s.text!r}: atom {s.index + 1} is not a symcof site"
                )
        for site in idx:
            prev = out.get(int(site), "")
            out[int(site)] = prev + "".join(c for c in s.components if c not in prev)
    return out


def atom_constraint_rows(selection, nsites, ref_cell=None):
    """
    Constraint matrix C (k, 3*nsites) on the cartesian site displacements
    (C @ B @ (x - x0) = 0) for {site: components}. Lattice components a/b/c
    fix the fractional coordinate along that reference lattice vector
    (rows of `ref_cell`).
    """
    rows = []
    recip = None
    for site, comps in sorted(selection.items()):
        for c in comps:
            row = np.zeros(3 * nsites)
            if c in CARTESIAN:
                row[3 * site + CARTESIAN.index(c)] = 1.0
            else:
                if ref_cell is None:
                    raise ValueError(
                        "Lattice components (a, b, c) need the reference cell "
                        "from sym/symt.inp"
                    )
                if recip is None:
                    recip = np.linalg.inv(np.asarray(ref_cell, float))
                g = recip[:, LATTICE.index(c)]  # frac_j = d . inv(cell)[:, j]
                row[3 * site : 3 * site + 3] = g / np.linalg.norm(g)
            rows.append(row)
    return np.array(rows).reshape(-1, 3 * nsites)


def internal_subspace(basis, C):
    """Q (ndof, nfree): orthonormal basis of the coefficients allowed by C."""
    return _null_space(np.asarray(C, float).reshape(-1, basis.B.shape[0]) @ basis.B, basis.ndof)


def implied_constraints(basis, Q):
    """
    For every site whose displacement space shrinks under Q:
    list of (site, nfrozen, nallowed) - nallowed is the number of
    independent directions the symmetry lets the site move in, nfrozen how
    many of them the constraints remove.
    """
    out = []
    for site in range(basis.nsites):
        Bs = basis.B[3 * site : 3 * site + 3]
        full = _rank(Bs)
        free = _rank(Bs @ Q) if Q.shape[1] else 0
        if free < full:
            out.append((site, full - free, full))
    return out


# -- cell --------------------------------------------------------------------
def cell_constraint_rows(names, cellp, ref_cell=None, tol=1e-6):
    """
    Rows (k, 1 + nshape) on p = (v, a). The length of reference lattice
    vector n changes by exp(v/3 + sum_k a_k n.E_k.n) - exact only when n is
    an eigenvector of every shape mode, otherwise ValueError.
    """
    nshape = cellp.nshape
    rows = []
    for name in names:
        if name == "volume":
            row = np.zeros(1 + nshape)
            row[0] = 1.0
            rows.append(row)
        elif name == "shape":
            for k in range(nshape):
                row = np.zeros(1 + nshape)
                row[1 + k] = 1.0
                rows.append(row)
        else:
            rows.append(lattice_length_row(name, cellp, ref_cell, tol))
    return np.array(rows).reshape(-1, 1 + nshape)


def lattice_length_row(name, cellp, ref_cell, tol=1e-6):
    if ref_cell is None:
        raise ValueError(
            f"Fixing the lattice length {name!r} needs the reference cell from sym/symt.inp"
        )
    n = np.asarray(ref_cell, float)[LATTICE.index(name)]
    n = n / np.linalg.norm(n)
    row = [1.0 / 3.0]
    for E in cellp.modes:
        lam = float(n @ E @ n)
        if np.linalg.norm(E @ n - lam * n) > tol:
            raise ValueError(
                f"Cannot fix the length of lattice vector {name}: the symmetry-allowed "
                "cell deformations rotate it (it is not a principal axis of the strain); "
                "fix 'volume' and/or 'shape' instead"
            )
        row.append(lam)
    return np.array(row)


def cell_subspace(rows, ncell):
    """Pc (1 + nshape, nfree): orthonormal basis of the allowed (v, a)."""
    return _null_space(rows, ncell)


def implied_cell_lengths(cellp, Pc, ref_cell):
    """Lattice vectors (names) whose length is fixed by the constraints."""
    if ref_cell is None:
        return []
    out = []
    for name in LATTICE:
        try:
            row = lattice_length_row(name, cellp, ref_cell)
        except ValueError:
            continue
        if Pc.shape[1] == 0 or np.linalg.norm(row @ Pc) < 1e-8:
            out.append(name)
    return out


# -- setup ---------------------------------------------------------------------
@dataclass
class Constraints:
    Q: np.ndarray  # (ndof, nfree)
    Pc: np.ndarray  # (1 + nshape, nfree_cell)
    selection: dict  # {site: components} explicitly selected
    implied: list  # (site, nfrozen, nallowed)
    fixed_lengths: list  # lattice vectors with fixed length
    sites: np.ndarray | None  # reference atom of each symcof site

    @property
    def nfree(self):
        return self.Q.shape[1]

    @property
    def nfree_cell(self):
        return self.Pc.shape[1]

    def site_label(self, site):
        if self.sites is not None:
            return f"atom {int(self.sites[site]) + 1}"
        return f"site {site + 1}"

    def describe(self, basis):
        """Human readable lines on what the constraints fix."""
        lines = []
        for site, nfrozen, nallowed in self.implied:
            label = self.site_label(site)
            t = int(basis.type_of_site[site]) + 1
            what = "fixed" if nfrozen == nallowed else f"{nfrozen} of {nallowed} directions fixed"
            extra = "" if site in self.selection else " (implied by symmetry)"
            lines.append(f"{label} (type {t}): {what}{extra}")
        if any(site not in self.selection for site, _, _ in self.implied):
            lines.append(
                "Symmetry-equivalent sites move together; to constrain one atom but "
                "not its equivalents, lower the symmetry first (separate types)"
            )
        if self.fixed_lengths:
            lines.append(f"Fixed lattice lengths: {', '.join(self.fixed_lengths)}")
        return lines


def build_constraints(basis, cellp, fix_atoms=(), fix_cell=(), sites=None, ref_cell=None,
                      ase_constraints=()):
    """
    Constraints for parsed or raw specs and/or ASE constraint objects
    (FixAtoms, FixCartesian, FixScaled on the reference atoms).
    `sites`/`ref_cell` come from the reference structure (sym/symt.inp) and
    are only needed for atom numbers and lattice directions.
    """
    atom_specs = parse_atom_specs(fix_atoms) if not _parsed(fix_atoms) else list(fix_atoms)
    atom_specs += specs_from_ase(ase_constraints)
    cell_specs = parse_cell_specs(fix_cell)
    selection = selected_sites(atom_specs, basis, sites)
    C = atom_constraint_rows(selection, basis.nsites, ref_cell)
    Q = internal_subspace(basis, C)
    rows = cell_constraint_rows(cell_specs, cellp, ref_cell)
    Pc = cell_subspace(rows, 1 + cellp.nshape)
    fixed_lengths = implied_cell_lengths(cellp, Pc, ref_cell) if cell_specs else []
    return Constraints(
        Q=Q, Pc=Pc, selection=selection, implied=implied_constraints(basis, Q),
        fixed_lengths=fixed_lengths, sites=sites,
    )


def _parsed(specs):
    return bool(specs) and not isinstance(specs, str) and all(
        isinstance(s, AtomSpec) for s in specs
    )
