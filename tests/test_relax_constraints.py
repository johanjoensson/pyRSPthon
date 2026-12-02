import os

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr

from pyRSPthon.ase.atoms import write_symt
from pyRSPthon.read import read_symcof, read_symcof_types
from pyRSPthon.relax.constraints import (
    AtomSpec,
    atom_constraint_rows,
    build_constraints,
    cell_constraint_rows,
    parse_atom_specs,
    parse_cell_specs,
)
from pyRSPthon.relax.harmonics import DisplacementBasis
from pyRSPthon.relax.relax import relax
from pyRSPthon.relax.strain import CellParameters

from test_relax_relax import FIX, calc, kw  # noqa: F401  (fixture)

NIO = os.path.join(FIX, "symcof_nio_afm")
SI = os.path.join(FIX, "symcof_si_r3m")


def _group(*gens):
    """Closure of a set of 3x3 generators."""
    ops = [np.eye(3)]
    frontier = list(ops)
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                p = np.rint(h @ g * 1e9) / 1e9
                if not any(np.allclose(p, q) for q in ops):
                    ops.append(p)
                    new.append(p)
        frontier = new
    return np.array(ops)


C4Z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
C2X = np.diag([1.0, -1, -1])
C6Z = np.array([[0.5, -np.sqrt(3) / 2, 0], [np.sqrt(3) / 2, 0.5, 0], [0, 0, 1]])
MONO = _group(np.diag([-1.0, 1, -1]), -np.eye(3))  # 2/m, unique axis b
TETRA = _group(C4Z, C2X, -np.eye(3))
HEXA = _group(C6Z, C2X, -np.eye(3))
HEX_CELL = np.array([[1.0, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 1.6]])


# -- parsing ---------------------------------------------------------------
def test_parse_atom_specs():
    specs = parse_atom_specs(["1", "3:z,2-3:XY", "type:2", "type:1:c"])
    got = [(s.kind, s.index, s.components) for s in specs]
    assert got == [
        ("atom", 0, "xyz"), ("atom", 2, "z"), ("atom", 1, "xy"), ("atom", 2, "xy"),
        ("type", 1, "xyz"), ("type", 0, "c"),
    ]


@pytest.mark.parametrize("bad", ["0", "3:w", "3-1", "x", "type:", "1:z:y", "3:"])
def test_parse_atom_specs_errors(bad):
    with pytest.raises(ValueError):
        parse_atom_specs(bad)


def test_parse_cell_specs():
    assert parse_cell_specs(["volume", "a,c", "a"]) == ["volume", "a", "c"]
    with pytest.raises(ValueError):
        parse_cell_specs("angle")


# -- internal coordinates ----------------------------------------------------
def test_fixing_one_site_fixes_its_orbit():
    basis = DisplacementBasis.from_symcof(NIO, 10.0)  # O sites 3, 4 (type 3)
    cellp = CellParameters(10.0, read_symcof(NIO).rotations)
    cons = build_constraints(basis, cellp, "3", sites=np.arange(4))
    assert basis.ndof == 2 and cons.nfree == 0
    assert cons.implied == [(2, 2, 2), (3, 2, 2)]
    text = "\n".join(cons.describe(basis))
    assert "atom 4 (type 3): fixed (implied by symmetry)" in text
    assert "lower the symmetry" in text


def test_component_fix_propagates_partially():
    basis = DisplacementBasis.from_symcof(NIO, 10.0)
    cellp = CellParameters(10.0, read_symcof(NIO).rotations)
    cons = build_constraints(basis, cellp, "3:z", sites=np.arange(4))
    assert cons.nfree == 1
    assert cons.implied == [(2, 1, 2), (3, 1, 2)]
    # the remaining coefficient direction leaves z of site 3 unchanged
    u = basis.to_cartesian(cons.Q[:, 0])
    assert u[2, 2] == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(u[2]) > 1


def test_atom_numbers_need_reference():
    basis = DisplacementBasis.from_symcof(SI, 10.0)
    cellp = CellParameters(10.0, read_symcof(SI).rotations)
    with pytest.raises(ValueError, match="type:N"):
        build_constraints(basis, cellp, "1")
    with pytest.raises(ValueError, match="only 2 types"):
        build_constraints(basis, cellp, "type:3")


def test_translation_modes_inside_constraints():
    basis = DisplacementBasis(np.eye(6), [3, 3], [0, 1])  # 2 free sites
    cellp = CellParameters(10.0, [np.eye(3)])
    assert len(basis.translation_modes()) == 3
    for spec, nfree, ntrans in (("type:1:z", 5, 2), ("type:1", 3, 0), ("type:1:xy", 4, 1)):
        cons = build_constraints(basis, cellp, spec)
        reduced = DisplacementBasis(basis.B @ cons.Q, [cons.nfree], basis.type_of_site)
        assert cons.nfree == nfree
        assert len(reduced.translation_modes()) == ntrans


def test_lattice_components_are_fractional():
    rows = atom_constraint_rows({0: "abc"}, 1, HEX_CELL)
    for j, d in enumerate(HEX_CELL):
        # moving along lattice vector j changes only fractional coordinate j
        assert np.flatnonzero(np.abs(rows @ d) > 1e-12).tolist() == [j]


# -- cell ----------------------------------------------------------------------
def test_tetragonal_cell_lengths():
    cellp = CellParameters(10.0, TETRA)
    assert cellp.nshape == 1
    basis = DisplacementBasis(np.zeros((3, 0)), [0], [0])
    cons = build_constraints(basis, cellp, fix_cell="a", ref_cell=np.diag([1.0, 1, 1.4]))
    assert cons.nfree_cell == 1
    assert cons.fixed_lengths == ["a", "b"]
    # the remaining direction keeps a, changes c
    v, a1 = cons.Pc[:, 0]
    E = cellp.modes[0]
    assert v / 3 + a1 * E[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert abs(v / 3 + a1 * E[2, 2]) > 1e-3
    both = build_constraints(basis, cellp, fix_cell=["volume", "shape"])
    assert both.nfree_cell == 0


def test_hexagonal_cell_c_fixed():
    cellp = CellParameters(10.0, HEXA)
    basis = DisplacementBasis(np.zeros((3, 0)), [0], [0])
    cons = build_constraints(basis, cellp, fix_cell="c", ref_cell=HEX_CELL)
    assert cons.nfree_cell == 1 and cons.fixed_lengths == ["c"]


def test_length_of_rotated_vector_is_refused():
    cellp = CellParameters(10.0, MONO)
    oblique = np.array([[1.0, 0, 0], [0, 1.2, 0], [0.3, 0, 1.5]])
    with pytest.raises(ValueError, match="principal axis"):
        cell_constraint_rows(["c"], cellp, oblique)
    # the unique axis b is a principal axis of every allowed strain
    assert cell_constraint_rows(["b"], cellp, oblique).shape == (1, 1 + cellp.nshape)


# -- relaxation with the fake RSPt (E depends on x0 - x1) ----------------------
@pytest.mark.parametrize("method", ["auto", "nelder-mead"])
def test_relax_with_fixed_type(calc, method):  # noqa: F811
    import shutil

    free = relax(forces="off", fmax=1e-5, etol=1e-10, max_steps=40, method=method, **kw(calc))
    shutil.rmtree(calc / "relax")
    os.remove(calc / "deltatau")
    res = relax(forces="off", fmax=1e-5, etol=1e-10, max_steps=40, method=method,
                fix_atoms="type:1", **kw(calc))
    assert res["converged"] and res["nfree_positions"] == 1
    assert res["x"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["x"][1] == pytest.approx(-0.3, abs=2e-3)
    if method == "auto":  # finite differences are not taken along frozen directions
        assert res["nruns"] < free["nruns"]
    # (Nelder-Mead: fixing type 1 only removes the translation zero mode, so the
    # effective dimension stays 1 and no saving is expected)


def test_fd_gradient_only_over_free_directions(calc, monkeypatch):  # noqa: F811
    # with 1 of 3 directions free, the BFGS path must not difference the fixed ones
    import pyRSPthon.relax.relax as rr

    sizes = []
    real = rr.fd_gradient
    monkeypatch.setattr(rr, "fd_gradient", lambda f, z, d: sizes.append(len(z)) or real(f, z, d))
    basis = DisplacementBasis(np.eye(6), [3, 3], [0, 1])

    class Engine:
        def __init__(self):
            self.basis = basis

        def evaluate(self, x, v, a, need_forces=False):
            class Ev:
                ok = True
                energy = float((x[2] - x[5] - 0.3) ** 2)
            return Ev()

    cellp = CellParameters(10.0, [np.eye(3)])
    cons = build_constraints(basis, cellp, ["type:1", "type:2:xy"])
    assert cons.nfree == 1
    res = rr._relax_internal(Engine(), np.zeros(6), 0.0, (), False, 1e-6, 0.0, 30,
                             1e-3, 0.01, 1.0, Q=cons.Q)
    assert res.x[2] == 0.0 and res.x[5] == pytest.approx(-0.3, abs=1e-3)
    two = build_constraints(basis, cellp, ["type:1:xy", "type:2:xy"])
    sizes.clear()
    rr._relax_internal(Engine(), np.zeros(6), 0.0, (), False, 1e-6, 0.0, 30,
                       1e-3, 0.01, 1.0, Q=two.Q)
    assert sizes and set(sizes) == {2}


def r3m_cell(rotations, scale=20.0):
    """Rhombohedral lattice compatible with the R3m rotations of the fixture."""
    r3 = rotations[1]
    w, v = np.linalg.eig(r3)
    n = np.real(v[:, np.argmin(abs(w - 1))])
    w, v = np.linalg.eig(rotations[3])  # a mirror
    m = np.real(v[:, np.argmin(abs(w + 1))])
    vec = n + np.cross(m, n)
    return np.array([vec, r3 @ vec, r3 @ r3 @ vec]) * scale


def test_relax_with_forces_and_atom_number(calc):  # noqa: F811
    types = read_symcof_types("symcof")
    taus = np.array([s.tau for t in types for s in t.sites]) * 10.0 * Bohr
    os.makedirs("sym", exist_ok=True)
    cell = r3m_cell(read_symcof("symcof").rotations)
    write_symt(Atoms("Si2", positions=taus, cell=cell, pbc=True), prefix="sym")
    res = relax(forces="on", fmax=1e-5, fix_atoms=["2"], **kw(calc))
    assert res["converged"]
    assert res["x"][1] == pytest.approx(0.0, abs=1e-12)
    assert res["x"][0] == pytest.approx(0.3, abs=1e-3)


def test_reference_in_other_frame_is_refused(calc):  # noqa: F811
    types = read_symcof_types("symcof")
    taus = np.array([s.tau for t in types for s in t.sites]) * 10.0 * Bohr
    os.makedirs("sym", exist_ok=True)
    write_symt(Atoms("Si2", positions=taus, cell=np.eye(3) * 50.0, pbc=True), prefix="sym")
    with pytest.raises(ValueError, match="cartesian frame"):
        relax(fix_atoms=["2"], **kw(calc))


def test_relax_cell_at_fixed_volume(calc):  # noqa: F811
    res = relax(positions=False, cell=True, fix_cell="volume", cell_box=0.05,
                max_cell_steps=12, **kw(calc))
    assert res["nfree_cell"] == 1
    assert res["v"] == pytest.approx(0.0, abs=1e-12)
    s00 = float((calc / "strain_matrix").read_text().split("\n")[2].split()[0])
    assert s00 == pytest.approx(0.98, abs=5e-3)


def test_everything_fixed_is_refused(calc):  # noqa: F811
    with pytest.raises(RuntimeError, match="Nothing to relax"):
        relax(fix_atoms=["type:1", "type:2"], **kw(calc))
    with pytest.raises(RuntimeError, match="Nothing to relax"):
        relax(positions=False, cell=True, fix_cell=["volume", "shape"], **kw(calc))


def test_spec_objects_accepted():
    basis = DisplacementBasis.from_symcof(SI, 10.0)
    cellp = CellParameters(10.0, read_symcof(SI).rotations)
    cons = build_constraints(basis, cellp, [AtomSpec("type", 0, "xyz", "type:1")])
    assert cons.nfree == 1
