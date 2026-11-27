import os
import numpy as np
import pytest

from pyRSPthon.read import read_symcof, read_symcof_types
from pyRSPthon.relax.harmonics import DisplacementBasis, setcom

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
NIO = os.path.join(FIX, "symcof_nio_afm")
SI = os.path.join(FIX, "symcof_si")


def test_setcom_is_rotation():
    r = setcom(0.3, 1.1, -0.7)
    assert r @ r.T == pytest.approx(np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_si_diamond_has_no_dofs():
    b = DisplacementBasis.from_symcof(SI, 10.0)
    assert b.ndof == 0 and b.nharm_per_type == [0, 0]
    x, res = b.project(np.ones((2, 3)))
    assert x.size == 0 and res > 0


def test_nio_basis_shape_and_roundtrip():
    b = DisplacementBasis.from_symcof(NIO, 7.9)
    assert b.nharm_per_type == [0, 0, 2]
    assert b.B.shape == (12, 2)
    x = np.array([0.013, -0.021])
    got, res = b.project(b.to_cartesian(x))
    assert got == pytest.approx(x) and res < 1e-12
    # a displacement of the first (dof-free) site breaks the symmetry
    d = b.to_cartesian(x)
    d[0, 0] += 0.01
    assert b.project(d)[1] > 1e-4


def _sets_invariant(basis, rotations, x):
    d = basis.to_cartesian(x)
    for it in range(len(basis.nharm_per_type)):
        dt = d[basis.type_of_site == it]
        for rot in rotations:
            rd = dt @ rot.T
            # every rotated displacement equals one of the originals
            for v in rd:
                assert np.min(np.linalg.norm(dt - v, axis=1)) < 1e-9


@pytest.mark.parametrize("name", ["symcof_nio_afm", "symcof_si_r3m"])
def test_displacements_invariant_under_group(name):
    path = os.path.join(FIX, name)
    sym = read_symcof(path)
    b = DisplacementBasis.from_symcof(path, 2.0)
    rng = np.random.default_rng(1)
    _sets_invariant(b, sym.rotations, rng.normal(size=b.ndof))


def test_si_r3m_translation_mode():
    path = os.path.join(FIX, "symcof_si_r3m")
    b = DisplacementBasis.from_symcof(path, 7.0)
    assert b.nharm_per_type == [1, 1]
    modes = b.translation_modes()
    assert modes.shape == (1, 2)
    assert abs(modes[0, 0]) == pytest.approx(abs(modes[0, 1]))
    # the translation mode moves both sites identically
    d = b.to_cartesian(modes[0])
    assert d[0] == pytest.approx(d[1])
    # relative mode survives the projector
    P = b.translation_projector()
    assert np.linalg.matrix_rank(P) == 1
    # milestone-0 check against RSPt's own printout: deltatau 0.002 on
    # type 1 shifts it by -0.000816497 (Wyckoff, all three components)
    frac = b.to_cartesian([0.002, 0.0])[0]
    A = np.array([[1, 0.5, 0.5], [0, 0.866025403784439, 0.288675134594813],
                  [0, 0, 0.816496580927726]]) * 7.255773198834185
    b7 = DisplacementBasis.from_symcof(path, 7.255773198834185)
    frac = b7.to_cartesian([0.002, 0.0])[0] @ np.linalg.inv(A.T)
    assert frac == pytest.approx([-0.000816496580927] * 3, abs=1e-12)


def test_translation_modes_nio_none_and_gradient_scale():
    b = DisplacementBasis.from_symcof(NIO, 3.0)
    assert b.translation_modes().shape == (0, 2)
    assert b.force_scale() == pytest.approx([2 * 3.0, 2 * 3.0])
    assert b.gradient([0.1, -0.2]) == pytest.approx([-0.6, 1.2])


def test_site_map_with_periodicity():
    b = DisplacementBasis.from_symcof(NIO, 1.0)
    cell = np.diag([2.0, 2.0, 3.0])
    ref = np.array([[0.0, 0, 0], [1, 1, 0], [1, 1, 0.75]])
    pos = np.array([[1, 1, 0.75], [0, 0, 3.0], [1, 1, 0.0]])
    m = b.site_map(pos, ref, cell)
    assert list(m) == [1, 2, 0]
    with pytest.raises(ValueError):
        b.site_map(pos + 0.3, ref, cell)
