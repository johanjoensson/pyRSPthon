import os
import numpy as np
import pytest
from scipy.linalg import expm

from pyRSPthon.read import read_symcof
from pyRSPthon.relax.strain import allowed_shape_modes, CellParameters

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def test_cubic_group_has_no_shape_mode():
    sym = read_symcof(os.path.join(FIX, "symcof_fcc"))
    assert allowed_shape_modes(sym.rotations) == []


def test_low_symmetry_group_modes():
    sym = read_symcof(os.path.join(FIX, "symcof_nio_afm"))  # 4 ops, monoclinic 2/m
    modes = allowed_shape_modes(sym.rotations)
    assert len(modes) == 3  # 4 invariant strain components minus the trace
    for m in modes:
        assert np.trace(m) == pytest.approx(0, abs=1e-12)
        assert np.linalg.norm(m) == pytest.approx(1)
        for r in sym.rotations:
            assert r @ m @ r.T == pytest.approx(m)


def test_trigonal_and_hexagonal_groups_one_mode():
    c3 = [expm(np.cross(np.eye(3), [0, 0, 1]) * t) for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    c6 = [expm(np.cross(np.eye(3), [0, 0, 1]) * t) for t in np.arange(6) * np.pi / 3]
    assert len(allowed_shape_modes(c3)) == 1
    assert len(allowed_shape_modes(c6)) == 1
    # trivial group: all 5 traceless modes
    assert len(allowed_shape_modes([np.eye(3)])) == 5


def test_cell_parameters_roundtrip_and_volume():
    c6 = [expm(np.cross(np.eye(3), [0, 0, 1]) * t) for t in np.arange(6) * np.pi / 3]
    cp = CellParameters(7.5, c6)
    L, S = cp.cell(0.03, [0.02])
    assert np.linalg.det(S) == pytest.approx(1.0)
    assert L == pytest.approx(7.5 * np.exp(0.01))
    # total deformation = L/L0 * S: volume change is exp(v)
    F = (L / 7.5) * S
    v, a, res, ang = cp.decompose(F)
    assert v == pytest.approx(0.03) and a == pytest.approx([0.02])
    assert res < 1e-12 and ang < 1e-7
    # a shear breaks the symmetry
    Fbad = F @ expm(np.array([[0, 0.05, 0], [0.05, 0, 0], [0, 0, 0]]))
    assert cp.decompose(Fbad)[2] > 1e-3


def test_existing_strain_is_composed():
    cp = CellParameters(7.5, [np.eye(3)], strain0=np.diag([1.02, 1.0, 0.98]))
    assert cp.strain_matrix(np.zeros(5)) == pytest.approx(np.diag([1.02, 1, 0.98]))
