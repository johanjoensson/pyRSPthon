"""
Guards against silently wrong physics (from the physics review):
symt.inp round trips that change the setup, spts fields RSPt misreads,
cell changes that drop magnetic order, time reversal where it is wrong,
low-symmetry k-point reduction, and green.inp label limits.
"""

import os
import textwrap

import numpy as np
import pytest
from ase.units import Bohr

from pyRSPthon.ase import read_symt, write_symt
from pyRSPthon.kpts.grid import (
    check_time_reversal,
    fold_to_bz,
    generate_grid,
    get_kpts,
    reciprocal_ops,
    reduce_grid,
)
from pyRSPthon.kpts.path import check_green_labels
from pyRSPthon.kpts.spts import write_spts
from pyRSPthon.read.symcof import read_symcof
from pyRSPthon.setup import load_structure, parse_moments
from test_relax_constraints import r3m_cell

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")

FCC = """\
lengthscale
 6.8
latticevectors
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
atoms
 1
 0.0 0.0 0.0 29 l a
"""


def write(path, text):
    path.write_text(textwrap.dedent(text))
    return str(path)


# --------------------------------------------------------------------------
# symt.inp round trips
# --------------------------------------------------------------------------


def test_round_trip_does_not_invent_mtradii_or_lmax(tmp_path):
    """symt's default is mtradii 3; writing a filled-in 0 halved the radii."""
    atoms = read_symt(write(tmp_path / "symt.inp", FCC))
    assert "mtradii" not in atoms.info and "lmax" not in atoms.info
    out = tmp_path / "out"
    out.mkdir()
    write_symt(atoms, prefix=str(out))
    text = (out / "symt.inp").read_text()
    assert "mtradii" not in text and "lmax" not in text

    atoms = read_symt(write(tmp_path / "symt3.inp", FCC + "mtradii\n 3\nlmax\n 6\n"))
    assert atoms.info["mtradii"] == 3 and atoms.info["lmax"] == 6
    write_symt(atoms, prefix=str(out))
    again = read_symt(str(out / "symt.inp"))
    assert again.info["mtradii"] == 3 and again.info["lmax"] == 6


def test_strainmatrix_is_applied_and_round_trips(tmp_path):
    """
    symt and RSPt map every lattice vector (column) to S a, with S as
    written (row-major). The Atoms cell is the strained one; writing
    divides S out again so symt does not apply it twice.
    """
    S = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.2]])
    block = "strainmatrix\n" + "\n".join(" ".join(map(str, row)) for row in S) + "\n"
    atoms = read_symt(write(tmp_path / "symt.inp", FCC + block))
    cell0 = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    expected = 6.8 * Bohr * (cell0 @ S.T)
    assert np.allclose(atoms.cell[:], expected)
    assert np.allclose(atoms.info["strainmatrix"], S)

    out = tmp_path / "out"
    out.mkdir()
    write_symt(atoms, prefix=str(out))
    again = read_symt(str(out / "symt.inp"))
    assert np.allclose(again.info["strainmatrix"], S)  # not transposed
    assert np.allclose(again.cell[:], expected)  # not strained twice


def test_offsets_are_added_in_the_atoms_own_coordinates(tmp_path):
    """symt adds offsets before converting cartesian atoms to lattice coordinates."""
    text = FCC.replace(" 0.0 0.0 0.0 29 l a", " 0.0 0.0 0.0 29 c a") + "offsets\n 0.25 0.25 0.0 c\n"
    atoms = read_symt(write(tmp_path / "symt.inp", text))
    cell0 = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    frac = np.linalg.solve(cell0.T, [0.25, 0.25, 0.0])
    assert np.allclose(atoms.get_scaled_positions(wrap=False)[0], frac)


# --------------------------------------------------------------------------
# spts as RSPt reads it: (3f18.0, i6), fixed columns
# --------------------------------------------------------------------------


def read_spts_fixed_columns(path):
    """Read spts the way Fortran does: 3 fields of 18 characters, then 6."""
    with open(path) as f:
        lines = f.read().splitlines()
    nk = int(lines[3].split()[0])
    kpts, weights = [], []
    for line in lines[5 : 5 + nk]:
        kpts.append([float(line[18 * i : 18 * (i + 1)]) for i in range(3)])
        weights.append(int(line[54:60]))
    return np.array(kpts), np.array(weights)


def test_spts_columns_hold_for_unreduced_cells(tmp_path):
    """k-points of a cell that is not reduced reach |x| >= 1 after folding."""
    cell = 4.0 * np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=float)
    points, D, _ = generate_grid((8, 8, 8))
    kpoints = fold_to_bz(points / D, cell)
    assert np.abs(kpoints).max() >= 1.0
    weights = np.arange(1, len(kpoints) + 1) * 7  # multi-digit weights
    path = tmp_path / "spts"
    write_spts(str(path), kpoints, weights)
    k_read, w_read = read_spts_fixed_columns(path)
    assert np.array_equal(w_read, weights)
    assert np.allclose(k_read, kpoints, atol=1e-12)


# --------------------------------------------------------------------------
# Magnetic order survives (or the change is refused)
# --------------------------------------------------------------------------

NIO_AFM = os.path.join(EXAMPLES, "03-antiferromagnet-NiO", "NiO_afm.xyz")


@pytest.mark.parametrize("option", ["symmetrize", "primitive"])
def test_cell_changes_refuse_per_site_moments(option):
    pytest.importorskip("spglib")
    with pytest.raises(ValueError, match="magnetic moments"):
        load_structure(NIO_AFM, **{option: True})


def test_per_element_moment_cannot_flatten_afm_order():
    atoms = load_structure(NIO_AFM)
    with pytest.raises(ValueError, match="both signs"):
        parse_moments(["Ni=0.6"], atoms)
    parse_moments(["O=0.0"], atoms)  # elements without per-site moments: fine
    with pytest.raises(ValueError, match="not a number"):
        parse_moments(["O=abc"], atoms)


# --------------------------------------------------------------------------
# k-point reduction in a low-symmetry group (no inversion)
# --------------------------------------------------------------------------


@pytest.fixture
def r3m():
    rotations = read_symcof(os.path.join(FIXTURES, "symcof_si_r3m")).rotations
    cell = r3m_cell(rotations)
    return rotations, cell, reciprocal_ops(rotations, cell)


def test_r3m_has_no_inversion(r3m):
    rotations, _, _ = r3m
    assert not any(np.allclose(R, -np.eye(3)) for R in rotations)


def test_low_symmetry_reduction_uses_symcof_only(r3m):
    rotations, cell, ops = r3m
    points, D, _ = generate_grid((6, 6, 6))
    reps, weights, n_used = reduce_grid(points, D, ops)
    assert n_used == len(rotations)
    assert weights.sum() == len(points)
    # Every weight is exactly the size of the point's symcof orbit, and the
    # orbits partition the grid: no point is merged by anything else.
    index = {tuple(p) for p in points}
    seen = set()
    for r, w in zip(reps, weights):
        orbit = {tuple(H @ r % D) for H in ops}
        assert orbit <= index
        assert len(orbit) == w
        assert not (orbit & seen)
        seen |= orbit
    assert seen == index

    # Time reversal (only when asked) and a larger group both merge more.
    _, w_tr, _ = reduce_grid(points, D, ops, time_reversal=True)
    assert len(w_tr) < len(weights) and w_tr.sum() == len(points)
    bigger = list(ops) + [-H for H in ops]
    _, w_big, _ = reduce_grid(points, D, bigger)
    assert len(w_big) < len(weights)


def test_time_reversal_guard():
    no_inv = [np.eye(3), np.diag([1.0, 1.0, -1.0])]
    with_inv = no_inv + [-np.eye(3)]
    with pytest.raises(ValueError, match="E\\(k\\) and E\\(-k\\) differ"):
        check_time_reversal(no_inv, spinpol=True, fullrel=True)
    check_time_reversal(with_inv, spinpol=True, fullrel=True)
    check_time_reversal(no_inv, spinpol=True, fullrel=False)  # collinear magnet: exact
    check_time_reversal(no_inv, spinpol=False, fullrel=True)  # non-magnetic SOC: exact


def test_get_kpts_time_reversal_flag_matters_without_inversion(r3m, tmp_path):
    rotations, cell, _ = r3m
    symcof = os.path.join(FIXTURES, "symcof_si_r3m")
    k_plain, w_plain = get_kpts(cell, (6, 6, 6), symcof_path=symcof)
    k_tr, w_tr = get_kpts(cell, (6, 6, 6), symcof_path=symcof, time_reversal=True)
    assert w_plain.sum() == w_tr.sum() == 216
    assert len(k_tr) < len(k_plain)


# --------------------------------------------------------------------------
# green.inp spectrum labels
# --------------------------------------------------------------------------


def test_green_labels_are_single_ascii_characters():
    assert check_green_labels(["Γ", "X", "G"]) == ["G", "X", "G"]
    with pytest.raises(ValueError, match="one ASCII character"):
        check_green_labels(["G", "X1", "M"])
    with pytest.raises(ValueError, match="at most 20"):
        check_green_labels(["G", "X"] * 11)


# --------------------------------------------------------------------------
# symt.inp coordinates: symt compares positions to machine precision
# --------------------------------------------------------------------------


def test_pad_coordinates_completes_rounded_special_positions():
    from pyRSPthon.ase.atoms import pad_coordinates

    x = np.array([[0.333333, 0.666667, 0.25], [0.166667, 0.083333, 0.3819],
                  [0.9999999, 0.5, 0.7500000000000001]])
    out, n, shift = pad_coordinates(x)
    assert np.array_equal(out[0], [1 / 3, 2 / 3, 0.25])
    assert np.array_equal(out[1], [1 / 6, 1 / 12, 0.3819])  # u stays
    assert np.array_equal(out[2], [0.0, 0.5, 0.75])  # 0.9999999 is the origin
    assert n == 5 and shift == pytest.approx(1 / 3 - 0.333333)  # float noise not counted
    assert pad_coordinates(x, tol=0)[1] == 0
    assert np.array_equal(pad_coordinates(x, tol=0)[0], x)


def test_write_symt_pads_and_reports(tmp_path):
    from ase import Atoms

    hcp = Atoms("Mg2", cell=[[3.21, 0, 0], [-1.605, 2.77994, 0], [0, 0, 5.21]], pbc=True,
                scaled_positions=[[0.333333, 0.666667, 0.25], [0.666667, 0.333333, 0.75]])
    done = write_symt(hcp, prefix=str(tmp_path))
    assert done["padded"] == 4
    text = (tmp_path / "symt.inp").read_text()
    assert "0.333333333333333" in text and "0.666666666666667" in text
    assert write_symt(hcp, prefix=str(tmp_path), pad_tol=0)["padded"] == 0
    assert "0.333333000000000" in (tmp_path / "symt.inp").read_text()
