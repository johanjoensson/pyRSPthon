"""
The cub port (pyRSPthon.kpts.cub): spts and tetra byte-identical to what
RSPt's cub wrote for the same input (fixtures/cub/*: symt.inp, symcof,
cub.inp, cub's spts and tetra, the grid in args.json), and the
`pyrspthon kpts grid` wiring.
"""

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pyRSPthon.ase import read_symt
from pyRSPthon.kpts.cub import cub_mesh, read_cub_inp, read_tetra_header, write_tetra
from pyRSPthon.kpts.spts import read_spts, write_spts
from pyRSPthon.read.symcof import read_symcof

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "cub")
CASES = sorted(os.path.basename(d) for d in glob.glob(os.path.join(FIXTURES, "*")))
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))


def load_case(name):
    d = os.path.join(FIXTURES, name)
    args = json.load(open(os.path.join(d, "args.json")))
    R, M = read_cub_inp(os.path.join(d, "cub.inp"))
    cell = read_symt(os.path.join(d, "symt.inp")).cell[:]
    rotations = read_symcof(os.path.join(d, "symcof")).rotations
    return d, args, R, M, cell, rotations


def test_there_are_cases():
    assert len(CASES) >= 6


@pytest.mark.parametrize("name", CASES)
def test_byte_identical_to_cub(name, tmp_path):
    d, args, R, M, cell, rotations = load_case(name)
    mesh = cub_mesh(cell, rotations, args["nk"], args["shift_num"], args["shift_den"],
                    map_matrix=M, time_reversal=args["time_reversal"], cub_R=R)
    write_spts(str(tmp_path / "spts"), mesh.kpoints, mesh.weights, grid=args["nk"],
               shift_num=args["shift_num"], shift_den=args["shift_den"])
    write_tetra(str(tmp_path / "tetra"), mesh)
    assert (tmp_path / "spts").read_text() == open(os.path.join(d, "spts")).read()
    assert (tmp_path / "tetra").read_text() == open(os.path.join(d, "tetra")).read()


@pytest.mark.parametrize("name", CASES)
def test_without_cub_inp_only_boundary_ties_may_fold_differently(name):
    """Without cub.inp's R the numbering and the tetrahedra are the same;
    a k-point may only fold to another image of itself."""
    d, args, R, M, cell, rotations = load_case(name)
    mesh = cub_mesh(cell, rotations, args["nk"], args["shift_num"], args["shift_den"],
                    map_matrix=M, time_reversal=args["time_reversal"])
    k, w, iwsum, _ = read_spts(os.path.join(d, "spts"))
    assert np.array_equal(mesh.weights, w) and mesh.total_weight == iwsum
    diff = mesh.kpoints - k
    assert np.allclose(diff, np.rint(diff), atol=1e-12)
    _, _, _, ntet, _ = read_tetra_header(os.path.join(d, "tetra"))
    assert len(mesh.tetrahedra) == ntet


@pytest.mark.parametrize("name", CASES)
def test_tetrahedra_cover_the_grid(name):
    d, args, R, M, cell, rotations = load_case(name)
    mesh = cub_mesh(cell, rotations, args["nk"], args["shift_num"], args["shift_den"],
                    map_matrix=M, time_reversal=args["time_reversal"], cub_R=R)
    assert mesh.tet_weights.sum() == mesh.total_tet_weight
    assert mesh.total_tet_weight == 6 * mesh.total_weight
    assert mesh.tetrahedra.min() >= 1 and mesh.tetrahedra.max() == len(mesh.kpoints)
    assert np.all(np.diff(mesh.tetrahedra, axis=1) >= 0)  # corners ascending
    assert mesh.weights.sum() == mesh.total_weight


def test_identity_group_gives_the_full_grid():
    cell = 3.0 * np.eye(3)
    mesh = cub_mesh(cell, [np.eye(3)], (3, 4, 5))
    assert len(mesh.kpoints) == 60 and set(mesh.weights) == {1}
    assert len(mesh.tetrahedra) == 6 * 60 and set(mesh.tet_weights) == {1}
    # cub's numbering: n1 slowest, n3 fastest
    assert np.allclose(mesh.kpoints[1], [0, 0, 0.2]) and np.allclose(mesh.kpoints[5], [0, 0.25, 0])


# --------------------------------------------------------------------------
# The real cub, when RSPt is installed
# --------------------------------------------------------------------------


def _cub_binary():
    home = os.environ.get("RSPTHOME")
    path = os.path.join(home, "bin", "cub") if home else None
    return path if path and os.access(path, os.X_OK) else None


@pytest.mark.skipif(_cub_binary() is None, reason="needs $RSPTHOME/bin/cub")
@pytest.mark.parametrize("nk, num, den", [((6, 6, 6), (0, 0, 0), (1, 1, 1)),
                                          ((5, 5, 5), (1, 1, 1), (2, 2, 2))])
def test_against_the_installed_cub(nk, num, den, tmp_path):
    d, args, R, M, cell, rotations = load_case("cu_fcc_symtmap_shift")
    (tmp_path / "bz").mkdir()
    shutil.copy(os.path.join(d, "cub.inp"), tmp_path / "bz" / "cub.inp")
    shutil.copy(os.path.join(d, "symcof"), tmp_path / "symcof")
    answers = "\n" + "\n".join(" ".join(map(str, v)) for v in (nk, num, den)) + "\ny\ny\ny\n"
    subprocess.run([_cub_binary()], input=answers, text=True, cwd=tmp_path / "bz",
                   capture_output=True, check=True)
    mesh = cub_mesh(cell, rotations, nk, num, den, map_matrix=M, cub_R=R)
    write_spts(str(tmp_path / "spts"), mesh.kpoints, mesh.weights, grid=nk,
               shift_num=num, shift_den=den)
    write_tetra(str(tmp_path / "tetra"), mesh)
    kfile = glob.glob(str(tmp_path / "bz" / "cub.k.*"))[0]
    tfile = glob.glob(str(tmp_path / "bz" / "cub.t.*"))[0]
    assert (tmp_path / "spts").read_text() == open(kfile).read()
    assert (tmp_path / "tetra").read_text() == open(tfile).read()


# --------------------------------------------------------------------------
# pyrspthon kpts grid
# --------------------------------------------------------------------------


def _calc_dir(tmp_path, name):
    d = os.path.join(FIXTURES, name)
    (tmp_path / "sym").mkdir()
    (tmp_path / "bz").mkdir()
    shutil.copy(os.path.join(d, "symt.inp"), tmp_path / "sym" / "symt.inp")
    shutil.copy(os.path.join(d, "symcof"), tmp_path / "symcof")
    shutil.copy(os.path.join(d, "cub.inp"), tmp_path / "bz" / "cub.inp")
    return d


def _kpts(args, cwd):
    env = dict(os.environ, PYTHONPATH=SRC)
    return subprocess.run([sys.executable, "-m", "pyRSPthon", "kpts", "grid", *args],
                          cwd=cwd, env=env, capture_output=True, text=True)


def test_kpts_grid_writes_cubs_spts_and_tetra(tmp_path):
    d = _calc_dir(tmp_path, "cu_fcc_symtmap_shift")
    result = _kpts(["-n", "8", "8", "8", "--shift", "1", "1", "1", "--shift-den", "2", "2", "2",
                    "--cub-map"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "spts").read_text() == open(os.path.join(d, "spts")).read()
    assert (tmp_path / "tetra").read_text() == open(os.path.join(d, "tetra")).read()
    assert "tetrahedra" in result.stdout
    assert not glob.glob(str(tmp_path / "*.pyrspthon-tmp"))


def test_kpts_grid_no_tetra_and_unreduced(tmp_path):
    _calc_dir(tmp_path, "nio_afm_identity")
    result = _kpts(["-n", "2", "2", "2", "--no-tetra"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "spts").exists() and not (tmp_path / "tetra").exists()
    result = _kpts(["-n", "2", "2", "2", "--unreduced"], tmp_path)
    assert result.returncode == 0, result.stderr
    _, w, _, _ = read_spts(str(tmp_path / "spts"))
    assert len(w) == 8 and set(w) == {1}
    assert read_tetra_header(str(tmp_path / "tetra"))[3] == 48
    # a later --no-tetra leaves a stale tetra: say so
    result = _kpts(["-n", "3", "3", "3", "--no-tetra"], tmp_path)
    assert "does not match" in result.stderr
