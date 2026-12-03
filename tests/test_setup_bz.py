"""
Brillouin-zone integration block (dta/brillouin_zone_integration) and the
atomdens build that `pyrspthon init` does with make_all.
"""

import os
import stat
import subprocess
import sys

import pytest

from pyRSPthon.setup.bz import (
    DEFAULT_CUTOFF,
    DEFAULT_WIDTH,
    parse_width,
    read_bz_integration,
    write_bz_integration,
)
from pyRSPthon.setup.structure import build_atomdens

# symt's own block: tetrahedron method, cutoff 4
SYMT_BLOCK = """\
 (i6)
     1
 (/ 2f12.0, i6)
       W(Ry)        dE/W     .
      0.0025          4.     0
"""


def read_like_rspt(path):
    """kmetho, smwde, smwrec, nsmw with RSPt's formats (i6) and (/ 2f12.0, i6)."""
    lines = open(path).read().splitlines()
    assert lines[0].strip() == "(i6)" and lines[2].strip() == "(/ 2f12.0, i6)"
    kmetho = int(lines[1][:6])
    row = lines[4]
    return kmetho, float(row[0:12]), float(row[12:24]), int(row[24:30] or 0)


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0025, 0.0025),
        ("0.0025", 0.0025),
        ("2.5mRy", 0.0025),
        ("2.5 mRy", 0.0025),
        ("0.0340143", 0.0340143),
        ("0.0340143eV", 0.0340143 / 13.605693122994),
        ("400K", 400 / 157887.512),
    ],
)
def test_parse_width(value, expected):
    assert parse_width(value) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["-1", "0", "abc", "3 parsecs", "nan"])
def test_parse_width_rejects(bad):
    with pytest.raises(ValueError):
        parse_width(bad)


def test_fermi_replaces_symt_tetrahedra(tmp_path):
    path = tmp_path / "brillouin_zone_integration"
    path.write_text(SYMT_BLOCK)
    assert write_bz_integration(str(path), "fermi", "400K") == (
        0, pytest.approx(400 / 157887.512), DEFAULT_CUTOFF, 0)
    kmetho, width, cutoff, nsmw = read_like_rspt(path)
    assert kmetho == 0 and width == pytest.approx(400 / 157887.512, rel=1e-6)
    # symt's cutoff of 4 would cut the Fermi function at 4 kT
    assert cutoff == DEFAULT_CUTOFF and nsmw == 0
    assert read_bz_integration(str(path)) == (0, pytest.approx(width), cutoff, 0)


def test_gaussian_and_methfessel_paxton(tmp_path):
    path = tmp_path / "bz"
    write_bz_integration(str(path), "gaussian", 0.01)
    assert read_like_rspt(path) == (2, 0.01, DEFAULT_CUTOFF, 0)
    write_bz_integration(str(path), "methfessel-paxton")  # width kept
    assert read_like_rspt(path) == (2, 0.01, DEFAULT_CUTOFF, 1)
    write_bz_integration(str(path), "methfessel-paxton", mp_order=2)
    assert read_like_rspt(path)[3] == 2
    with pytest.raises(ValueError, match="order"):
        write_bz_integration(str(path), "fermi", mp_order=2)
    with pytest.raises(ValueError, match=">= 1"):
        write_bz_integration(str(path), "methfessel-paxton", mp_order=0)


def test_width_default_and_never_from_a_tetrahedron_block(tmp_path):
    path = tmp_path / "bz"
    write_bz_integration(str(path), "fermi")
    assert read_like_rspt(path)[:2] == (0, DEFAULT_WIDTH)
    # symt's own tetrahedron block: W = 0.035 is no kT
    path.write_text(" (i6)\n     1\n (/ 2f12.0, i6)\n       W(Ry)        dE/W     .\n"
                    "       0.035          4.     0\n")
    write_bz_integration(str(path), "fermi")
    assert read_like_rspt(path) == (0, DEFAULT_WIDTH, DEFAULT_CUTOFF, 0)
    write_bz_integration(str(path), "fermi", "5mRy")
    write_bz_integration(str(path), "tetrahedron")
    assert read_like_rspt(path)[0] == 1
    write_bz_integration(str(path), "gaussian")  # the 1 block's width again: not kept
    assert read_like_rspt(path)[:2] == (2, DEFAULT_WIDTH)


# --------------------------------------------------------------------------
# atomdens
# --------------------------------------------------------------------------


def _executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def fake_bin(tmp_path):
    """A bin dir with fake stick and atom programs."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _executable(bindir / "stick", "#!/bin/sh\ncat \"$1\"\n")
    _executable(bindir / "atom", "#!/bin/sh\necho density > atom.dens\n")
    return bindir


def _atom_dir(rundir, fail=False):
    atom = rundir / "atom"
    atom.mkdir(parents=True)
    (atom / "atomdens.form").write_text("form\n")
    (atom / "data_29.a").write_text("data\n")
    # failing: the shell creates ../atomdens for the redirect, then the
    # command fails (what a failing stick leaves behind)
    stick = "\tfalse >$(@)" if fail else "\tstick atomdens.form >$(@)"
    (atom / "Makefile").write_text(
        "../atomdens: atomdens.form element_29.a\n" + stick + "\n\n"
        "element_29.a: data_29.a\n"
        "\tcp data_29.a atom.data; $(RSPTHOME)/bin/atom; mv atom.dens $(@)\n"
    )


def test_build_atomdens_uses_the_atom_next_to_stick(tmp_path, fake_bin, monkeypatch):
    monkeypatch.delenv("RSPTHOME", raising=False)
    rundir = tmp_path / "calc"
    _atom_dir(rundir)
    build_atomdens(str(rundir), str(fake_bin / "stick"))
    assert (rundir / "atomdens").read_text() == "form\n"
    assert (rundir / "atom" / "element_29.a").read_text() == "density\n"


def test_failed_atomdens_build_leaves_no_empty_file(tmp_path, fake_bin, monkeypatch):
    monkeypatch.delenv("RSPTHOME", raising=False)
    rundir = tmp_path / "calc"
    _atom_dir(rundir, fail=True)
    with pytest.raises(RuntimeError, match="Building atomdens"):
        build_atomdens(str(rundir), str(fake_bin / "stick"))
    assert not (rundir / "atomdens").exists()


def test_atom_is_not_taken_from_path_alone(tmp_path, monkeypatch):
    """`atom` on the PATH may be another program: only RSPt's bin dirs count."""
    monkeypatch.delenv("RSPTHOME", raising=False)
    stick_only = tmp_path / "stickbin"
    stick_only.mkdir()
    _executable(stick_only / "stick", "#!/bin/sh\ncat \"$1\"\n")
    other = tmp_path / "other"
    other.mkdir()
    _executable(other / "atom", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", f"{other}{os.pathsep}{os.environ['PATH']}")
    rundir = tmp_path / "calc"
    _atom_dir(rundir)
    with pytest.raises(RuntimeError, match="Could not find RSPt's 'atom'"):
        build_atomdens(str(rundir), str(stick_only / "stick"))


# --------------------------------------------------------------------------
# pyrspthon init options
# --------------------------------------------------------------------------


def _init(args, cwd):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=src)
    return subprocess.run([sys.executable, "-m", "pyRSPthon", "init", *args], cwd=cwd,
                          env=env, capture_output=True, text=True)


def test_init_smearing_needs_make_all(tmp_path):
    cif = os.path.join(os.path.dirname(__file__), "fixtures", "cif", "Cu.cif")
    result = _init([cif, "--smearing", "fermi", "--smearing-width", "400K"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "smearing not applied without --make-all" in result.stderr
    assert not (tmp_path / "dta").exists()
    result = _init([cif, "--smearing-width", "400K", "--make-all"], tmp_path)
    assert result.returncode == 1 and "need --smearing" in result.stderr
    result = _init([cif, "--smearing", "fermi", "--smearing-width", "hot"], tmp_path)
    assert result.returncode == 2 and "smearing width" in result.stderr


def test_fourier_grid_keeps_the_rest_of_symts_line(tmp_path):
    from pyRSPthon.setup.structure import write_fourier_grid

    path = tmp_path / "fourier_grid"
    path.write_text(" (/ 3i6, 4x, 2i1, 2i6)\n   ft1   ft2   ft3    ..  diag     .\n"
                    "    32    32    32    00     2     0\n")
    write_fourier_grid(str(path), [40, 40, 48])
    line = path.read_text().splitlines()[2]
    # as RSPt reads it: (3i6, 4x, 2i1, 2i6)
    assert [int(line[6 * i:6 * i + 6]) for i in range(3)] == [40, 40, 48]
    assert line[18:] == "    00     2     0"
    with pytest.raises(ValueError, match="positive"):
        write_fourier_grid(str(path), [40, 0, 40])


# --------------------------------------------------------------------------
# Preflight before RSPt runs
# --------------------------------------------------------------------------

DATA_FE = os.path.join(os.path.dirname(__file__), "fixtures", "datafiles", "dataForm_bccFe")


def _calc(tmp_path, kmetho=None):
    import shutil

    shutil.copy(DATA_FE, tmp_path / "data")
    if kmetho is not None:
        text = (tmp_path / "data").read_text().splitlines()
        i = next(k for k, line in enumerate(text) if "W(Ry)" in line)
        text[i - 2] = f"{kmetho:6d}"
        (tmp_path / "data").write_text("\n".join(text) + "\n")
    return tmp_path


def test_preflight_reads_kmetho_from_data(tmp_path):
    from pyRSPthon.run.preflight import read_kmetho

    assert read_kmetho(DATA_FE) == 1  # symt's tetrahedron default
    assert read_kmetho(str(_calc(tmp_path, kmetho=0) / "data")) == 0
    assert read_kmetho(str(tmp_path / "missing")) is None


def test_preflight_catches_what_rspt_stops_on(tmp_path):
    from pyRSPthon.run.preflight import preflight

    calc = _calc(tmp_path)  # kmetho 1, no tetra, no pot, no atomdens
    problems = preflight(str(calc))
    assert any("tetra" in p for p in problems)
    assert any("starting density" in p and "missing" in p for p in problems)

    (calc / "tetra").write_text("x")
    (calc / "atomdens").write_text("")
    problems = preflight(str(calc))
    assert len(problems) == 1 and "atomdens is empty" in problems[0]

    (calc / "atomdens").write_text("density")
    (calc / "green.inp").write_text("")
    problems = preflight(str(calc))
    assert len(problems) == 1 and "kmetho = 1" in problems[0]

    _calc(tmp_path, kmetho=0)
    assert preflight(str(calc)) == []
    (calc / "atomdens").unlink()
    (calc / "pot").write_text("restart")
    assert preflight(str(calc)) == []


def test_run_stops_before_rspt_on_preflight_problems(tmp_path):
    """pyrspthon run refuses before starting RSPt; --no-verify skips it."""
    calc = _calc(tmp_path)
    script = calc / "fake_rspt.sh"
    script.write_text("#!/bin/sh\necho ran > ran.txt\n")
    script.chmod(0o755)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=src)
    cmd = [sys.executable, "-m", "pyRSPthon", "run", "./fake_rspt.sh", "--no-check-rspt"]
    result = subprocess.run(cmd, cwd=calc, env=env, capture_output=True, text=True)
    assert result.returncode == 1 and "tetra" in result.stderr
    assert not (calc / "ran.txt").exists()
    result = subprocess.run(cmd + ["--no-verify"], cwd=calc, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (calc / "ran.txt").exists()


def test_preflight_catches_a_stale_tetra(tmp_path):
    import numpy as np

    from pyRSPthon.kpts.cub import cub_mesh, write_tetra
    from pyRSPthon.kpts.spts import write_spts
    from pyRSPthon.run.preflight import preflight

    calc = _calc(tmp_path)  # kmetho 1
    (calc / "atomdens").write_text("density")
    cell = 2.87 * np.eye(3)
    for n in (4, 6):
        mesh = cub_mesh(cell, [np.eye(3), -np.eye(3)], (n, n, n))
        write_spts(str(calc / f"spts{n}"), mesh.kpoints, mesh.weights, grid=(n, n, n))
        write_tetra(str(calc / f"tetra{n}"), mesh)
    (calc / "spts").write_text((calc / "spts6").read_text())
    (calc / "tetra").write_text((calc / "tetra6").read_text())
    assert preflight(str(calc)) == []
    (calc / "tetra").write_text((calc / "tetra4").read_text())
    problems = preflight(str(calc))
    assert len(problems) == 1 and "6x6x6 grid, tetra 4x4x4" in problems[0]
    (calc / "spts").write_text((calc / "spts4").read_text())
    (calc / "tetra").write_text((calc / "tetra6").read_text())
    assert "tetra uses k-point" in preflight(str(calc))[0]
