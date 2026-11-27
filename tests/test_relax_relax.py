import os
import shutil
import stat
import textwrap

import numpy as np
import pytest

from pyRSPthon.relax.relax import relax

FIX = os.path.join(os.path.dirname(__file__), "fixtures")

# Fake RSPt for the Si [111] fixture (2 types, 1 coefficient each; the
# rigid translation x0 = x1 is a zero mode).  E depends on x0 - x1, on the
# length scale (minimum 10.5) and on strain_matrix[0][0] (minimum 0.98).
FAKE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import os
    lines = open("deltatau").read().split("\\n")
    x0, x1 = float(lines[3]), float(lines[7])
    L = float(open("length_scale").read().split("\\n")[1].split()[0]) if os.path.exists("length_scale") else 10.0
    s00 = float(open("strain_matrix").read().split("\\n")[2].split()[0]) if os.path.exists("strain_matrix") else 1.0
    d = x0 - x1 - 0.3
    e = 5 + 2 * d * d + 100 * (L - 10.5) ** 2 + 100 * (s00 - 0.98) ** 2
    flag = open("data").read().split("\\n")[1][16]
    if flag == "t":
        with open("forces", "w") as f:
            for g in (4 * d, -4 * d):
                f.write(" (i6)\\n     1\\n (f18.0)\\n %.12f\\n" % (-g / 10.0))
    open("out", "w").write("x\\nTIME: setene 0.1\\n")
    open("pot", "w").write("pot"); open("eparm", "w").write("e")
    open("convergence", "w").write(" 1e-12 1 %.12f 100.0 0.5\\n" % e)
    """
)


@pytest.fixture
def calc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(os.path.join(FIX, "symcof_si_r3m"), tmp_path / "symcof")
    flags = "f" * 72
    form = f"hdr\n{flags}\nLABEL\n (f12.0)\n 10.0 length scale\n R transpose\n a\n b\n c\n"
    (tmp_path / "data").write_text(form)
    (tmp_path / "dataForm").write_text(form)
    (tmp_path / "pot").write_text("pot")
    (tmp_path / "eparm").write_text("e")
    for name, body in (("fake.py", FAKE), ("stick", "#!/bin/bash\ncat dataForm\n")):
        p = tmp_path / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def kw(calc):
    return dict(
        directory=calc, rspt_binary=["./fake.py"], check_rspt=False,
        stick=str(calc / "stick"),
    )


@pytest.mark.parametrize("forces", ["on", "off"])
def test_internal_relaxation(calc, forces):
    res = relax(forces=forces, fmax=1e-5, **kw(calc))
    assert res["converged"]
    x = res["x"]
    assert x[0] - x[1] == pytest.approx(0.3, abs=1e-3)
    final = (calc / "deltatau").read_text().split("\n")
    assert float(final[3]) - float(final[7]) == pytest.approx(0.3, abs=1e-3)
    assert (calc / "relax.info").exists()


def test_forces_on_is_cheaper_than_fd(calc):
    on = relax(forces="on", fmax=1e-5, **kw(calc))
    shutil.rmtree(calc / "relax")
    os.remove(calc / "deltatau")
    off = relax(forces="off", fmax=1e-5, **kw(calc))
    assert on["nruns"] <= off["nruns"]


def test_restart_uses_cache(calc):
    relax(forces="on", fmax=1e-5, **kw(calc))
    second = relax(forces="on", fmax=1e-5, **kw(calc))
    assert second["nruns"] == 0 and second["converged"]


def test_cell_only(calc):
    res = relax(positions=False, cell=True, cell_box=0.05, max_cell_steps=12, **kw(calc))
    assert res["converged"]
    assert 10.0 * np.exp(res["v"] / 3) == pytest.approx(10.5, abs=5e-3)
    assert (calc / "strain_matrix").exists()


def test_nested(calc):
    res = relax(cell=True, forces="on", fmax=1e-5, cell_box=0.05,
                max_cell_steps=12, **kw(calc))
    assert 10.0 * np.exp(res["v"] / 3) == pytest.approx(10.5, abs=5e-3)
    assert res["x"][0] - res["x"][1] == pytest.approx(0.3, abs=1e-3)


def test_forces_refused_with_green(calc):
    (calc / "green.inp").write_text("")
    with pytest.raises(RuntimeError, match="Forces cannot be used"):
        relax(forces="on", **kw(calc))


def test_outputs_written(calc):
    from ase import Atoms
    from ase.io import read
    from ase.units import Bohr

    from pyRSPthon.ase.atoms import write_symt
    from pyRSPthon.read import read_symcof_types

    types = read_symcof_types("symcof")
    taus = np.array([s.tau for t in types for s in t.sites]) * 10.0 * Bohr
    atoms = Atoms("Si2", positions=taus, cell=np.eye(3) * 50.0, pbc=True)
    os.makedirs("sym", exist_ok=True)
    write_symt(atoms, prefix="sym")
    res = relax(forces="on", fmax=1e-5, **kw(calc))
    assert len(res["outputs"]) == 2
    frames = read(calc / "relax" / "trajectory.extxyz", index=":")
    assert len(frames) >= 2 and "energy_Ry" in frames[0].info
    assert (calc / "sym" / "symt.inp.relaxed").exists()
    # final frame has the relaxed relative displacement
    d = frames[-1].positions[1] - frames[0].positions[1]
    assert np.linalg.norm(d) > 0


STICK_LS = (
    "#!/usr/bin/env python3\n"
    "import os\n"
    "ls = open('length_scale').read().split('\\n')[1].split()[0] if os.path.exists('length_scale') else None\n"
    "for line in open('dataForm').read().split('\\n'):\n"
    "    print(' ' + ls + ' length scale' if (ls and 'length scale' in line) else line)\n"
)


def test_cell_restart_keeps_original_reference(calc):
    # stick propagates the length scale into data, as the real dataForm does
    (calc / "stick").write_text(STICK_LS)
    first = relax(positions=False, cell=True, cell_box=0.05, max_cell_steps=12, **kw(calc))
    assert first["converged"] and first["nruns"] > 0
    second = relax(positions=False, cell=True, cell_box=0.05, max_cell_steps=12, **kw(calc))
    # the data files now hold the relaxed cell, but v stays relative to the
    # original one and every point is replayed from the cache
    assert second["nruns"] == 0
    assert second["v"] == pytest.approx(first["v"], abs=1e-12)
    assert 10.0 * np.exp(second["v"] / 3) == pytest.approx(10.5, abs=5e-3)


def test_positions_run_resets_a_left_over_cell(calc):
    (calc / "stick").write_text(STICK_LS)
    relax(positions=False, cell=True, cell_box=0.05, max_cell_steps=12, **kw(calc))
    res = relax(forces="off", fmax=1e-5, **kw(calc))  # positions only
    assert res["converged"]
    # key (v=0) is evaluated at the reference cell again
    assert float((calc / "length_scale").read_text().split("\n")[1].split()[0]) == pytest.approx(10.0)


def test_nelder_mead_method(calc):
    res = relax(method="nelder-mead", fmax=1e-5, etol=1e-10, max_steps=40, **kw(calc))
    assert res["converged"]
    assert res["x"][0] - res["x"][1] == pytest.approx(0.3, abs=2e-3)
