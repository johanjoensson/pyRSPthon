import os
import numpy as np
import pytest

from pyRSPthon.read import read_harmonic_file, read_symcof_types, read_e_entropy
from pyRSPthon.read.data import read_data
from pyRSPthon.write import (
    write_deltatau,
    set_prnt_flag,
    write_length_scale,
    write_strain_matrix,
    reset_pot_iteration,
)
from pyRSPthon.write.fortran import fortran_float

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def test_read_symcof_types_nio():
    types = read_symcof_types(os.path.join(FIX, "symcof_nio_afm"))
    assert [len(t.sites) for t in types] == [1, 1, 2]
    assert [len(t.harmonics) for t in types] == [16, 16, 28]
    l, comps = types[2].harmonics[1]
    assert l == 1 and [m for m, _ in comps] == [-1, 1]
    assert comps[0][1] == pytest.approx(complex(-0.707106781186547, 0))


def test_fixture_deltatau_roundtrip(tmp_path):
    ref = read_harmonic_file(os.path.join(FIX, "deltatau_nio_afm"))
    assert [len(v) for v in ref] == [0, 0, 2]
    out = tmp_path / "deltatau"
    write_deltatau([np.array([]), np.array([]), np.array([0.01, -0.02])], out)
    got = read_harmonic_file(out)
    assert got[2] == pytest.approx([0.01, -0.02])


def test_write_deltatau_zero_layout(tmp_path):
    out = tmp_path / "deltatau"
    write_deltatau([[], [0.0, 0.0]], out)
    assert out.read_text() == " (i6)\n     0\n (i6)\n     2\n (f18.0)\n 0.\n 0.\n"


def test_write_deltatau_refuses_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_deltatau([[], [0.0]], tmp_path / "d", expected=[0, 2])


def test_read_forces_style_file(tmp_path):
    f = tmp_path / "forces"
    f.write_text(" (i6)\n     0// (harms for type     1)\n (i6)\n"
                 "     2// (harms for type     2)\n (3f18.0)\n .5000  -1.25E-3\n")
    got = read_harmonic_file(f)
    assert len(got[0]) == 0 and got[1] == pytest.approx([0.5, -1.25e-3])


def test_fortran_float_fits():
    for v in [0.5, -0.5, 1.0, 7.8999286198, 123456.789, 1e-7, -3.2e-9, 0.123456789012345678]:
        for w in (11, 17):
            text = fortran_float(v, w)
            assert len(text) <= w
            assert float(text) == pytest.approx(v, rel=10 ** -(w - 8))


def test_set_prnt_flag_changes_one_char(tmp_path):
    data = tmp_path / "data"
    flags = "f" * 72
    data.write_text(f"    .    1\n{flags}\n rest of file\n")
    set_prnt_flag(17, True, data)
    text = data.read_text().split("\n")
    assert text[1] == "f" * 16 + "t" + "f" * 55
    assert text[2] == " rest of file"
    set_prnt_flag(17, False, data)
    assert data.read_text().split("\n")[1] == flags


def test_write_length_scale_and_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_length_scale(7.8999286198)
    assert open("length_scale").read() == " (f12.0)\n 7.899928620 length scale\n"
    data = read_data(os.path.join(FIX, "data_nio"))
    assert data.length_scale == pytest.approx(7.8999286198)
    assert data.prnt_flag(1) is False


def test_write_strain_matrix(tmp_path):
    f = tmp_path / "strain_matrix"
    write_strain_matrix(np.diag([1.01, 1.01, 0.98]), f)
    rows = f.read_text().split("\n")[2:5]
    assert [float(x) for x in rows[2].split()] == pytest.approx([0, 0, 0.98])


def test_reset_pot_iteration(tmp_path):
    pot = tmp_path / "pot"
    pot.write_text(" (2i6)\n    25     2\n (i6)\n  543 x\n")
    reset_pot_iteration(pot)
    assert pot.read_text() == " (2i6)\n     0     2\n (i6)\n  543 x\n"


def test_read_e_entropy(tmp_path):
    f = tmp_path / "e_entropy"
    f.write_text(" Entropy correction:\n 300.: T(K)\n .01: S/k\n -10.5: E(0) (Ry)\n"
                 " -10.4: E(T) (Ry)\n -10.6: F(T) (Ry)\n")
    e = read_e_entropy(f)
    assert (e.e0, e.et, e.ft) == (-10.5, -10.4, -10.6)
    assert read_e_entropy(f, newer_than=e.mtime + 10) is None
    assert read_e_entropy(tmp_path / "missing") is None


def test_read_mt_radii_and_fix(tmp_path):
    import shutil

    from pyRSPthon.read import read_mt_radii
    from pyRSPthon.write import fix_mt_radii

    out = tmp_path / "out"
    out.write_text(
        " Muffin tin energies\n\n   type         smt   nmt         sws   nws\n"
        "      1   2.0979459   509   2.0979459   509\n   spin  Q\n"
        "   type         smt   nmt         sws   nws\n      2   2.0123456   509   2.0   509\n"
    )
    assert read_mt_radii(str(out)) == [2.0979459, 2.0123456]
    data = tmp_path / "data"
    shutil.copy(os.path.join(os.path.dirname(__file__), "fixtures", "data_si_vr"), data)
    n = fix_mt_radii([2.0979459, 2.0123456], fnames=(str(data),))
    assert n == 4  # two tables, two rows each ('a' row of type 2 changes value too)
    text = data.read_text()
    rows = [l for l in text.split("\n") if l.startswith("   509")]
    assert all(l[35] == "a" for l in rows) and ".0979459" in rows[0]
    assert os.path.exists(str(data) + ".orig")
    assert fix_mt_radii([2.0979459, 2.0123456], fnames=(str(data),)) == 0  # idempotent
    assert read_data(str(data)).length_scale  # file still parses


def test_ensure_strain_include(tmp_path):
    from pyRSPthon.write.data import ensure_strain_include

    p = tmp_path / "dataForm"
    p.write_text(" (3f6.0)\n .0 1. 1.\n (/ (3f18.0))\n R transpose\n a\n b\n c\n next\n")
    assert ensure_strain_include(str(p)) is True
    lines = p.read_text().split("\n")
    assert lines[7] == "#include \"strain_matrix\"" and lines[8].strip() == "next"
    assert ensure_strain_include(str(p)) is False


def test_fix_mt_radii_table_count_mismatch(tmp_path):
    import shutil

    from pyRSPthon.write import fix_mt_radii

    data = tmp_path / "data"
    shutil.copy(os.path.join(os.path.dirname(__file__), "fixtures", "data_si_vr"), data)
    with pytest.raises(ValueError):
        fix_mt_radii([2.0, 2.0, 2.0], fnames=(str(data),))
