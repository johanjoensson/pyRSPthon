import os
import shutil
import stat

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Ry

from pyRSPthon.ase.calculator import RSPt, SymmetryError
from pyRSPthon.read import read_symcof_types

from test_relax_relax import FAKE, FIX


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(os.path.join(FIX, "symcof_si_r3m"), tmp_path / "symcof")
    form = f"hdr\n{'f' * 72}\nLABEL\n (f12.0)\n 10.0 length scale\n R transpose\n a\n b\n c\n"
    (tmp_path / "data").write_text(form)
    (tmp_path / "dataForm").write_text(form)
    (tmp_path / "pot").write_text("pot")
    (tmp_path / "eparm").write_text("e")
    for name, body in (("fake.py", FAKE), ("stick", "#!/bin/bash\ncat dataForm\n")):
        p = tmp_path / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    types = read_symcof_types("symcof")
    taus = np.array([s.tau for t in types for s in t.sites]) * 10.0 * Bohr
    atoms = Atoms("Si2", positions=taus, cell=np.eye(3) * 50.0, pbc=True)
    calc = RSPt(tmp_path, reference=atoms, rspt_binary=["./fake.py"],
                check_rspt=False, stick=str(tmp_path / "stick"))
    return atoms, calc


def test_energy_and_forces(setup):
    atoms, calc = setup
    basis = calc.basis
    # move atom 0 by x0 = 0.5 along its harmonic (x1 = 0): d = x0 - x1 - 0.3 = 0.2
    atoms = atoms.copy()
    atoms.positions += basis.to_cartesian([0.5, 0.0]) * Bohr
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx((30.12) * Ry)
    f = atoms.get_forces()
    # dE/dx0 = 4d = 0.8 Ry per coefficient; |B col| = 10 Bohr
    assert np.linalg.norm(f[0]) == pytest.approx(0.8 / 10 * Ry / Bohr, rel=1e-6)
    assert f[0] @ basis.to_cartesian([1.0, 0.0])[0] < 0
    assert f.sum(axis=0) == pytest.approx(np.zeros(3), abs=1e-8)


def test_symmetry_breaking_move_is_refused(setup):
    atoms, calc = setup
    atoms = atoms.copy()
    atoms.positions[0] += [0.3, 0.0, -0.2]
    atoms.calc = calc
    with pytest.raises(SymmetryError):
        atoms.get_potential_energy()


def test_forbidden_cell_change_is_refused(setup):
    atoms, calc = setup
    atoms = atoms.copy()
    atoms.set_cell(atoms.cell @ np.diag([1.1, 1.0, 1.0]), scale_atoms=True)
    atoms.calc = calc
    with pytest.raises(SymmetryError):
        atoms.get_potential_energy()
