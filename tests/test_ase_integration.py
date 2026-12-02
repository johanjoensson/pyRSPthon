"""ASE integration of the relaxation: RSPtConstraint, ASE constraint input,
the ASE optimiser path of relax(), finite-difference forces and outputs."""

import logging
import os
import stat

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io import read
from ase.optimize import BFGS
from ase.units import Bohr, Ry

from pyRSPthon.ase.atoms import write_symt
from pyRSPthon.ase.calculator import RSPt
from pyRSPthon.ase.constraint import RSPtConstraint
from pyRSPthon.read import read_symcof, read_symcof_types
from pyRSPthon.relax.constraints import build_constraints
from pyRSPthon.relax.engine import RSPtEngine
from pyRSPthon.relax.harmonics import DisplacementBasis
from pyRSPthon.relax.relax import relax
from pyRSPthon.relax.strain import CellParameters

from test_relax_constraints import r3m_cell
from test_relax_relax import calc, kw  # noqa: F401  (fixture)


def write_reference(calc_dir):  # noqa: F811
    """sym/symt.inp in the cartesian frame of the Si R3m symcof."""
    types = read_symcof_types("symcof")
    taus = np.array([s.tau for t in types for s in t.sites]) * 10.0 * Bohr
    atoms = Atoms("Si2", positions=taus, cell=r3m_cell(read_symcof("symcof").rotations),
                  pbc=True)
    os.makedirs(calc_dir / "sym", exist_ok=True)
    write_symt(atoms, prefix=str(calc_dir / "sym"))
    return atoms


def make_calc(calc_dir, **kwargs):  # noqa: F811
    reference = write_reference(calc_dir)
    k = kw(calc_dir)
    k.pop("directory")
    return reference, RSPt(calc_dir, reference=reference, **k, **kwargs)


# -- RSPtConstraint --------------------------------------------------------------
def toy_constraint(Q=None, Pc=None, rotations=None):
    # two sites, three coefficients per site (free cartesian moves)
    basis = DisplacementBasis(np.eye(6), [3, 3], [0, 1])
    rotations = [np.eye(3)] if rotations is None else rotations
    cellp = CellParameters(10.0, rotations)
    ref = Atoms("H2", positions=[[0, 0, 0], [2, 2, 2]], cell=np.eye(3) * 8.0, pbc=True)
    return RSPtConstraint(ref, [0, 1], basis, cellp, Q=Q, Pc=Pc), basis, cellp, ref


def test_constraint_projects_into_allowed_space():
    basis = DisplacementBasis(np.eye(6), [3, 3], [0, 1])
    cellp = CellParameters(10.0, [np.eye(3)])
    cons = build_constraints(basis, cellp, ["type:1", "type:2:z"])
    con, basis, cellp, ref = toy_constraint(Q=cons.Q)
    atoms = ref.copy()
    atoms.set_constraint(con)
    rng = np.random.default_rng(1)
    new = ref.positions + rng.normal(scale=0.1, size=(2, 3))
    atoms.set_positions(new)
    # site 1 fixed, site 2 only moves in x, y
    assert atoms.positions[0] == pytest.approx(ref.positions[0])
    assert atoms.positions[1][2] == pytest.approx(ref.positions[1][2])
    assert atoms.positions[1][:2] == pytest.approx(new[1][:2])
    f = rng.normal(size=(2, 3))
    con.adjust_forces(atoms, f)
    assert f[0] == pytest.approx(0.0) and f[1][2] == pytest.approx(0.0)
    assert con.get_removed_dof(atoms) == 4


def test_constraint_keeps_cubic_cell_cubic():
    cubic = read_symcof(os.path.join(os.path.dirname(__file__), "fixtures", "symcof_fcc"))
    con, _, cellp, ref = toy_constraint(rotations=cubic.rotations)
    assert cellp.nshape == 0
    atoms = ref.copy()
    atoms.set_constraint(con)
    atoms.set_cell(np.diag([8.4, 8.0, 8.0]), scale_atoms=False)
    lengths = atoms.cell.lengths()
    assert lengths == pytest.approx(np.full(3, lengths[0]))
    assert atoms.get_volume() == pytest.approx(8.4 * 64, rel=1e-6)  # volume kept
    stress = np.array([1.0, 2.0, 3.0, 0.5, 0.0, 0.0])
    con.adjust_stress(atoms, stress)
    assert stress == pytest.approx([2, 2, 2, 0, 0, 0])  # isotropic part only


def test_constraint_is_skipped_by_trajectories(tmp_path):
    from ase.io.trajectory import Trajectory

    con, *_, ref = toy_constraint()
    atoms = ref.copy()
    atoms.set_constraint(con)
    with Trajectory(tmp_path / "t.traj", "w") as traj:
        traj.write(atoms)
    back = read(tmp_path / "t.traj")
    assert back.constraints == [] and len(back) == 2
    assert isinstance(atoms.copy().constraints[0], RSPtConstraint)


# -- ASE constraint objects as input --------------------------------------------
def test_ase_constraints_match_string_specs():
    basis = DisplacementBasis(np.eye(6), [3, 3], [0, 1])
    cellp = CellParameters(10.0, [np.eye(3)])
    sites = np.array([0, 1])
    ref_cell = np.array([[4.0, 0, 0], [1.0, 4.0, 0], [0, 0, 5.0]])
    pairs = [
        (["2"], [FixAtoms(indices=[1])]),
        (["1:z"], [FixCartesian(0, mask=(False, False, True))]),
        (["2:a", "1:xy"], [FixScaled(1, mask=(True, False, False)),
                           FixCartesian([0], mask=(True, True, False))]),
    ]
    for specs, objects in pairs:
        a = build_constraints(basis, cellp, specs, sites=sites, ref_cell=ref_cell)
        b = build_constraints(basis, cellp, sites=sites, ref_cell=ref_cell,
                              ase_constraints=objects)
        assert a.nfree == b.nfree
        assert a.Q @ a.Q.T == pytest.approx(b.Q @ b.Q.T)  # same subspace
    with pytest.raises(TypeError, match="Unsupported constraint"):
        build_constraints(basis, cellp, ase_constraints=[object()])


# -- calculator ----------------------------------------------------------------
def test_calculator_does_not_run_stick_at_reference(calc):  # noqa: F811
    stick = calc / "stick"
    stick.write_text("#!/bin/bash\necho run >> stick.log\ncat dataForm\n")
    stick.chmod(stick.stat().st_mode | stat.S_IEXEC)
    reference, rspt = make_calc(calc)
    atoms = reference.copy()
    atoms.calc = rspt
    atoms.get_potential_energy()
    assert not (calc / "stick.log").exists()
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)  # allowed volume change
    atoms.get_potential_energy()
    assert (calc / "stick.log").exists()


def test_fd_forces_agree_with_rspt_forces(calc):  # noqa: F811
    reference, on = make_calc(calc, forces="on")
    atoms = reference.copy()
    atoms.positions += on.basis.to_cartesian([0.5, 0.0]) * Bohr
    atoms.calc = on
    f_on = atoms.get_forces()
    _, fd = make_calc(calc, forces="fd", fd_delta=1e-3)
    atoms = atoms.copy()
    atoms.calc = fd
    assert atoms.get_forces() == pytest.approx(f_on, rel=1e-4, abs=1e-8)


def test_fd_forces_scale_with_the_cell(calc):  # noqa: F811
    # at a changed volume the forces must still be -dE/du (cartesian)
    reference, fd = make_calc(calc, forces="fd", fd_delta=1e-4)
    atoms = reference.copy()
    atoms.set_cell(atoms.cell * 1.03, scale_atoms=True)
    direction = fd.basis.to_cartesian([1.0, 0.0])
    direction /= np.linalg.norm(direction)
    atoms.positions += 0.05 * direction
    atoms.calc = fd
    f = atoms.get_forces()
    h = 1e-3
    energies = []
    for sgn in (1, -1):
        a2 = atoms.copy()
        a2.positions += sgn * h * direction
        a2.calc = fd
        energies.append(a2.get_potential_energy())
    slope = (energies[0] - energies[1]) / (2 * h)
    assert -np.sum(f * direction) == pytest.approx(slope, rel=1e-3)


def test_plain_ase_bfgs_with_constraint(calc):  # noqa: F811
    reference, rspt = make_calc(calc, forces="on")
    atoms = reference.copy()
    atoms.set_constraint(rspt.constraint(atoms))
    atoms.calc = rspt
    assert BFGS(atoms, logfile=None).run(fmax=1e-5 * Ry / Bohr, steps=60)
    x, _, _ = rspt._parameters(atoms)
    assert x[0] - x[1] == pytest.approx(0.3, abs=1e-3)


# -- relax() with the ASE optimisers --------------------------------------------
@pytest.mark.parametrize("method", ["ase-bfgs", "ase-fire"])
def test_ase_methods_reach_the_trust_bfgs_minimum(calc, method):  # noqa: F811
    write_reference(calc)
    trust = relax(forces="on", fmax=1e-5, method="trust-bfgs", **kw(calc))
    ase_res = relax(forces="on", fmax=1e-5, method=method, max_steps=200, **kw(calc))
    assert ase_res["converged"]
    assert ase_res["x"][0] - ase_res["x"][1] == pytest.approx(
        trust["x"][0] - trust["x"][1], abs=1e-3)


def test_auto_uses_ase_bfgs_and_trajectory_has_forces(calc):  # noqa: F811
    write_reference(calc)
    res = relax(forces="on", fmax=1e-5, **kw(calc))
    assert res["converged"]
    assert "BFGS" in (calc / "relax" / "ase.log").read_text()
    assert len(read(calc / "relax" / "ase.traj", ":")) >= 2
    frames = read(calc / "relax" / "trajectory.extxyz", index=":")
    with_forces = [f for f in frames if "forces" in f.calc.results]
    assert with_forces and "energy_Ry" in frames[0].info
    assert frames[0].get_potential_energy() == pytest.approx(frames[0].info["energy_Ry"] * Ry)


def test_auto_nested_cell_with_ase(calc):  # noqa: F811
    write_reference(calc)
    res = relax(cell=True, forces="on", fmax=1e-5, cell_box=0.05, max_cell_steps=12, **kw(calc))
    assert 10.0 * np.exp(res["v"] / 3) == pytest.approx(10.5, abs=5e-3)
    assert res["x"][0] - res["x"][1] == pytest.approx(0.3, abs=1e-3)
    assert (calc / "relax" / "ase.log").exists()


def test_auto_without_reference_falls_back(calc):  # noqa: F811
    res = relax(forces="on", fmax=1e-5, **kw(calc))
    assert res["converged"]
    assert not (calc / "relax" / "ase.log").exists()
    with pytest.raises(ValueError, match="needs the reference structure"):
        relax(forces="on", method="ase-bfgs", **kw(calc))


def test_ase_restart_replays_the_cache(calc):  # noqa: F811
    write_reference(calc)
    relax(forces="on", fmax=1e-5, **kw(calc))
    os.remove(calc / "deltatau")  # replay the whole run from the start
    second = relax(forces="on", fmax=1e-5, **kw(calc))
    assert second["converged"] and second["nruns"] == 0


def test_failed_scf_stops_ase_at_last_good_geometry(calc, monkeypatch, caplog):  # noqa: F811
    write_reference(calc)
    real = RSPtEngine._evaluate
    count = {"n": 0}

    def flaky(self, *args, **kwargs):
        count["n"] += 1
        if count["n"] > 2:
            raise RuntimeError("SCF exploded")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(RSPtEngine, "_evaluate", flaky)
    with caplog.at_level(logging.WARNING, logger="pyRSPthon.relax"):
        res = relax(forces="on", fmax=1e-5, **kw(calc))
    assert not res["converged"]
    assert "trust-bfgs" in caplog.text
    assert res["nruns"] == 2  # the third SCF failed


def test_failed_inner_relaxation_is_not_cell_data(calc, monkeypatch):  # noqa: F811
    # an SCF failing in the middle of an inner ASE relaxation must make that
    # cell point a failed sample, not feed an unrelaxed energy into the fit
    write_reference(calc)
    real = RSPtEngine._evaluate
    per_cell = {}
    failed_cells = []

    def flaky(self, x, v, a, need_forces):
        # second SCF of the inner relaxation at the first two new cell points
        key = round(float(v), 10)
        per_cell[key] = per_cell.get(key, 0) + 1
        if key != 0.0 and per_cell[key] == 2 and len(failed_cells) < 2:
            failed_cells.append(key)
            raise RuntimeError("SCF exploded")
        return real(self, x, v, a, need_forces)

    monkeypatch.setattr(RSPtEngine, "_evaluate", flaky)
    import pyRSPthon.relax.relax as rr

    seen = []
    search = rr.quadratic_cell_search

    def spy(energy, *args, **kwargs):
        def wrapped(w):
            e = energy(w)
            seen.append(e)
            return e
        return search(wrapped, *args, **kwargs)

    monkeypatch.setattr(rr, "quadratic_cell_search", spy)
    res = relax(cell=True, forces="on", fmax=1e-5, cell_box=0.05, max_cell_steps=12, **kw(calc))
    assert 10.0 * np.exp(res["v"] / 3) == pytest.approx(10.5, abs=5e-3)
    assert res["x"][0] - res["x"][1] == pytest.approx(0.3, abs=1e-3)
    assert len(failed_cells) == 2
    assert seen.count(None) == 2  # the failed cell points were skipped, not fitted


def test_fd_forces_only_along_free_directions(calc):  # noqa: F811
    reference, fd = make_calc(calc, forces="fd")
    atoms = reference.copy()
    atoms.set_constraint(fd.constraint(atoms, fix_atoms=["type:1"]))
    atoms.calc = fd
    before = fd.engine.nruns
    atoms.get_forces()
    assert fd.engine.nruns - before == 3  # centre + 2 for the single free coefficient


# -- relax() with ASE constraint objects ----------------------------------------
@pytest.mark.parametrize("method", ["auto", "trust-bfgs"])
def test_relax_with_ase_fixatoms_matches_string_spec(calc, method):  # noqa: F811
    write_reference(calc)
    res = relax(forces="on", fmax=1e-5, method=method,
                ase_constraints=FixAtoms(indices=[1]), **kw(calc))
    assert res["converged"] and res["nfree_positions"] == 1
    assert res["x"][1] == pytest.approx(0.0, abs=1e-12)
    assert res["x"][0] == pytest.approx(0.3, abs=1e-3)


def test_relax_combines_ase_and_string_constraints(calc):  # noqa: F811
    write_reference(calc)
    # atom 1 (string, 1-based) and atom 2 (ASE, 0-based): everything fixed
    with pytest.raises(RuntimeError, match="all sites are fixed"):
        relax(forces="on", fix_atoms=["1"], ase_constraints=[FixAtoms([1])], **kw(calc))


def test_relax_ase_constraints_need_reference(calc):  # noqa: F811
    with pytest.raises(ValueError, match="symt.inp"):
        relax(forces="on", ase_constraints=[FixAtoms([1])], **kw(calc))
    with pytest.raises(TypeError, match="Unsupported constraint"):
        relax(forces="on", ase_constraints=[object()], **kw(calc))
