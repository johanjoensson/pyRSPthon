"""
`pyrspthon config init STRUCTURE`: a pyrspthon.toml pre-filled from a
structure file, and the structure loading it shares with `pyrspthon init`.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pyRSPthon.cli import config_cmd
from pyRSPthon.config import load_config
from pyRSPthon.setup import load_structure
from pyRSPthon.setup.defaults import band_path, kmesh, suggest_settings

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
CIFS = os.path.join(FIXTURES, "cif")


def pyrspthon(*args, cwd=None):
    env = dict(os.environ)
    src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = os.pathsep.join(
        [src] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    return subprocess.run(
        [sys.executable, "-m", "pyRSPthon", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )


def cif(name):
    return os.path.join(CIFS, f"{name}.cif")


# --------------------------------------------------------------------------
# Structure loading
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, conventional, primitive, lattice",
    [("Cu", 4, 1, "FCC"), ("Si", 8, 2, "FCC"), ("NaCl", 8, 2, "FCC"), ("Fe", 2, 1, "BCC"), ("Mg", 2, 2, "HEX")],
)
def test_reduce(name, conventional, primitive, lattice):
    pytest.importorskip("spglib")
    assert len(load_structure(cif(name))) == conventional
    atoms = load_structure(cif(name), reduce=True)
    assert len(atoms) == primitive
    assert atoms.cell.get_bravais_lattice().name == lattice
    scaled = atoms.get_scaled_positions(wrap=False)
    assert np.all(scaled >= 0) and np.all(scaled < 1)
    assert np.isclose(atoms.get_volume() * conventional / primitive, load_structure(cif(name)).get_volume())


def test_disordered_sites_are_refused():
    with pytest.raises(ValueError, match="disordered"):
        load_structure(cif("CuAu_disordered"))


def test_reduce_without_spglib_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "spglib", None)
    with pytest.raises(RuntimeError, match="spglib.*without --reduce"):
        load_structure(cif("Cu"), reduce=True)


# --------------------------------------------------------------------------
# Derived settings
# --------------------------------------------------------------------------


def test_kmesh_follows_the_spacing():
    cell = np.diag([4.0, 4.0, 8.0])  # |b| = 0.25, 0.25, 0.125 1/Å
    assert kmesh(cell, 0.025) == [10, 10, 5]
    assert kmesh(cell, 1.0) == [1, 1, 1]
    with pytest.raises(ValueError):
        kmesh(cell, 0.0)


def test_band_path_is_one_comma_separated_segment():
    from ase.build import bulk

    from pyRSPthon.kpts.path import resolve_path

    path, lattice, full = band_path(bulk("Cu", "fcc", 3.6).cell[:])
    assert lattice == "FCC" and full == "GXWKGLUWLK,UX"
    assert path == "G,X,W,K,G,L,U,W,L,K"
    labels, _ = resolve_path(bulk("Cu", "fcc", 3.6).cell[:], path)
    assert labels[0] == "G" and len(labels) == 10


def test_suggestions_for_magnetic_and_heavy_elements():
    from ase.build import bulk

    fe = bulk("Fe", "bcc", 2.87)
    fe.set_initial_magnetic_moments([0.0])  # as read from a CIF: no moments
    values, notes, hints = suggest_settings(fe, "Fe.cif")
    assert hints[("structure", "moments")] == {"Fe": 2.2}
    assert hints[("structure", "spinpol")] is True
    assert ("structure", "fullrel") not in hints
    # moments carried by the structure (ASE's bulk sets them): spin
    # polarized, and no per-element suggestion that would override them
    values, notes, hints = suggest_settings(bulk("Fe", "bcc", 2.87), "Fe.xyz")
    assert values[("structure", "spinpol")] is True
    assert ("structure", "moments") not in hints
    values, notes, hints = suggest_settings(bulk("Pt", "fcc", 3.9), "sub/Pt.cif", toml_dir="sub")
    assert values[("structure", "structure")] == "Pt.cif"
    assert ("structure", "fullrel") in hints and ("structure", "moments") not in hints


# --------------------------------------------------------------------------
# The template renderer
# --------------------------------------------------------------------------


def test_render_without_values_is_the_template():
    assert config_cmd.render_template() == config_cmd.TEMPLATE


def test_render_fills_comments_and_appends():
    text = config_cmd.render_template(
        values={("scf", "max_iter"): 10, ("kpoints.grid", "nk"): [4, 4, 4], ("structure", "symprec"): 1e-3},
        hints={("structure", "spinpol"): True},
        notes={("kpoints.grid", "nk"): "note"},
        header=["hello"],
    )
    assert text.startswith("# hello\n")
    assert "\nmax_iter = 10\n" in text
    assert "\nnk = [4, 4, 4]                  # note\n" in text
    assert "\n# spinpol = true\n" in text
    assert "\nsymprec = 0.001\n" in text
    cfg = __import__("tomllib").loads(text) if sys.version_info >= (3, 11) else None
    if cfg is not None:
        assert cfg["structure"]["symprec"] == 1e-3 and "spinpol" not in cfg["structure"]
    with pytest.raises(ValueError, match="no section"):
        config_cmd.render_template(values={("nosuch", "key"): 1})


def test_render_replaces_the_basis_example():
    text = config_cmd.render_template(basis="[basis]\ntails = [0.3]\n")
    assert "\n[basis]\ntails = [0.3]\n" in text
    assert "# [basis.types.Ni]" not in text


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------


def test_config_init_round_trip(tmp_path):
    pytest.importorskip("spglib")
    shutil.copy(cif("Cu"), tmp_path / "Cu.cif")
    result = pyrspthon("config", "init", "Cu.cif", "--reduce", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "from 4 to 1 atoms" in result.stdout
    path = tmp_path / "pyrspthon.toml"
    cfg = load_config(path)
    assert cfg["structure"] == {"structure": "Cu.cif", "reduce": True, "make_all": True,
                                "smearing": "tetrahedron"}
    assert cfg["kpoints"]["grid"]["nk"] == [16, 16, 16]
    assert cfg["kpoints"]["path"]["path"] == "G,X,W,K,G,L,U,W,L,K"
    assert all(err is None for _, _, err in config_cmd.check(cfg, str(path)))

    # No overwriting without --force.
    assert pyrspthon("config", "init", "Cu.cif", "--reduce", cwd=tmp_path).returncode == 1
    assert pyrspthon("config", "init", "Cu.cif", "--reduce", "--force", cwd=tmp_path).returncode == 0

    # A bare `pyrspthon init` writes the cell the settings were made for
    # (make_all off: no RSPt binaries here).
    path.write_text(path.read_text().replace("make_all = true", "make_all = false"))
    result = pyrspthon("init", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    from pyRSPthon.ase import read_symt

    atoms = read_symt(str(tmp_path / "sym" / "symt.inp"))
    assert len(atoms) == 1
    assert np.allclose(atoms.cell[:], load_structure(cif("Cu"), reduce=True).cell[:], atol=1e-8)
    result = pyrspthon("kpts", "path", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "G-X-W-K-G-L-U-W-L-K" in result.stdout


def test_config_init_uses_the_structure_as_given_by_default(tmp_path):
    result = pyrspthon("config", "init", cif("Fe"), "--kspacing", "0.05", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Reduced" not in result.stdout
    cfg = load_config(tmp_path / "pyrspthon.toml")
    assert "reduce" not in cfg["structure"]
    assert "Fe2, 2 atom(s)" in result.stdout
    assert cfg["structure"]["structure"] == os.path.relpath(cif("Fe"), tmp_path)
    assert cfg["kpoints"]["grid"]["nk"] == [7, 7, 7]
    text = (tmp_path / "pyrspthon.toml").read_text()
    assert "# moments = { Fe = 2.2 }" in text


def test_config_init_writes_the_bz_integration(tmp_path):
    """The tetrahedron method by default (kpts grid writes tetra)."""
    result = pyrspthon("config", "init", cif("Cu"), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    cfg = load_config(tmp_path / "pyrspthon.toml")
    assert cfg["structure"]["smearing"] == "tetrahedron"
    assert "smearing_width" not in cfg["structure"]
    assert "tetra" in result.stdout

    result = pyrspthon("config", "init", cif("Cu"), "--force", "--smearing-width", "5mRy",
                       cwd=tmp_path)
    assert result.returncode != 0 and "tetrahedron" in result.stderr

    result = pyrspthon("config", "init", cif("Cu"), "--force", "--smearing", "fermi", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    cfg = load_config(tmp_path / "pyrspthon.toml")
    assert cfg["structure"]["smearing"] == "fermi"
    assert cfg["structure"]["smearing_width"] == 0.0025
    assert not [err for _, _, err in config_cmd.check(cfg, str(tmp_path / "pyrspthon.toml")) if err]
    assert "atomdens" in result.stdout  # the next steps say what init builds

    result = pyrspthon("config", "init", cif("Cu"), "--force", "--smearing",
                       "methfessel-paxton", "--smearing-width", "5mRy", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    cfg = load_config(tmp_path / "pyrspthon.toml")["structure"]
    assert (cfg["smearing"], cfg["smearing_width"], cfg["mp_order"]) == (
        "methfessel-paxton", pytest.approx(0.005), 1)


def test_config_init_says_nothing_about_reducing_by_default(tmp_path):
    result = pyrspthon("config", "init", cif("Cu"), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "primitive" not in result.stdout.lower() and "reduc" not in result.stdout.lower()
    assert "Cu4, 4 atom(s)" in result.stdout


def test_init_uses_the_structure_as_given_by_default(tmp_path):
    result = pyrspthon("init", cif("Cu"), "-o", str(tmp_path))
    assert result.returncode == 0, result.stderr
    from pyRSPthon.ase import read_symt

    assert len(read_symt(str(tmp_path / "sym" / "symt.inp"))) == 4


def test_config_init_reports_bad_structures(tmp_path):
    result = pyrspthon("config", "init", cif("CuAu_disordered"), cwd=tmp_path)
    assert result.returncode == 1 and "disordered" in result.stderr
    assert not (tmp_path / "pyrspthon.toml").exists()


def test_with_basis_dumps_default_basis(tmp_path, monkeypatch):
    """--with-basis: symt/stick are faked by copying a known dataForm."""
    import pyRSPthon.setup as setup

    def fake_make_all(rundir, bin_dir=None, bz=None, atomdens=True):
        assert not atomdens  # the scratch run only needs dataForm
        shutil.copy(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe"), os.path.join(rundir, "dataForm"))

    monkeypatch.setattr(setup, "make_all", fake_make_all)
    from ase.build import bulk

    text = config_cmd.default_basis(bulk("Fe", "bcc", 2.87))
    assert "[basis]" in text and "[basis.types.Fe]" in text
    # symt's orbitals with pyrspthon's default (all-negative) tails
    assert "tails = [-0.3, -1.5, -2.3]" in text
    assert 'orbitals = ["4s", "4p", "3d", "3s", "3p"]' in text
    full = config_cmd.render_template(basis=text)
    cfg = __import__("tomllib").loads(full) if sys.version_info >= (3, 11) else None
    if cfg is not None:
        from pyRSPthon.basis import spec_from_config

        assert spec_from_config(cfg).types
