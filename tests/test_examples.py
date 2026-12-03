"""
The example setups in examples/ stay valid: every pyrspthon.toml passes
`pyrspthon config show`'s checks, every green.inp parses without errors,
and the structure files give the setups their READMEs describe.
"""

import glob
import os

import pytest

from pyRSPthon.cli import config_cmd
from pyRSPthon.config import load_config
from pyRSPthon.read.greeninp import ERROR, WARNING, parse_green_inp

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
TOMLS = sorted(glob.glob(os.path.join(EXAMPLES, "*", "pyrspthon.toml")))
GREENS = sorted(glob.glob(os.path.join(EXAMPLES, "*", "green.inp")))


def _name(path):
    return os.path.basename(os.path.dirname(path))


def test_every_example_has_an_input_file():
    dirs = [d for d in glob.glob(os.path.join(EXAMPLES, "*")) if os.path.isdir(d)]
    assert len(dirs) >= 9
    assert {_name(t) for t in TOMLS} == {os.path.basename(d) for d in dirs}


@pytest.mark.parametrize("path", TOMLS, ids=_name)
def test_example_input_files_are_valid(path):
    cfg = load_config(path)
    errors = [(name, err) for name, _, err in config_cmd.check(cfg, path) if err]
    assert not errors
    structure = cfg.get("structure", {}).get("structure")
    if structure:
        assert os.path.exists(os.path.join(os.path.dirname(path), structure))


@pytest.mark.parametrize("path", GREENS, ids=_name)
def test_example_green_inp_files_parse_cleanly(path):
    _, findings = parse_green_inp(path)
    assert [f for f in findings if f.level in (ERROR, WARNING)] == []


def test_band_example_matches_kpts_path():
    """The spectrum block in the band example is what `kpts path` prints."""
    from ase.build import bulk

    from pyRSPthon.kpts.path import resolve_path

    green, _ = parse_green_inp(os.path.join(EXAMPLES, "09-bands-green", "green.inp"))
    cfg = load_config(os.path.join(EXAMPLES, "09-bands-green", "pyrspthon.toml"))
    path = cfg["kpoints"]["path"]
    labels, _ = resolve_path(bulk("Cu", "fcc", 3.615).cell[:], path["path"])
    assert green.spectrum.gp_labels == labels
    assert green.spectrum.gp_nkp == [path["points_per_segment"]] * (len(labels) - 1)


def test_afm_example_gives_up_and_dn(tmp_path):
    from pyRSPthon.ase import read_symt
    from pyRSPthon.setup import load_structure, prepare_atoms, write_input

    atoms = load_structure(os.path.join(EXAMPLES, "03-antiferromagnet-NiO", "NiO_afm.xyz"))
    prepare_atoms(atoms, spinpol=True, mtradii=3)
    write_input(atoms, str(tmp_path))
    text = (tmp_path / "sym" / "symt.inp").read_text()
    assert "28 l up" in text and "28 l dn" in text and "spinpol" in text
    assert len(read_symt(str(tmp_path / "sym" / "symt.inp"))) == 4


def test_existing_symt_example_is_readable():
    from pyRSPthon.ase import read_symt

    atoms = read_symt(os.path.join(EXAMPLES, "05-existing-symt-inp", "sym", "symt.inp"))
    assert atoms.get_chemical_formula() == "NiO"
    assert atoms.info["mtradii"] == 3
