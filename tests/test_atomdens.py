"""
Starting atomic configurations: symt's atom/ inputs, [atoms] and moments
(pyRSPthon.setup.atomdens, parse_moments).
"""

import os
import shutil
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

import pytest
from ase import Atoms

from pyRSPthon.setup import parse_moments
from pyRSPthon.setup.atomdens import (
    AtomConfigError,
    AtomInput,
    Start,
    apply_start,
    describe,
    parse_configuration,
    site_starts,
    spec_from_config,
    write_starts,
)

ATOM = os.path.join(os.path.dirname(__file__), "fixtures", "atom")


def read(name):
    with open(os.path.join(ATOM, name)) as f:
        return f.read()


@pytest.mark.parametrize("name", ["data_28.a", "data_8.a", "data_64.up"])
def test_parse_render_is_identity(name):
    text = read(name)
    assert AtomInput.parse(text).render() == text


def test_symt_ni_is_d9_s1():
    ni = AtomInput.parse(read("data_28.a"))
    assert ni.z == 28 and ni.electrons == 28
    assert describe(ni) == "[Ar] 4s=1 3d=9"


def test_gd_up_keeps_its_f_split():
    gd = AtomInput.parse(read("data_64.up"))
    assert gd.shells[(4, 3)].split == (7.0, 0.0) and gd.majority_spin == 1


def test_configuration_notation():
    shells = parse_configuration("[Ar] 3d=5,3 4s")
    assert shells[(3, 2)].occ == 8 and shells[(3, 2)].split == (5, 3)
    assert shells[(4, 0)].occ == 2 and shells[(3, 1)].occ == 6
    for bad, message in [("3d=11", "at most 10"), ("3d=3,5", "majority spin first"),
                         ("3d=6,1", "at most 5"), ("[Foo]", "noble-gas"), ("2d", "impossible"),
                         ("3x", "cannot read")]:
        with pytest.raises(AtomConfigError, match=message):
            parse_configuration(bad)


def test_configuration_replaces_named_shells():
    ni = AtomInput.parse(read("data_28.a"))
    apply_start(ni, Start(parse_configuration("3d=8 4s=2")), "Ni")
    assert describe(ni) == "[Ar] 4s=2 3d=8"
    text = ni.render()
    assert "     3     2          4.     0     r" in text
    assert "     3    -3          4.     0     r" in text
    assert text.splitlines()[2].split()[0] == "12"


def test_numeric_moment_splits_the_open_d_shell():
    ni = AtomInput.parse(read("data_28.a"))
    apply_start(ni, Start(parse_configuration("[Ar] 3d=8 4s=2"), moment=2.0, spin=-1), "Ni")
    assert ni.shells[(3, 2)].split == (5.0, 3.0)
    lines = ni.render().splitlines()
    assert "     3     2          5.    -1     s" in lines  # dn: majority on atom spin -1
    assert "     3     2          3.     1     s" in lines
    assert lines[2].split()[0] == "12"
    # a fractional moment
    ni = AtomInput.parse(read("data_28.a"))
    apply_start(ni, Start(moment=0.6, spin=1), "Ni")
    assert ni.shells[(3, 2)].split == (4.8, 4.2)
    assert "     3     2         4.8     1     s" in ni.render()


def test_up_label_with_configuration_uses_hunds_rule():
    ni = AtomInput.parse(read("data_28.a"))
    apply_start(ni, Start(parse_configuration("3d=8 4s=2"), spin=1), "Ni")
    assert ni.shells[(3, 2)].split == (5.0, 3.0)


def test_moment_errors():
    with pytest.raises(AtomConfigError, match="does not fit"):
        apply_start(AtomInput.parse(read("data_28.a")), Start(moment=3.0, spin=1), "Ni")
    with pytest.raises(AtomConfigError, match="gives a moment of 2"):
        apply_start(AtomInput.parse(read("data_28.a")),
                    Start(parse_configuration("3d=5,3 4s=2"), moment=1.0, spin=1), "Ni")
    with pytest.raises(AtomConfigError, match="need a magnetic site"):
        apply_start(AtomInput.parse(read("data_28.a")), Start(parse_configuration("3d=5,3 4s=2")), "Ni")
    with pytest.raises(AtomConfigError, match="27 electrons for Z = 28"):
        apply_start(AtomInput.parse(read("data_28.a")), Start(parse_configuration("3d=8")), "Ni")
    with pytest.raises(AtomConfigError, match="no open shell"):
        apply_start(AtomInput.parse(read("data_28.a")),
                    Start(parse_configuration("3d=10 4s=0"), moment=1.0, spin=1), "Ni")


def nio_afm():
    atoms = Atoms("Ni2O2", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.25] * 3, [.75] * 3],
                  cell=[[2.09, 2.09, 4.18], [2.09, 4.18, 2.09], [4.18, 2.09, 2.09]], pbc=True)
    return atoms


def atoms_spec(text):
    return spec_from_config(tomllib.loads(text))


def test_moments_per_site_and_tags():
    atoms = nio_afm()
    parse_moments(["1=2.0", "2=-2.0"], atoms)
    assert list(atoms.get_initial_magnetic_moments()) == [2.0, -2.0, 0.0, 0.0]
    assert atoms.info["moment_sizes"] == [2.0, 2.0, None, None]
    starts = site_starts(atoms, atoms_spec('[atoms.Ni]\nconfiguration = "[Ar] 3d=8 4s=2"'))
    assert set(starts) == {(28, "up"), (28, "dn")}
    assert (starts[(28, "up")].spin, starts[(28, "up")].moment) == (1, 2.0)
    assert starts[(28, "dn")].spin == -1

    atoms = nio_afm()
    parse_moments(["1=up", "2=dn"], atoms)
    assert atoms.info["moment_sizes"] == [None] * 4
    assert site_starts(atoms) == {}  # symt's own atom inputs

    atoms = nio_afm()
    parse_moments(["Ni=up", "2=-1.5"], atoms)  # a site overrides its element
    assert list(atoms.get_initial_magnetic_moments()[:2]) == [1.0, -1.5]
    assert atoms.info["moment_sizes"][:2] == [None, 1.5]


def test_moment_errors_in_structure():
    atoms = nio_afm()
    with pytest.raises(ValueError, match="site 5 outside 1..4"):
        parse_moments(["5=1"], atoms)
    with pytest.raises(ValueError, match="not a number or up/dn"):
        parse_moments(["1=sideways"], atoms)
    atoms = nio_afm()
    parse_moments(["1=2.0", "2=1.0"], atoms)
    with pytest.raises(AtomConfigError, match="share one starting density"):
        site_starts(atoms)
    atoms = nio_afm()
    with pytest.raises(AtomConfigError, match=r"\[atoms.Fe\] matches no atom"):
        site_starts(atoms, atoms_spec('[atoms.Fe]\nconfiguration = "[Ar] 3d=6 4s=2"'))


def test_label_specific_table_and_unknown_keys():
    spec = atoms_spec('[atoms.Ni]\nconfiguration = "3d=8 4s=2"\n[atoms.Ni.dn]\nconfiguration = "3d=9 4s=1"\n')
    atoms = nio_afm()
    parse_moments(["1=up", "2=dn"], atoms)
    starts = site_starts(atoms, spec)
    assert starts[(28, "dn")].configuration[(3, 2)].occ == 9
    assert starts[(28, "up")].configuration[(3, 2)].occ == 8
    with pytest.raises(AtomConfigError, match="unknown key 'occupations'"):
        atoms_spec('[atoms.Ni]\noccupations = "3d=8"')


def test_write_starts_keeps_and_restores_symts_file(tmp_path):
    (tmp_path / "atom").mkdir()
    for tag in ("up", "dn"):
        shutil.copy(os.path.join(ATOM, "data_28.a"), tmp_path / "atom" / f"data_28.{tag}")
    shutil.copy(os.path.join(ATOM, "data_8.a"), tmp_path / "atom" / "data_8.a")
    starts = {(28, "up"): Start(parse_configuration("[Ar] 3d=8 4s=2"), 2.0, 1),
              (28, "dn"): Start(parse_configuration("[Ar] 3d=8 4s=2"), 2.0, -1)}
    assert write_starts(str(tmp_path), starts) == ["data_28.dn", "data_28.up"]
    assert write_starts(str(tmp_path), starts) == []  # idempotent
    up = AtomInput.read(str(tmp_path / "atom" / "data_28.up"))
    assert up.shells[(3, 2)].split == (5.0, 3.0) and up.majority_spin == 1
    assert (tmp_path / "atom" / "data_28.up.symt").read_text() == read("data_28.a")
    # without starts symt's files come back
    assert write_starts(str(tmp_path), {}) == ["data_28.dn", "data_28.up"]
    assert (tmp_path / "atom" / "data_28.up").read_text() == read("data_28.a")
    assert not (tmp_path / "atom" / "data_8.a.symt").exists()


def test_moments_table_in_the_input_file():
    from pyRSPthon.cli.rspt_structure import config_table
    from pyRSPthon.config import ConfigError

    cfg = tomllib.loads('[structure]\nmoments = { Fe = 2.2, 1 = "up", 2 = -1 }')
    assert config_table(cfg)["moments"] == ["Fe=2.2", "1=up", "2=-1"]
    with pytest.raises(ConfigError, match="expected a table"):
        config_table(tomllib.loads('[structure]\nmoments = ["Fe=2.2"]'))
    with pytest.raises(ConfigError, match="moments.Fe: expected a number"):
        config_table(tomllib.loads('[structure]\nmoments = { Fe = true }'))
