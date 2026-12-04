"""
The lossless data/dataForm model and the [basis] spec (pyRSPthon.datafile,
pyRSPthon.basis).
"""

import glob
import os
import shutil
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

import pytest

from pyRSPthon.basis import (
    BasisSpecError,
    apply,
    build,
    plan,
    reset_restart_files,
    spec_from_datafile,
    spec_from_table,
    spec_to_toml,
)
from pyRSPthon.basis.notation import NotationError, compact_core, expand_core
from pyRSPthon.datafile import DataFile, DataFileError
from pyRSPthon.datafile.fortran_format import records
from pyRSPthon.read.data import read_data

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
DATA_FILES = sorted(glob.glob(os.path.join(FIXTURES, "datafiles", "*"))) + [
    os.path.join(FIXTURES, "data_nio"),
    os.path.join(FIXTURES, "data_si_vr"),
]


def read(path):
    with open(path) as f:
        return f.read()


def spec_of(text):
    return spec_from_table(tomllib.loads(text)["basis"])


# --------------------------------------------------------------------------
# Fortran formats
# --------------------------------------------------------------------------


def test_format_records():
    recs = records("(/ i6, 3x, 3i1, i6, 2f6.0, f12.0 /)")
    assert recs[0] == []
    fields = recs[1]
    assert [(f.kind, f.start, f.end) for f in fields[:5]] == [
        ("i", 0, 6), ("i", 9, 10), ("i", 10, 11), ("i", 11, 12), ("i", 12, 18)
    ]
    core = records("(/f6.0, i6, f12.0, 2f6.0, 2x, 2i1, f2.0, 11x, a1//(2i6, f12.0, i12))")[-1]
    assert [(f.start, f.end) for f in core] == [(0, 6), (6, 12), (12, 24), (24, 36)]


# --------------------------------------------------------------------------
# Lossless round trips
# --------------------------------------------------------------------------


@pytest.mark.parametrize("path", DATA_FILES, ids=os.path.basename)
def test_parse_render_is_identity(path):
    text = read(path)
    assert DataFile.parse(text).render() == text


@pytest.mark.parametrize("path", DATA_FILES, ids=os.path.basename)
def test_show_spec_reproduces_file(path):
    """basis show -> TOML -> apply gives back the file byte for byte."""
    text = read(path)
    toml = spec_to_toml(spec_from_datafile(DataFile.parse(text)))
    datafile = DataFile.parse(text)
    build(datafile, spec_of(toml))
    assert datafile.render() == text


def test_show_is_compact_for_symt_files():
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_BaTiO3"))
    toml = spec_to_toml(spec_from_datafile(datafile))
    assert '[basis.types.Ba]\ncore = "[Kr] 4d 5s=0 5p=0"' in toml
    assert "6s = [1, 2, 3], 6p = [1, 2, 3], 5s = [1, 4], 5p = [1, 5]" in toml
    # symt's 0 on basis channels differs from the default -1: shown explicitly
    assert "iest = { 6s = 20, 6p = 21, 5s = 0, 5p = 0 }" in toml
    assert "nqu" not in toml and "bases" not in toml


def test_parse_reads_basis():
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    assert (datafile.lmax, datafile.nsets, datafile.nspin, datafile.zval) == (8, 1, 2, 32.0)
    assert [t.ksq for t in datafile.tails] == [0.3, -0.9]
    ni = datafile.types[0]
    assert (ni.label, ni.element, ni.natom, len(ni.core)) == ("28a", "Ni", 1, 7)
    assert ni.core_electrons == 18
    assert [(b.l, b.eset, b.tail) for b in ni.bases][:2] == [(0, 1, 1), (0, 1, 2)]
    assert ni.nqu == [[[4, 4, 3, 4, 5, 6, 7, 8, 9]] * 2]


def test_parse_rejects_garbage():
    with pytest.raises(DataFileError):
        DataFile.parse("not a data file\n")


# --------------------------------------------------------------------------
# Notation
# --------------------------------------------------------------------------


def test_expand_core():
    states = expand_core("[Ne] 3s=0 3p=0")
    assert states[:4] == [(1, -1, 2.0, 0), (2, -1, 2.0, 0), (2, 1, 2.0, 0), (2, -2, 4.0, 0)]
    assert states[4:] == [(3, -1, 0.0, 0), (3, 1, 0.0, 0), (3, -2, 0.0, 0)]
    assert expand_core([{"state": "5f5/2=2", "flag": 2}]) == [(5, 3, 2.0, 2)]
    assert expand_core("3d") == [(3, 2, 4.0, 0), (3, -3, 6.0, 0)]


@pytest.mark.parametrize("bad", ["3x", "1p", "3d=5", "2p=7", "[Foo]", "3d5/2=11", "4s=", "3p7/2"])
def test_expand_core_rejects(bad):
    with pytest.raises(NotationError):
        expand_core(bad)


def test_compact_core_roundtrip():
    states = expand_core(["[Kr]", "4d", {"state": "4f5/2=7", "flag": 1}, "4f7/2=0", "5s=0", "5p=0"])
    assert expand_core(compact_core(states)) == states


# --------------------------------------------------------------------------
# Editing
# --------------------------------------------------------------------------

NIO_SEMICORE = """
[basis]
tails = [0.3, -0.9, -2.3]
[basis.types.Ni]
core = "[Ne] 3s=0 3p=0"
orbitals = { 4s = [1, 2], 4p = [1, 2], 3d = [1, 2], 3s = [1, 2], 3p = [1, 2] }
iest = { 4s = 20, 4p = 21 }
"""


def test_nio_semicore():
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    build(datafile, spec_of(NIO_SEMICORE))
    text = datafile.render()
    new = DataFile.parse(text)
    assert new.zval == 48.0  # 2 Ni x 8 electrons moved from the core
    assert new.nsets == 2
    assert [t.ksq for t in new.tails] == [0.3, -0.9, -2.3]
    for ni in new.types[:2]:
        assert len(ni.core) == 7  # 3s/3p kept with occupation 0, as symt does
        assert ni.core_electrons == 10
        assert ni.nqu == [[[4, 4, 3, 4, 5, 6, 7, 8, 9]] * 2, [[3, 3, 3, 4, 5, 6, 7, 8, 9]] * 2]
        # basis channels default to -1 (band centre in every run)
        assert ni.iest[0][0][:3] == [20, 21, -1] and ni.iest[1][0][:3] == [-1, -1, 0]
        assert (0, 2, 1) in [(b.l, b.eset, b.tail) for b in ni.bases]
    oxygen = new.types[2]  # untouched; gets a second set copied from set 1
    assert oxygen.nqu == [[[2, 2, 3, 4, 5, 6, 7, 8, 9]] * 2] * 2
    assert oxygen.iest[1] == [[0] * 9] * 2
    # the extra tail copies the layout of the last one
    assert "-2.300000000   .01  0   101  f    .0  0          .0" in text
    assert "     3   111     2  48.0    .0        -38." in text


def test_edit_then_read_data(tmp_path):
    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "data")
    (tmp_path / "pyrspthon.toml").write_text(NIO_SEMICORE)
    apply(str(tmp_path), spec_of(NIO_SEMICORE))
    info = read_data(str(tmp_path / "data"))
    assert info.types[0].bases == {(0, 1), (1, 1), (2, 1), (0, 2), (1, 2)}
    assert info.types[2].bases == {(0, 1), (1, 1)}


def test_apply_is_idempotent_and_backs_up(tmp_path):
    original = read(os.path.join(FIXTURES, "data_nio"))
    (tmp_path / "data").write_text(original)
    (tmp_path / "dataForm").write_text(original)
    spec = spec_of(NIO_SEMICORE)
    assert apply(str(tmp_path), spec) == ["dataForm", "data"]
    first = (tmp_path / "data").read_text()
    assert apply(str(tmp_path), spec) == []
    assert (tmp_path / "data").read_text() == first
    assert (tmp_path / "data.orig").read_text() == original
    assert all(old == new for old, new in plan(str(tmp_path), spec).values())


def test_removing_semicore():
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe"))
    spec = spec_of(
        '[basis.types.Fe]\ncore = "[Ar]"\norbitals = { 4s = [1, 2, 3], 4p = [1, 2, 3], 3d = [1, 2] }\n'
    )
    build(datafile, spec)
    new = DataFile.parse(datafile.render())
    assert (new.nsets, new.zval) == (1, 8.0)
    assert len(new.types[0].bases) == 8
    assert new.types[0].iest == [[[-1, -1, -1] + [0] * 6] * 2]


def test_element_label_number_precedence():
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    build(
        datafile,
        spec_of(
            """
[basis.types.Ni]
orbitals = { 4s = [1], 4p = [1], 3d = [1, 2] }
[basis.types.28b]
orbitals = { 4s = [1, 2], 4p = [1], 3d = [1, 2] }
[basis.types.3]
orbitals = { 2s = [2], 2p = [1, 2] }
"""
        ),
    )
    assert len(datafile.types[0].bases) == 4
    assert len(datafile.types[1].bases) == 5
    assert [(b.l, b.tail) for b in datafile.types[2].bases] == [(0, 2), (1, 1), (1, 2)]
    assert datafile.zval == 32.0  # core unchanged


@pytest.mark.parametrize(
    "toml, message",
    [
        ('[basis.types.Fe]\ncore = "[Ar]"', "matches no type"),
        ('[basis.types.Ni]\ncore = "[Ar] 3d"\n', "both an occupied core state"),
        ('[basis.types.Ni]\ncore = "[Ar] 3d 4s 4p"\norbitals = { 5s = [1] }', "core electrons"),
        ('[basis.types.Ni]\norbitals = { 4s = [3] }', "tail 3 outside"),
        ('[basis.types.Ni]\norbitals = { 3p = [1], 4s = [1] }', "both an occupied core state"),
        ('[basis.types.Ni]\nfoo = 1', "unknown key"),
        ('[basis]\ntails = "x"', "tails"),
        # RSPt's readin rejects two flag -1 core states with the same l
        ('[basis.types.Ni]\ncore = ["[Ne]", { state = "3p", flag = -1 }]', "both have flag -1"),
        ('[basis.types.Ni]\ncore = ["[Ne]", { state = "3p3/2", flag = -1 }, "3s", "3p1/2"]', None),
    ],
)
def test_invalid_specs(toml, message):
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    if message is None:  # valid: flag -1 is fine without fullrel
        build(datafile, spec_of(toml if "[basis]" in toml else "[basis]\n" + toml))
        return
    with pytest.raises(BasisSpecError, match=message):
        build(datafile, spec_of(toml if "[basis]" in toml else "[basis]\n" + toml))


def test_fullrel_rejects_core_flag_minus_one():
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe_fulrel"))
    with pytest.raises(BasisSpecError, match="fullrel"):
        build(datafile, spec_of('[basis.types.Fe]\ncore = ["[Ne]", { state = "3s=0", flag = -1 }, "3p=0"]'))


NE_3S = '"[Ne]", "3s", '
NI_ORBITALS = "{ 4s = [1, 2], 4p = [1, 2], 3d = [1, 2] }"


@pytest.mark.parametrize(
    "core, message",
    [
        # flag 0/2: one Dirac state, at most 2j+1 electrons
        (NE_3S + '{ state = "3p1/2=4" }, "3p3/2"', "one relativistic state"),
        # flag 1: the whole shell on one line, at most 2(2l+1)
        (NE_3S + '{ state = "3p1/2=7", flag = 1 }, "3p3/2=0"', "exceeds the shell's 6"),
        (NE_3S + '{ state = "3p1/2=4", flag = 1 }, "3p3/2"', "8 electrons in a shell of 6"),
        # cored only registers SIC cores with flag == 2
        (NE_3S + '{ state = "3p1/2", flag = -2 }, "3p3/2"', "only registers SIC"),
    ],
)
def test_core_flag_errors(core, message):
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    with pytest.raises(BasisSpecError, match=message):
        build(datafile, spec_of(f"[basis.types.Ni]\ncore = [{core}]"))


@pytest.mark.parametrize(
    "core, message",
    [
        (NE_3S + '{ state = "3p1/2=6", flag = 1 }, "3p3/2=0"', None),  # Gd-style open core
        (NE_3S + '{ state = "3p1/2=2", flag = 1 }, "3p3/2"', "also put electrons"),
        (NE_3S + '{ state = "3p1/2", flag = 3 }, "3p3/2"', "SIC part is not applied"),
        (NE_3S + '{ state = "3p1/2", flag = 7 }, "3p3/2"', "not a flag RSPt knows"),
        (NE_3S + '{ state = "3p1/2", flag = 2 }, "3p3/2"', None),
    ],
)
def test_core_flag_warnings(core, message):
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    build(datafile, spec_of(f"[basis.types.Ni]\ncore = [{core}]"))
    if message is None:
        assert datafile.warnings == []
    else:
        assert any(message in w for w in datafile.warnings), datafile.warnings


def test_fullrel_ignores_sign_of_flag_minus_three():
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe_fulrel"))
    build(datafile, spec_of('[basis.types.Fe]\ncore = ["[Ne]", { state = "3s=0", flag = -3 }, "3p=0"]'))
    assert any("sign is ignored" in w for w in datafile.warnings)


@pytest.mark.parametrize(
    "iest, message",
    [
        ("{ 3d = 9 }", "turns 9 into -1"),
        ("{ 3d = 19 }", "is not a known flag"),
        ("{ 3d = 6 }", "is not a known flag"),
        ("{ 4s = 22 }", "symt only uses 20 + l"),
        ("{ 3d = 12 }", "copies its own energy"),
        ("{ 3d = 8, 4s = 12, 4p = 2 }", None),
    ],
)
def test_iest_warnings(iest, message):
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    build(datafile, spec_of(f"[basis.types.Ni]\norbitals = {NI_ORBITALS}\niest = {iest}"))
    if message is None:
        assert datafile.warnings == []
    else:
        assert any(message in w for w in datafile.warnings), datafile.warnings


def test_iest_20_plus_l_with_a_single_n_matches_itself():
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe"))
    build(
        datafile,
        spec_of(
            '[basis.types.Fe]\ncore = "[Ar]"\n'
            "orbitals = { 4s = [1, 2, 3], 4p = [1, 2, 3], 3d = [1, 2] }\n"
            "iest = { 4s = 20, 4p = 21 }"
        ),
    )
    assert datafile.nsets == 1
    messages = [w for w in datafile.warnings if "nothing to match" in w]
    assert len(messages) == 2 and "iest 20 for l = 0" in messages[0]


def test_iest_20_plus_l_matched_to_an_n_without_basis():
    from pyRSPthon.basis import validate

    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_bccFe"))
    assert validate(datafile) == []
    t = datafile.types[0]
    # drop the 3s semicore bases; set 2 keeps nqu(s) = 3
    t.bases = [b for b in t.bases if not (b.l == 0 and b.eset == 2)]
    warnings = validate(datafile)
    assert any("matched to n = 3" in w and "l = 0" in w for w in warnings), warnings
    assert not any("l = 1" in w and "matched" in w for w in warnings)


def test_testsuite_files_have_no_flag_warnings():
    from pyRSPthon.basis import validate

    for path in DATA_FILES:
        assert validate(DataFile.read(path)) == [], path


def test_reset_moves_scf_state(tmp_path):
    for name in ("pot", "eparm", "pot_last", "convergence", "jacob1", "sig"):
        (tmp_path / name).write_text(name)
    moved = reset_restart_files(str(tmp_path))
    assert moved == ["pot", "eparm", "pot_last", "convergence", "jacob1"]
    assert (tmp_path / "pot.prebasis").exists() and (tmp_path / "sig").exists()


def test_green_inp_check_after_basis_change(tmp_path):
    """verify_green flags green.inp orbitals whose (l, energy set) is gone."""
    from pyRSPthon.read.greeninp import ERROR
    from pyRSPthon.verify import verify_green

    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "data")
    shutil.copy(os.path.join(FIXTURES, "green_nio_ldau.inp"), tmp_path / "green.inp")
    before = [f for f in verify_green(str(tmp_path), "green.inp") if f.level == ERROR]
    apply(str(tmp_path), spec_of("[basis.types.Ni]\norbitals = { 4s = [1, 2], 4p = [1, 2] }"))
    after = [f for f in verify_green(str(tmp_path), "green.inp") if f.level == ERROR]
    assert len(after) > len(before)


# --------------------------------------------------------------------------
# Orbitals as a list (symt's tails), energy sets, semicore from the core
# --------------------------------------------------------------------------

BCC_FE = os.path.join(FIXTURES, "datafiles", "dataForm_bccFe")


def test_orbital_table_reproduces_symt():
    text = read(BCC_FE)
    datafile = DataFile.parse(text)
    build(datafile, spec_of(
        '[basis]\n[basis.types.Fe]\n'
        'orbitals = { 4s = [1, 2, 3], 4p = [1, 2, 3], 3d = [1, 2], 3s = [1, 2], 3p = [1, 2] }\n'
        "iest = { 4s = 20, 4p = 21, 3d = 0, 3s = 0, 3p = 0 }"))
    assert datafile.render() == text
    assert datafile.warnings == []


def test_orbital_list_gets_default_tails():
    datafile = DataFile.read(BCC_FE)
    build(datafile, spec_of('[basis.types.Fe]\norbitals = "4s 4p 3d 3s 3p"'))
    tails = {}
    for b in datafile.types[0].bases:
        tails.setdefault((b.l, b.eset), []).append(b.tail)
    # valence s, p and d three tails, semicore two
    assert tails == {(0, 1): [1, 2, 3], (1, 1): [1, 2, 3], (2, 1): [1, 2, 3],
                     (0, 2): [1, 2], (1, 2): [1, 2]}


def test_default_tails():
    from pyRSPthon.basis.spec import DEFAULT_TAILS, default_tails

    assert all(t < 0 for t in DEFAULT_TAILS) and len(DEFAULT_TAILS) == 3
    assert default_tails(0, 1, 3) == [1, 2, 3]
    assert default_tails(2, 1, 3) == [1, 2, 3]
    assert default_tails(3, 1, 3) == [1, 2, 3]
    assert default_tails(1, 2, 3) == [1, 2]
    assert default_tails(0, 1, 2) == [1, 2]


def test_default_spec_from_symt():
    from pyRSPthon.basis import default_spec
    from pyRSPthon.basis.spec import DEFAULT_TAILS

    symt = DataFile.read(BCC_FE)
    spec, comments = default_spec(symt)
    assert spec.tails == list(DEFAULT_TAILS)
    assert list(spec.types) == ["Fe"] and "Z = 26" in comments["Fe"]
    text = spec_to_toml(spec, comments)
    assert 'orbitals = ["4s", "4p", "3d", "3s", "3p"]' in text
    assert "iest = { 4s = 20, 4p = 21 }" in text  # symt's 0 -> -1, not written
    build(symt, spec_of(text))
    assert [t.ksq for t in symt.tails] == list(DEFAULT_TAILS)
    assert sum(b.l == 2 for b in symt.types[0].bases) == 3
    assert symt.types[0].iest[0][0][:3] == [20, 21, -1]


def test_default_spec_gives_valence_f_three_tails():
    from pyRSPthon.basis import default_spec

    pr = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_Pr"))
    spec, comments = default_spec(pr)
    build(pr, spec_of(spec_to_toml(spec, comments)))
    for t in pr.types:
        tails = {}
        for b in t.bases:
            tails.setdefault((b.l, b.eset), []).append(b.tail)
        assert tails[(3, 1)] == [1, 2, 3]
        assert all(v == [1, 2, 3] for (l, k), v in tails.items() if k == 1)
        assert all(v == [1, 2] for (l, k), v in tails.items() if k > 1)


def test_default_spec_of_some_types():
    from pyRSPthon.basis import default_spec

    nio = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_NiO"))
    o = [t.index for t in nio.types if t.element == "O"]
    ni = [t.index for t in nio.types if t.element == "Ni"]
    spec, _ = default_spec(nio, o)
    assert list(spec.types) == ["O"]
    spec, _ = default_spec(nio, ni[:1])  # one of several Ni types: keyed by type
    assert list(spec.types) == ["28a"]


# --------------------------------------------------------------------------
# pyrspthon init writes the default basis into pyrspthon.toml
# --------------------------------------------------------------------------


def _init_args(tmp_path, datafile, config_text=None):
    import argparse

    from pyRSPthon import config

    shutil.copy(os.path.join(FIXTURES, "datafiles", datafile), tmp_path / "dataForm")
    path = None
    if config_text is not None:
        path = tmp_path / "pyrspthon.toml"
        path.write_text(config_text)
        path = str(path)
    cfg = config.load_config(path) if path else {}
    return argparse.Namespace(output_dir=str(tmp_path), _config=cfg, _config_path=path)


def _spec_of_file(path):
    with open(path, "rb") as f:
        return spec_from_table(tomllib.load(f)["basis"])


def test_init_writes_default_basis(tmp_path):
    from pyRSPthon.basis.spec import DEFAULT_TAILS
    from pyRSPthon.cli.rspt_structure import write_default_basis

    args = _init_args(tmp_path, "dataForm_bccFe")
    path = write_default_basis(args, None)
    assert path == str(tmp_path / "pyrspthon.toml")
    spec = _spec_of_file(path)
    assert spec.tails == list(DEFAULT_TAILS) and list(spec.types) == ["Fe"]
    assert write_default_basis(args, spec) is None  # nothing missing: no change


def test_init_completes_a_partial_basis(tmp_path):
    from pyRSPthon.basis.spec import DEFAULT_TAILS
    from pyRSPthon.cli.rspt_structure import write_default_basis

    text = '[structure]\nspinpol = true\n\n[basis.types.Ni]\norbitals = ["4s", "4p", "3d"]\n'
    args = _init_args(tmp_path, "dataForm_NiO", text)
    path = write_default_basis(args, _spec_of_file(args._config_path))
    written = open(path).read()
    assert written.startswith(text.split("[basis.types.Ni]")[0])
    # [basis] with the tails goes before the existing type table, O is added
    assert written.index("[basis]\ntails") < written.index("[basis.types.Ni]") < written.index("[basis.types.O]")
    spec = _spec_of_file(path)
    assert spec.tails == list(DEFAULT_TAILS) and set(spec.types) == {"Ni", "O"}
    assert spec.types["Ni"].orbitals == dict.fromkeys([(4, 0), (4, 1), (3, 2)])
    assert write_default_basis(args, spec) is None


def test_init_keeps_given_tails(tmp_path):
    from pyRSPthon.cli.rspt_structure import write_default_basis

    text = "[basis]\ntails = [0.3, -2.3, -1.5]\n"
    args = _init_args(tmp_path, "dataForm_bccFe", text)
    path = write_default_basis(args, _spec_of_file(args._config_path))
    spec = _spec_of_file(path)
    assert spec.tails == [0.3, -2.3, -1.5] and list(spec.types) == ["Fe"]


def test_semicore_orbitals_leave_the_core():
    datafile = DataFile.read(BCC_FE)
    build(datafile, spec_of('[basis.types.Fe]\ncore = "[Ar]"\norbitals = ["4s", "4p", "3d"]'))
    assert datafile.zval == 8.0
    build(datafile, spec_of('[basis.types.Fe]\norbitals = ["4s", "4p", "3d", "3s", "3p"]'))
    fe = datafile.types[0]
    assert datafile.zval == 16.0 and fe.core_electrons == 10
    assert [c.occ for c in fe.core if c.n == 3] == [0.0, 0.0, 0.0]
    assert any("3s, 3p are semicore" in w for w in datafile.warnings), datafile.warnings


def test_explicit_sets_group_channels():
    datafile = DataFile.read(BCC_FE)
    build(datafile, spec_of(
        '[basis.types.Fe]\norbitals = ["4s", "4p", "3d", "3s", "3p"]\n'
        'sets = [["4s", "4p"], ["3d", "3s", "3p"]]\niest = { 3d = -1 }'))
    fe = datafile.types[0]
    assert {(b.l, b.eset) for b in fe.bases} == {(0, 1), (1, 1), (2, 2), (0, 2), (1, 2)}
    # set 1 has no d orbital: its d channel takes the lowest shell above the core
    assert fe.nqu[0][0][:3] == [4, 4, 3] and fe.nqu[1][0][:3] == [3, 3, 3]
    assert fe.iest[1][0][2] == -1
    # 3d is in set 2 now: two tails, as every set >= 2
    assert [b.tail for b in fe.bases if b.l == 2] == [1, 2]
    toml = spec_to_toml(spec_from_datafile(datafile))
    assert 'sets = [["4s", "4p"], ["3s", "3p", "3d"]]' in toml
    again = DataFile.read(BCC_FE)
    build(again, spec_of(toml))
    assert again.render() == datafile.render()


def test_states_only_in_sets_fix_nqu():
    datafile = DataFile.read(BCC_FE)
    build(datafile, spec_of(
        '[basis.types.Fe]\ncore = "[Ar]"\norbitals = ["4s", "4p", "3d"]\n'
        'sets = [["4s", "4p", "3d", "5f"]]\niest = { 5f = -1 }'))
    fe = datafile.types[0]
    assert fe.nqu[0][0][3] == 5 and fe.iest[0][0][3] == -1
    assert all(b.l != 3 for b in fe.bases)


@pytest.mark.parametrize(
    "sets, message",
    [
        ('[["4s", "4p", "3d", "3s"], ["3p"]]', "one set has a single principal"),
        ('[["4s", "4p", "3d"], ["3s"]]', "3p are in no energy set"),
        ('[["4s", "4p", "3d"], ["3s", "3p", "3d"]]', "3d is in energy sets 1 and 2"),
        ('[["4s", "4p", "3d"], [], ["3s", "3p"]]', "energy set 2 is empty"),
    ],
)
def test_invalid_sets(sets, message):
    datafile = DataFile.read(BCC_FE)
    with pytest.raises(BasisSpecError, match=message):
        build(datafile, spec_of(
            f'[basis.types.Fe]\norbitals = ["4s", "4p", "3d", "3s", "3p"]\nsets = {sets}'))


def test_inherited_sets_are_checked_against_merged_orbitals():
    datafile = DataFile.read(os.path.join(FIXTURES, "data_nio"))
    spec = spec_of(
        '[basis.types.Ni]\norbitals = ["4s", "4p", "3d"]\nsets = [["4s", "4p", "3d"]]\n'
        '[basis.types.28b]\norbitals = ["4s", "4p", "3d", "4f"]\n'
    )
    with pytest.raises(BasisSpecError, match=r"4f are in no energy set.*merged from \[basis.types.Ni\], \[basis.types.28b\]"):
        build(datafile, spec)


def test_sets_need_orbitals():
    datafile = DataFile.read(BCC_FE)
    with pytest.raises(BasisSpecError, match="sets need orbitals"):
        build(datafile, spec_of('[basis.types.Fe]\nsets = [["4s"]]'))


def test_basis_channels_default_to_minus_one():
    datafile = DataFile.read(BCC_FE)
    build(datafile, spec_of('[basis.types.Fe]\norbitals = ["4s", "4p", "3d", "3s", "3p"]\n'
                            "iest = { 4s = 20, 4p = 21 }"))
    fe = datafile.types[0]
    assert fe.iest[0][0][:4] == [20, 21, -1, 0] and fe.iest[1][0][:4] == [-1, -1, 0, 0]
    assert spec_to_toml(spec_from_datafile(datafile)).count("iest = { 4s = 20, 4p = 21 }") == 1


def test_pin_all_fixes_types_the_spec_leaves_alone():
    from pyRSPthon.basis import BasisSpec

    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_NiO"))
    build(datafile, BasisSpec(pin_all=True))
    for t in datafile.types:
        for b in t.bases:
            assert all(row[b.l] == -1 for row in t.iest[b.eset - 1])
    datafile = DataFile.read(os.path.join(FIXTURES, "datafiles", "dataForm_NiO"))
    build(datafile, BasisSpec())  # basis apply: other types untouched
    assert datafile.render() == read(os.path.join(FIXTURES, "datafiles", "dataForm_NiO"))
