"""
The unified `pyrspthon` command, the pyrspthon.toml input file and the
single-run command.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
import textwrap

import pytest

from pyRSPthon.cli import _app
from pyRSPthon.cli.main import COMMANDS, PLOT_COMMANDS
from pyRSPthon.config import ConfigError
from pyRSPthon.run.rspt import check_boundary_densities, check_reset_fields

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

FAKE_RSPT = textwrap.dedent(
    """\
    #!/bin/bash
    export LC_ALL=C
    it=$( [ -f convergence ] && awk '{print $2}' convergence || echo 0 )
    fsq=$( [ -f convergence ] && awk '{print $1}' convergence || echo 1.0 )
    newfsq=$(python3 -c "print(float('$fsq')/10)")
    newit=$((it+1))
    printf 'starting\\nTIME: setene 0.1\\ndone\\n' > out
    echo "potdata iter $newit" > pot
    echo "eparmdata iter $newit" > eparm
    printf ' %15.7e %6d -1234.5678%s 100.0 0.5\\n' "$newfsq" "$newit" "$newit" > convergence
    """
)


def pyrspthon(*args, cwd=None, module="pyRSPthon"):
    return subprocess.run(
        [sys.executable, "-m", module, *args], cwd=cwd, capture_output=True, text=True
    )


@pytest.fixture
def calc(tmp_path):
    script = tmp_path / "fake_rspt.sh"
    script.write_text(FAKE_RSPT)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return tmp_path


# --------------------------------------------------------------------------
# Dispatcher
# --------------------------------------------------------------------------


def test_top_level_help():
    result = pyrspthon("--help")
    assert result.returncode == 0
    for name in COMMANDS:
        assert name in result.stdout


@pytest.mark.parametrize(
    "args",
    [[name] for name in COMMANDS if name != "plot"]
    + [["plot", name] for name in PLOT_COMMANDS]
    + [["kpts", "grid"], ["relax", "run"], ["basis", "apply"], ["config", "show"]],
    ids=" ".join,
)
def test_subcommand_help(args):
    result = pyrspthon(*args, "--help")
    assert result.returncode == 0, result.stderr
    assert "--input" in result.stdout or "ACTION" in result.stdout or "{" in result.stdout


def test_no_command_prints_help():
    result = pyrspthon()
    assert result.returncode == 2
    assert "COMMAND" in result.stdout


def test_legacy_relax_help():
    result = pyrspthon("--help", module="pyRSPthon.cli.rspt_relax")
    assert result.returncode == 0


# --------------------------------------------------------------------------
# Input file
# --------------------------------------------------------------------------


def write_config(directory, text):
    (directory / "pyrspthon.toml").write_text(textwrap.dedent(text))


def test_scf_from_input_file(calc):
    write_config(
        calc,
        """
        [launcher]
        command = "./fake_rspt.sh"
        [scf]
        fsq_conv = 1e-3
        max_iter = 10
        check_rspt = false
        """,
    )
    result = pyrspthon("scf", "-q", cwd=calc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CONVERGED" in result.stdout


def test_command_line_overrides_input_file(calc):
    write_config(
        calc,
        """
        [launcher]
        command = "./fake_rspt.sh"
        [scf]
        fsq_conv = 1e-3
        max_iter = 10
        check_rspt = false
        """,
    )
    result = pyrspthon("scf", "-q", "-i", "1", cwd=calc)
    assert result.returncode == 2  # not converged within one iteration


def test_legacy_script_reads_input_file(calc):
    write_config(
        calc,
        """
        [launcher]
        command = "./fake_rspt.sh"
        [scf]
        fsq_conv = 1e-3
        max_iter = 10
        check_rspt = false
        """,
    )
    result = pyrspthon("-q", cwd=calc, module="pyRSPthon.cli.py_runs")
    assert result.returncode == 0, result.stderr


def test_required_options_without_input_file(calc):
    result = pyrspthon("scf", "./fake_rspt.sh", cwd=calc)
    assert result.returncode == 2
    assert "required" in result.stderr


def test_input_option_and_directory(calc, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    write_config(
        elsewhere,
        f"""
        [launcher]
        command = "./fake_rspt.sh"
        [scf]
        directory = "{calc}"
        fsq_conv = 1e-3
        max_iter = 10
        check_rspt = false
        """,
    )
    result = pyrspthon("scf", "-q", "--input", str(elsewhere / "pyrspthon.toml"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (calc / "convergence").exists()


@pytest.mark.parametrize(
    "text, message",
    [
        ("[scf]\nfsq_cnv = 1e-3\n", "did you mean 'fsq_conv'"),
        ("[scff]\n", "unknown section"),
        ("[relax.run]\nmethod = 'bfgs'\n", "is not one of"),
        ("[scf]\nmax_iter = 0\n", "must be at least 1"),
        ("[scf]\nsave = 'yes'\n", "true or false"),
        ("[kpoints.grid]\nnk = [1, 2]\n", "list of 3"),
        ("[plot.nope]\n", "unknown table"),
        ("[scf\n", "pyrspthon.toml"),
    ],
)
def test_input_file_errors(calc, text, message):
    (calc / "pyrspthon.toml").write_text(text)
    command = "relax" if "relax" in text else "kpts" if "kpoints" in text else "plot" if "plot" in text else "scf"
    args = {"relax": ["relax", "info"], "kpts": ["kpts", "grid"], "plot": ["plot", "dos"]}.get(command, ["scf"])
    result = pyrspthon(*args, cwd=calc)
    assert result.returncode == 2, result.stdout + result.stderr
    assert message in result.stderr


def test_apply_config_semantics(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--directory", default=".")
    parser.add_argument("--fix", action="append", default=[])
    parser.add_argument("runcommand", nargs="+")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--fmax", type=float, default=1e-3)
    sub.add_parser("info")

    table = {
        "directory": "calc",
        "fix": ["1", "3:z"],
        "command": "mpirun -n 4 rspt",
        "fmax": 0.01,
        "run": {"fmax": 0.002},
    }
    _app.apply_config(parser, table, base_dir=str(tmp_path))
    args = parser.parse_args(["--fix", "2", "run"])
    assert args.directory == str(tmp_path / "calc")  # relative to the input file
    assert args.fix == ["1", "3:z", "2"]  # repeatable options add to the file's list
    assert args.runcommand == ["mpirun", "-n", "4", "rspt"]  # file satisfies the positional
    assert args.fmax == 0.002  # [x.run] beats [x]
    args = parser.parse_args(["mpirun", "rspt", "run"])
    assert args.runcommand == ["mpirun", "rspt"]  # command line wins

    parser = argparse.ArgumentParser()
    parser.add_argument("--fmax", type=float)
    with pytest.raises(ConfigError, match="unknown key 'fmx'"):
        _app.apply_config(parser, {"fmx": 1.0})


def test_config_template_and_show(tmp_path):
    result = pyrspthon("config", "template", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "pyrspthon.toml").exists()
    assert pyrspthon("config", "template", cwd=tmp_path).returncode == 1  # no overwrite
    result = pyrspthon("config", "show", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "fsq_conv" in result.stdout and "[launcher] command" in result.stdout


def test_config_show_reports_errors(tmp_path):
    write_config(tmp_path, "[scf]\nfsq_conv = 1e-3\n[relax]\nfmx = 1\n")
    result = pyrspthon("config", "show", cwd=tmp_path)
    assert result.returncode == 1
    assert "pyrspthon relax" in result.stderr and "fmx" in result.stderr


# --------------------------------------------------------------------------
# pyrspthon run
# --------------------------------------------------------------------------


def test_run_once(calc):
    write_config(calc, '[launcher]\ncommand = "./fake_rspt.sh"\n')
    result = pyrspthon("run", "--no-check-rspt", cwd=calc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (calc / "pot").read_text() == "potdata iter 1\n"
    result = pyrspthon("run", "--no-check-rspt", cwd=calc)
    assert result.returncode == 0
    assert (calc / "out_prev").exists()  # the previous out is kept
    assert (calc / "convergence").read_text().split()[1] == "2"  # exactly one RSPt run each


def test_run_once_keep_density(calc):
    write_config(calc, '[launcher]\ncommand = "./fake_rspt.sh"\n[run]\nkeep_density = true\n')
    (calc / "pot").write_text("converged pot\n")
    (calc / "eparm").write_text("converged eparm\n")
    result = pyrspthon("run", "--no-check-rspt", cwd=calc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (calc / "pot").read_text() == "converged pot\n"
    assert (calc / "eparm").read_text() == "converged eparm\n"
    assert (calc / "convergence").exists()  # RSPt did run
    assert not list(calc.glob("*.pyrspthon-keep"))


def test_run_once_failure(calc):
    (calc / "fake_rspt.sh").write_text("#!/bin/bash\nexit 3\n")
    (calc / "pot").write_text("converged pot\n")
    result = pyrspthon("run", "./fake_rspt.sh", "--keep-density", "--no-check-rspt", cwd=calc)
    assert result.returncode == 1
    assert "Return value was 3" in result.stderr
    assert (calc / "pot").read_text() == "converged pot\n"


# --------------------------------------------------------------------------
# pyrspthon basis
# --------------------------------------------------------------------------


def test_basis_show_diff_apply(tmp_path):
    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "data")
    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "dataForm")
    (tmp_path / "pot").write_text("old")
    shown = pyrspthon("basis", "show", cwd=tmp_path)
    assert shown.returncode == 0, shown.stderr
    (tmp_path / "pyrspthon.toml").write_text(shown.stdout)
    assert "nothing to change" in pyrspthon("basis", "diff", cwd=tmp_path).stdout

    text = shown.stdout.replace(
        'core = "[Ar]"\norbitals = ["4s", "4p", "3d"]',
        'core = "[Ar]"\norbitals = ["4s", "4p", "3d", "3s", "3p"]',  # 3s/3p leave the core
    )
    assert text != shown.stdout
    (tmp_path / "pyrspthon.toml").write_text(text)
    diff = pyrspthon("basis", "diff", cwd=tmp_path)
    assert "+    10 Bases" in diff.stdout
    result = pyrspthon("basis", "apply", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "belong to the old basis" in result.stderr
    result = pyrspthon("basis", "apply", "--reset", cwd=tmp_path)
    assert "nothing to change" in result.stdout
    assert (tmp_path / "pot.prebasis").exists() and not (tmp_path / "pot").exists()
    assert pyrspthon("config", "show", cwd=tmp_path).returncode == 0


def test_basis_errors_are_reported(tmp_path):
    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "data")
    write_config(tmp_path, '[basis.types.Ni]\norbitals = { 4s = [7] }\n')
    result = pyrspthon("basis", "apply", cwd=tmp_path)
    assert result.returncode == 1
    assert "tail 7 outside" in result.stderr
    assert not (tmp_path / "data.orig").exists()


# --------------------------------------------------------------------------
# Spin-polarized RSPt output (energy parameters, boundary densities)
# --------------------------------------------------------------------------


def test_energy_parameter_rows_with_spin():
    rows = [
        "1  1  0  down  4  4   2.7622308      -6.039  * - - *",
        "up  4  4   2.8014729      -6.014  * - - *",
        "1  down  4  4   3.5253854      -4.889  * - - *",
        "2  down  3  3   0.7635050      -1.748  * - - -",
    ]
    t, e, l = 0, 0, -1
    for row in rows:
        t, e, l = check_reset_fields(row.split(), t, e, l)
    assert (t, e, l) == (1, 1, 2)
    with pytest.raises(RuntimeError, match="Wrong node count for type 1, energy set 2, l 0"):
        check_reset_fields("up  3  4  -5.2788408       5.254  - * - -".split(), 1, 2, 0)


OUT_WITH_WRONG_NODES = """\
 Energy parameters
 header 1
 header 2
 header 3
 header 4
 1  1  0  4  4   2.7622308      -6.039  - * - -
 1  4  4   2.8014729      -6.014  - - - -
 TIME: setene
"""


def test_wrong_node_count_is_fatal_unless_asked_to_warn(tmp_path, monkeypatch, caplog):
    from pyRSPthon.run.rspt import NodeCountError, check_rspt_run

    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").write_text(OUT_WITH_WRONG_NODES)
    limits = dict(h_max=3, max_boundary_mismatch=1e-3, max_core_leakage=1e-3)
    with pytest.raises(NodeCountError, match="type 1, energy set 1, l 0.*--warn-node-count"):
        check_rspt_run(**limits)
    with caplog.at_level("WARNING", logger="pyRSPthon.runs.rspt"):
        check_rspt_run(**limits, warn_node_count=True)
    assert "Wrong node count for type 1, energy set 1, l 0" in caplog.text
    caplog.clear()
    # already reported while RSPt ran: not repeated afterwards
    with caplog.at_level("WARNING", logger="pyRSPthon.runs.rspt"):
        check_rspt_run(**limits, warn_node_count=True, node_count_checked=True)
    assert "node count" not in caplog.text


def _out_with_row(row):
    return OUT_WITH_WRONG_NODES.replace(
        " 1  1  0  4  4   2.7622308      -6.039  - * - -\n", row + "\n"
    )


def test_wrong_node_count_on_a_channel_without_basis_functions_warns(
    tmp_path, monkeypatch, caplog
):
    """data_nio: type 1 has set-1 bases for l = 0, 1, 2 only."""
    from pyRSPthon.run.rspt import NodeCountError, check_rspt_run

    monkeypatch.chdir(tmp_path)
    shutil.copy(os.path.join(FIXTURES, "data_nio"), tmp_path / "data")
    limits = dict(h_max=3, max_boundary_mismatch=1e-3, max_core_leakage=1e-3)

    # l = 3: no basis function, a node too many -> only a warning
    (tmp_path / "out").write_text(_out_with_row(" 1  1  3  4  5   0.9000000       1.200  - * - -"))
    with caplog.at_level("WARNING", logger="pyRSPthon.runs.rspt"):
        check_rspt_run(**limits)
    assert "type 1, energy set 1, l 3 (n = 4 expected, the radial function has n = 5)" in caplog.text
    assert "only augments" in caplog.text
    caplog.clear()
    # already reported while RSPt ran: not repeated afterwards
    with caplog.at_level("WARNING", logger="pyRSPthon.runs.rspt"):
        check_rspt_run(**limits, node_count_checked=True)
    assert "node count" not in caplog.text

    # l = 2 is a basis channel: still fatal
    (tmp_path / "out").write_text(_out_with_row(" 1  1  2  3  4   0.9000000       1.200  - * - -"))
    with pytest.raises(NodeCountError, match="type 1, energy set 1, l 2"):
        check_rspt_run(**limits)
    # ... also in the pass after RSPt finished
    with pytest.raises(NodeCountError, match="type 1, energy set 1, l 2"):
        check_rspt_run(**limits, node_count_checked=True)

    # no basis function, but pulled below the window (towards a deeper shell): fatal
    (tmp_path / "out").write_text(_out_with_row(" 1  1  3  5  4  -3.0000000       1.200  - * - -"))
    with pytest.raises(NodeCountError, match="type 1, energy set 1, l 3"):
        check_rspt_run(**limits)

    # without a readable data file every channel counts as a basis channel
    (tmp_path / "data").unlink()
    (tmp_path / "out").write_text(_out_with_row(" 1  1  3  4  5   0.9000000       1.200  - * - -"))
    with pytest.raises(NodeCountError, match="type 1, energy set 1, l 3"):
        check_rspt_run(**limits)


def test_warn_node_count_toml_key_is_known(tmp_path):
    """warn_node_count is a setting of scf, run and relax in pyrspthon.toml."""
    from pyRSPthon.cli import config_cmd
    from pyRSPthon.config import load_config

    toml = tmp_path / "pyrspthon.toml"
    toml.write_text(
        "[scf]\nwarn_node_count = true\n[run]\nwarn_node_count = true\n"
        "[relax]\nwarn_node_count = true\n"
    )
    findings = config_cmd.check(load_config(str(toml)), str(toml))
    assert not [err for _, _, err in findings if err]
    toml.write_text("[scf]\nwarn_node_cnt = true\n")
    findings = config_cmd.check(load_config(str(toml)), str(toml))
    assert [err for _, _, err in findings if err]


def test_boundary_densities_with_spin():
    rows = [
        "1     1  .028204182  .026477954 ... mt",
        ".028204506  .026478909 ... int",
        "2 -.003235920 -.004727691 ... mt",
        "-.003259138 -.004708276 ... int",
    ]
    t, h, d = 0, 0, 0.0
    for row in rows:
        t, h, d = check_boundary_densities(row.split(), t, h, d, 3, 1e-3)
    assert (t, h) == (1, 2)
    with pytest.raises(RuntimeError, match="harmonic 2"):
        t, h, d = check_boundary_densities("2 .01 .02 ... mt".split(), 1, 1, 0.0, 3, 1e-3)
        check_boundary_densities(".01 .05 ... int".split(), t, h, d, 3, 1e-3)
