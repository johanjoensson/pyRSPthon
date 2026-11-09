import datetime
import os
import re
import stat
import struct
import subprocess
import sys
import textwrap

import pytest

from pyRSPthon.read.sig import read_sig_header
from pyRSPthon.run.report import (
    fmt_duration,
    fmt_target,
    set_style,
    solver_step_line,
)
from pyRSPthon.run.rspt import check_rspt_run
from pyRSPthon.run.runs import (
    init_runs,
    read_convergence,
    read_sigdiff,
    density_produced,
    runs,
)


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


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "fake_rspt.sh"
    script.write_text(FAKE_RSPT)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def run_driver(max_iter=10, fsq_conv=1e-3, max_solver_it=1, save=False):
    return runs(
        ["./fake_rspt.sh"],
        [],
        fsq_conv=fsq_conv,
        e_conv=float("inf"),
        max_iter=max_iter,
        max_solver_it=max_solver_it,
        save=save,
        save_solver_it=False,
        check_rspt=False,
    )


def test_fresh_run_converges(workdir):
    result = run_driver()
    assert result["converged"] and not result["diverged"]
    assert result["it"] == 4  # fsq: 0.1, 0.01, 1e-3, 1e-4 < 1e-3
    assert os.path.exists("pot_last") and os.path.exists("eparm_last")


def test_continuation_without_sig_keeps_state(workdir):
    """Regression: a DFT continuation without sig_last must not be wiped."""
    run_driver()
    state_before = read_convergence()
    result = run_driver(max_iter=2, fsq_conv=1e-12)
    assert os.path.exists("convergence")
    assert result["it"] == state_before.it + 2  # continued, not restarted


def test_fresh_start_requires_pot_and_eparm_together(workdir):
    (workdir / "pot").write_text("only pot")
    with pytest.raises(RuntimeError, match="BOTH pot and eparm"):
        init_runs()


def test_divergence_guard(workdir):
    script = workdir / "fake_rspt.sh"
    script.write_text(
        "#!/bin/bash\nexport LC_ALL=C\n"
        "printf 'x\\nTIME: setene 0.1\\n' > out\n"
        "echo p > pot; echo e > eparm\n"
        "printf ' %15.7e %6d -1.0 100.0 0.5\\n' 9.9e9 1 > convergence\n"
    )
    result = run_driver()
    assert result["diverged"] and not result["converged"]
    assert result["it"] == 1


def test_nan_fsq_counts_as_diverged(workdir):
    (workdir / "fake_rspt.sh").write_text(
        "#!/bin/bash\nprintf 'x\\nTIME: setene 0.1\\n' > out\n"
        "echo p > pot; echo e > eparm\n"
        "echo ' nan 1 -1.0 100.0 0.5' > convergence\n"
    )
    result = run_driver()
    assert result["diverged"] and result["it"] == 1


def test_stopruns_stops_with_summary(workdir):
    (workdir / "stopruns").write_text("1")
    result = run_driver()
    assert result["status"] == "stopped" and not result["converged"]
    assert not os.path.exists("convergence")  # rspt never ran
    assert "STOPPED by abort file 'stopruns'" in (workdir / "runs.info").read_text()


def test_cli_stop_file_exits_3(workdir):
    (workdir / "stop").write_text("")
    result = run_cli(workdir)
    assert result.returncode == 3
    assert "Remove 'stop' before restarting" in result.stdout


# Fake RSPt for real axis DMFT: every call is one solver step and stops before
# the density, except each Nth call (N in dmft_n), which produces a density.
FAKE_RSPT_DMFT = FAKE_RSPT.replace(
    "it=$(",
    """n=$(cat dmft_n)
c=$(( $(cat dmft_count 2>/dev/null || echo 0) + 1 ))
echo $c > dmft_count
echo "sig $c" > sig
if [ $((c % n)) -ne 0 ]; then
    printf 'starting\\nTIME: setene 0.1\\n ***main: Stop before density.\\n' > out
    exit 0
fi
it=$(""",
    1,
)


def use_dmft(workdir, n):
    script = workdir / "fake_rspt.sh"
    script.write_text(FAKE_RSPT_DMFT)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    (workdir / "dmft_n").write_text(str(n))


def test_dmft_converges_with_enough_solver_it(workdir):
    use_dmft(workdir, 3)
    result = run_driver(max_solver_it=5)
    assert result["converged"]
    assert result["it"] == 4  # solver steps do not count as SCF iterations
    assert int((workdir / "dmft_count").read_text()) == 12


def test_dmft_solver_limit_is_not_convergence(workdir):
    """Regression: with a stale converged 'convergence' file, running out of
    solver steps used to be reported as CONVERGED."""
    run_driver()  # DFT run: fsq 1e-4 < 1e-3
    log_before = (workdir / "runsConvgeLog").read_text()
    use_dmft(workdir, 3)
    result = run_driver(max_solver_it=2)
    assert result["status"] == "solver" and result["solver_exhausted"]
    assert not result["converged"]
    assert result["it"] == 4
    assert (workdir / "runsConvgeLog").read_text() == log_before
    # solver progress survives for a restart
    assert (workdir / "sig_last").read_text() == "sig 2\n"
    assert "SOLVER NOT CONVERGED" in (workdir / "runs.info").read_text()
    # a rerun continues the same iteration and now gets its density
    result = run_driver(max_solver_it=2, fsq_conv=1e-30, max_iter=1)
    assert result["it"] == 5


def test_cli_solver_limit_exits_2(workdir):
    use_dmft(workdir, 3)
    result = run_cli(workdir, "--max-solver-it", "2")
    assert result.returncode == 2
    assert "SOLVER NOT CONVERGED" in result.stdout
    assert re.search(r"solver 1/2 .*sigdiff not available", result.stdout)
    assert "solver 2/2" in result.stdout


def test_cli_hyphenated_options_only(workdir):
    use_dmft(workdir, 1)
    assert run_cli(workdir, "--max-solver-it", "2").returncode == 0
    result = run_cli(workdir, "--max_solver_it", "2")
    assert result.returncode == 2 and "unrecognized arguments" in result.stderr


def test_savedir_rotation_does_not_nest(workdir):
    today = datetime.date.today()
    (workdir / f"outdir-{today}").mkdir()
    (workdir / f"outdir-{today}-2").mkdir()  # no -1: used to swallow the move
    run_driver(save=True)
    assert (workdir / f"outdir-{today}-1").is_dir()
    assert not (workdir / f"outdir-{today}-2" / f"outdir-{today}").exists()
    assert (workdir / f"outdir-{today}" / "outdir-1" / "pot").exists()


def test_savedir_reused_on_continuation(workdir):
    today = datetime.date.today()
    run_driver(max_iter=1, fsq_conv=1e-12, save=True)
    run_driver(max_iter=1, fsq_conv=1e-12, save=True)
    assert (workdir / f"outdir-{today}" / "outdir-1").is_dir()
    assert (workdir / f"outdir-{today}" / "outdir-2").is_dir()
    assert not (workdir / f"outdir-{today}-1").exists()


def test_check_rspt_run_tolerates_truncated_out(workdir):
    (workdir / "out").write_text(" Energy parameters\n")
    check_rspt_run(3, 1e-3, 1e-3)  # used to raise StopIteration


def test_check_rspt_run_reports_unparsable_line(workdir):
    (workdir / "out").write_text(
        " Charge densities at boundaries\nx\ny\n 1 2 abc 0.5 mt\n"
    )
    with pytest.raises(RuntimeError, match="Could not parse"):
        check_rspt_run(3, 1e-3, 1e-3)


def test_malformed_convergence_file(workdir):
    (workdir / "convergence").write_text("garbage\n")
    with pytest.raises(RuntimeError, match="Could not parse the 'convergence'"):
        read_convergence()


def test_second_run_logs_to_its_own_directory(workdir, tmp_path_factory, monkeypatch):
    run_driver()
    other = tmp_path_factory.mktemp("other")
    for name in ("fake_rspt.sh",):
        (other / name).write_text((workdir / name).read_text())
        (other / name).chmod(0o755)
    monkeypatch.chdir(other)
    run_driver()
    assert "CONVERGED" in (other / "runs.info").read_text()


def test_failing_rspt_raises(workdir):
    (workdir / "fake_rspt.sh").write_text("#!/bin/bash\nexit 3\n")
    with pytest.raises(RuntimeError, match="Return value was 3"):
        run_driver()


# dmft_hist as written by green_cycle.F90 (format '( 1x,a,2f12.8,2l3)')
DMFT_HIST = textwrap.dedent(
    """\
     Total it, Solver it =            3           0  T
     Chemical potential  =       0.7597360440408369  T  F
     Number of electrons =      47.9995654532072962  F
     Sigdiff (mats/real) =   0.10000000  0.90000000  F  F
     Total it, Solver it =            4           0  T
     Sigdiff (mats/real) =   0.00000000  0.24721384  T  F
    """
)


def write_sig(path, sigdiff_mats=0.0, sigdiff_real=0.40542140, version=7):
    """Write a sig file header as selfenergy_write (green_selfenergy.F90) does:
    Fortran unformatted sequential records with 4-byte length markers."""
    rec1 = struct.pack("<iii", 4, version, 4)
    header = struct.pack(
        "<2id2i3di4d3i",
        1,  # line0 (number of clusters)
        2048,  # n0 (matsubara mesh)
        0.0025,  # t0 (temperature)
        3001,  # emeshsize0
        1501,  # nfermi0
        6.667e-4,  # emeshdiff0
        0.6975,  # green_mu
        0.6975,  # green_mu_old
        0,  # hsig_updated
        24.0,  # nel_old
        24.0,  # nel
        sigdiff_mats,
        sigdiff_real,
        0,  # sig_green_mu
        0,  # sig_gave_lda_mats
        0,  # sig_gave_lda_real
    )
    rec2 = struct.pack("<i", len(header)) + header + struct.pack("<i", len(header))
    path.write_bytes(rec1 + rec2)


def test_read_sig_header(tmp_path):
    write_sig(tmp_path / "sig")
    header = read_sig_header(tmp_path / "sig")
    assert header.version == 7
    assert header.nmats == 2048
    assert header.temperature == 0.0025
    assert header.sigdiff_mats == 0.0
    assert header.sigdiff_real == 0.40542140
    assert header.sig_green_mu is False


def test_read_sig_header_rejects_bad_files(tmp_path):
    assert read_sig_header(tmp_path / "sig") is None  # missing
    write_sig(tmp_path / "sig", version=6)  # too old for sigdiff_real
    assert read_sig_header(tmp_path / "sig") is None
    write_sig(tmp_path / "sig")
    truncated = (tmp_path / "sig").read_bytes()[:40]
    (tmp_path / "sig").write_bytes(truncated)
    assert read_sig_header(tmp_path / "sig") is None
    (tmp_path / "sig").write_text("not a sig file, much longer than a header")
    assert read_sig_header(tmp_path / "sig") is None


def test_read_sigdiff_takes_last_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dmft_hist").write_text(DMFT_HIST)
    assert read_sigdiff() == (0.0, 0.24721384, True, False)


def test_read_sigdiff_prefers_sig_header(tmp_path, monkeypatch):
    """Regression: after a real-axis solver run the fresh sigdiff_real is only
    in the sig header; the dmft_hist lines still describe the self-energy the
    run started from (0/T on a fresh start)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dmft_hist").write_text(
        " Sigdiff (mats/real) =   0.00000000  0.00000000  T  T\n"
    )
    write_sig(tmp_path / "sig")
    (tmp_path / "green.inp").write_text("convergency\n 1e-6 1e-3 999 1\n")
    assert read_sigdiff() == (0.0, 0.40542140, True, False)
    # without green.inp the flags use RSPt's default sigma_acc = 1e-4
    (tmp_path / "green.inp").unlink()
    write_sig(tmp_path / "sig", sigdiff_mats=5e-4)
    assert read_sigdiff() == (5e-4, 0.40542140, False, False)
    # a pre-version-7 sig file has no sigdiff_real: fall back to dmft_hist
    write_sig(tmp_path / "sig", version=6)
    assert read_sigdiff() == (0.0, 0.0, True, True)


def test_read_sigdiff_missing_or_garbled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert read_sigdiff() is None  # no dmft_hist at all (plain DFT run)
    (tmp_path / "dmft_hist").write_text(
        " Sigdiff (mats/real) = ************  0.24721384  T  F\n"
    )
    assert read_sigdiff() is None
    (tmp_path / "dmft_hist").write_text(
        DMFT_HIST + " Sigdiff (mats/real) = ************  0.2  T  F\n"
    )
    assert read_sigdiff() == (0.0, 0.24721384, True, False)  # garbled tail skipped


def test_density_produced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").write_text("stuff\n ***main: Stop before density.\n")
    assert density_produced() is False
    (tmp_path / "out").write_text("no stop line here\n")
    assert density_produced() is True
    (tmp_path / "out").unlink()
    with pytest.raises(RuntimeError, match="'out'"):
        density_produced()


def test_solver_step_line():
    set_style(False)
    text, _ = solver_step_line(3, 99, (0.1, 2.5e-3, False, False), 1e-4, 724)
    assert text.startswith(" solver 3/99")
    assert "matsubara 1.000e-01 no" in text and "real 2.500e-03 no" in text
    assert "(target 1.000e-04)" in text and text.endswith("12m 04s")
    assert "sigdiff not available" in solver_step_line(1, 2, None, 1e-4, 1)[0]


def test_fmt_duration():
    assert fmt_duration(5.4) == "5.4s"
    assert fmt_duration(42) == "42s"
    assert fmt_duration(83) == "1m 23s"
    assert fmt_duration(7500) == "2h 05m"
    assert fmt_duration(59.6) == "1m 00s"
    assert fmt_duration(9.96) == "10s"


def test_fmt_target():
    set_style(False)
    assert fmt_target(1e-9) == "1.0e-09"
    assert fmt_target(float("inf")) == "-"


ANSI_RE = re.compile("\x1b\\[")
ROW_RE = re.compile(r"^\s+\d+\s+\d\.\d{3}e[-+]\d\d\s")


def run_cli(workdir, *flags):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pyRSPthon.cli.py_runs",
            "./fake_rspt.sh",
            "-f",
            "1e-3",
            "-i",
            "10",
            "--no-check-rspt",
            *flags,
        ],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_output_normal(workdir):
    result = run_cli(workdir)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    # non-TTY stdout => plain ASCII, no escape codes
    assert not ANSI_RE.search(out)
    assert "SCF driver" in out
    assert "fresh start" in out
    rows = [line for line in out.splitlines() if ROW_RE.match(line)]
    assert len(rows) == 4  # fsq 0.1, 0.01, 1e-3, 1e-4 < 1e-3
    assert "CONVERGED after 4 iterations (4 this run)" in out
    info = (workdir / "runs.info").read_text()
    assert not ANSI_RE.search(info)
    assert "CONVERGED" in info


def test_cli_output_quiet(workdir):
    result = run_cli(workdir, "-q")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "SCF driver" not in out
    assert not any(ROW_RE.match(line) for line in out.splitlines())
    assert "CONVERGED" in out


def test_cli_output_verbose(workdir):
    result = run_cli(workdir, "-v")
    assert result.returncode == 0, result.stderr
    assert "rspt took" in result.stdout
    assert re.search(r"check\s+fsq \d\.\d{3}e[-+]\d\d < ", result.stdout)


BROKEN_GREEN = "mixing\n5 0.15\n"


def test_broken_green_inp_aborts_before_running(workdir):
    (workdir / "green.inp").write_text(BROKEN_GREEN)
    with pytest.raises(RuntimeError, match="verification found"):
        run_driver()
    assert not os.path.exists("convergence")  # rspt never ran


def test_no_verify_skips_green_check(workdir):
    (workdir / "green.inp").write_text(BROKEN_GREEN)
    result = run_cli(workdir, "--no-verify")
    assert result.returncode == 0, result.stderr


def test_cli_broken_green_inp_exits_1(workdir):
    (workdir / "green.inp").write_text(BROKEN_GREEN)
    result = run_cli(workdir)
    assert result.returncode == 1
    assert "unknown mix_method" in result.stdout + result.stderr


def test_cli_not_converged_summary(workdir):
    result = run_cli(workdir, "-f", "1e-30", "-i", "2")
    assert result.returncode == 2
    assert "NOT CONVERGED after 2 iterations (2 this run) [max iter = 2]" in (
        result.stdout
    )
