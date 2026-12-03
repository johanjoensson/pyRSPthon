import shutil
import os
import datetime
import glob
import logging
import math
import sys
import time
from dataclasses import dataclass

from . import report
from . import run_rspt
from .rspt import RunInterrupted

logger = logging.getLogger("pyRSPthon.runs")

start_files = ["pot", "eparm"]
# Files for continuing an RSPt run
last_files = start_files + ["sig"]
# Files used for mixing
jacob_files = ["jacob1", "jacob2"]

# Same divergence guard as the original runs.c (FSQMAX)
FSQ_MAX = 1.0e8

# Abort files: "stopruns" is what the original runs.c reads, "stop" is kept
# for backwards compatibility with earlier versions of this driver.
STOP_FILES = ("stop", "stopruns")


@dataclass
class RunState:
    """Convergence state of an SCF run."""

    fsq: float = float("inf")
    etot: float = float("inf")
    it: int = 0
    ucvol: float = float("nan")
    efermi: float = float("nan")


def setup_logging(verbosity: int = 0):
    """
    Log to the console (stdout) and to runs.info in the current directory.
    Handlers are rebuilt on every call so they always follow the current
    working directory. Safe to call more than once.
    verbosity: -1 = summary only, 0 = per-iteration progress, 1 = debug detail.
    The runs.info file always gets everything.
    """
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    styled = report.detect_style()
    report.set_style(styled)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    console = logging.StreamHandler(sys.stdout)
    logfile = logging.FileHandler("runs.info", encoding="utf-8")
    logfile.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    if verbosity < 0:
        console.setLevel(report.SUMMARY)
    elif verbosity == 0:
        console.setLevel(logging.INFO)
    else:
        console.setLevel(logging.DEBUG)
    console.setFormatter(report.ConsoleFormatter(styled))
    logger.addHandler(console)
    logger.addHandler(logfile)


def log_to_file(message, level=logging.ERROR):
    """Write a message to runs.info only (the caller reports it on the console)."""
    record = logger.makeRecord(logger.name, level, __file__, 0, message, (), None)
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)


def _emit(lines, level=logging.INFO):
    """Log a report block of (text, color) pairs."""
    for text, color in lines:
        logger.log(level, text, extra={"color": color})


def read_convergence():
    """
    Read data from the convergence file (written by RSPt each cycle;
    single line: fsq  iteration  etotal  unit-cell-volume  fermi-energy).
    Returns:
    ========
    RunState
    Raises:
    =======
    FileNotFoundError if the convergence file does not exist.
    RuntimeError if it cannot be parsed.
    """
    with open("convergence", "rt") as f:
        fields = f.readline().split()
    try:
        return RunState(
            fsq=float(fields[0]),
            it=int(fields[1]),
            etot=float(fields[2]),
            ucvol=float(fields[3]),
            efermi=float(fields[4]),
        )
    except (IndexError, ValueError) as exc:
        raise RuntimeError(
            f"Could not parse the 'convergence' file (line: {' '.join(fields)!r}): {exc}"
        ) from exc


def _convergence_stamp():
    """Identify the current convergence file (content and mtime), None if absent."""
    try:
        with open("convergence", "rt") as f:
            text = f.read()
        return text, os.stat("convergence").st_mtime_ns
    except FileNotFoundError:
        return None


def init_runs(notes: list | None = None) -> RunState:
    """
    Prepare the working directory for an SCF run.

    If a convergence file exists this is a continuation: restore the state
    files (pot, eparm, sig) from their *_last backups where those exist, and
    keep the convergence data. Existing state is never deleted in this path.

    Without a convergence file, start fresh: remove leftover *_last, jacob*
    files, and require pot/eparm to be present either both or neither.

    notes: optional list that receives messages about removed files, so the
    caller can log them after the run header (they are logged directly
    otherwise).

    Returns:
    ========
    RunState - state from the last iteration (defaults if starting fresh)
    """
    def note(message):
        if notes is None:
            logger.info(message)
        else:
            notes.append(message)

    try:
        state = read_convergence()
    except FileNotFoundError:
        # Fresh start: clear leftovers from any previous run
        for file in last_files:
            if os.path.exists(f"{file}_last"):
                note(f"Removing {file}_last")
                os.remove(f"{file}_last")
        for file in jacob_files:
            if os.path.exists(file):
                note(f"Removing {file}")
                os.remove(file)
        # Ensure we have either both pot and eparm, or neither
        if not all(os.path.exists(file) for file in start_files) and any(
            os.path.exists(file) for file in start_files
        ):
            present = tuple(file for file in start_files if os.path.exists(file))
            raise RuntimeError(
                "To start a SCF calculation we need either BOTH pot and eparm, "
                "or NEITHER pot nor eparm.\n"
                f"The following files are present: {present}"
            )
        return RunState()

    # Continuation: restore state files from their _last backups where present.
    # sig_last only exists for DMFT runs; its absence is not an error.
    for file in last_files:
        if os.path.exists(f"{file}_last"):
            shutil.copy(f"{file}_last", file)
    return state


def _free_suffix(path):
    """First path of the form <path>-N (N = 1, 2, ...) that does not exist."""
    n = 1
    while os.path.exists(f"{path}-{n}"):
        n += 1
    return f"{path}-{n}"


def setup_savedir(rotate: bool = True):
    """
    Name the folder that collects the data of each iteration.
    rotate: move an already existing folder out of the way (fresh start). On a
    continuation the existing folder is reused so one calculation is not split
    over several folders.
    Returns:
    ========
    savedir: str - Path to the folder for saving data
    """
    savedir = f"outdir-{datetime.date.today()}"
    if rotate and os.path.exists(savedir):
        shutil.move(savedir, _free_suffix(savedir))
    return savedir


def converged(fsq, delta_e, fsq_conv, e_conv):
    """
    Check if the DFT calculation is converged.
    Parameters:
    ===========
    fsq: FSQ from the last iteration
    delta_e: Change in total energy from last iteration
    fsq_conv: convergence limit for fsq
    e_conv: convergence limit for delta_e
    Returns:
    ========
    True  - if fsq is below fsq_conv and delta_e is below e_conv
    False - otherwise
    """
    check = report.convergence_check(fsq, delta_e, fsq_conv, e_conv)
    if check is not None:
        _emit([check], level=logging.DEBUG)
    return fsq < fsq_conv and delta_e < e_conv


def stop_requested():
    """
    Check the abort files ("stopruns" as in the original runs, and "stop").
    A stop file requests an abort if it is empty or holds a positive integer.
    """
    for stop_file in STOP_FILES:
        if not os.path.exists(stop_file):
            continue
        with open(stop_file, "rt") as f:
            content = f.read().split()
        try:
            if not content or int(content[0]) > 0:
                return stop_file
        except ValueError:
            return stop_file
    return None


# RSPt's fallback when green.inp gives no sigma_acc (green_init.F90)
SIGMA_ACC_DEFAULT = 1e-4


def read_sigma_acc(greeninp_file="green.inp"):
    """
    Read sigma_acc (the self-energy convergence criterion) from green.inp.
    Falls back to RSPt's default when the file or the convergency block is
    missing or unparseable.
    """
    from ..read.greeninp import parse_green_inp

    try:
        green, _ = parse_green_inp(greeninp_file)
    except OSError:
        return SIGMA_ACC_DEFAULT
    if green.convergency is None:
        return SIGMA_ACC_DEFAULT
    return green.convergency[0][1]


def read_sigdiff(hist_file="dmft_hist", sig_file="sig", sigma_acc=None):
    """
    Read the last self-energy difference reported by RSPt.

    The header of the binary sig file is the authoritative source: it is
    updated by mix_sigma right after every solver run. In particular the
    real-axis solvers run in the spectrum loop (green_spectrum.F90), after
    the last 'Sigdiff (mats/real)' line of dmft_hist was written; those
    dmft_hist lines echo the sigdiff stored in the sig header by the
    *previous* RSPt run (green_cycle.F90 via selfenergy_read), so they lag
    one invocation behind. The convergence flags are |sigdiff| <= sigma_acc
    with sigma_acc from green.inp. The similar line in 'out' is only printed
    with 'verbose Selfenergy' and its logicals mean something else
    (sig_gave_lda).

    dmft_hist is kept as a fallback for sig files older than version 7,
    which do not store sigdiff_real.

    sigma_acc: convergence threshold; read from green.inp when not given.

    Returns (sigdiff_mats, sigdiff_real, mats_conv, real_conv), or None if
    neither source is available.
    """
    from ..read.sig import read_sig_header

    header = read_sig_header(sig_file)
    if header is not None:
        if sigma_acc is None:
            sigma_acc = read_sigma_acc()
        return (
            header.sigdiff_mats,
            header.sigdiff_real,
            abs(header.sigdiff_mats) <= sigma_acc,
            abs(header.sigdiff_real) <= sigma_acc,
        )
    result = None
    try:
        with open(hist_file, "rt") as f:
            for line in f:
                if "Sigdiff (mats/real)" not in line:
                    continue
                tmp = line.partition("=")[2].split()
                try:
                    result = (
                        float(tmp[0]),
                        float(tmp[1]),
                        tmp[2] == "T",
                        tmp[3] == "T",
                    )
                except (IndexError, ValueError):
                    continue
    except OSError:
        return None
    return result


def density_produced():
    """
    Check whether the last RSPt run produced a new density.
    Returns:
    ========
    False - if RSPt stopped before the density ("Stop before density."), which
            is what the DMFT solvers do until the self-energy has converged
    True  - otherwise
    """
    try:
        with open("out", "rt") as f:
            stopped = any("Stop before density." in line for line in f)
    except FileNotFoundError:
        raise RuntimeError("RSPt did not write an 'out' file") from None
    return not stopped


def save_solver(solver_it):
    """
    Save data produced by the DMFT solver.
    """
    solver_dir = f"solver-it-{solver_it}"
    os.makedirs(solver_dir, exist_ok=True)
    shutil.copy("out", f"{solver_dir}/")
    for outfile in glob.glob("*.out"):
        if "slurm" in outfile:
            continue
        shutil.copy(outfile, solver_dir)
    for outfile in glob.glob("cthyb-*.log"):
        shutil.copy(outfile, solver_dir)
    if os.path.exists("sig"):
        shutil.copy("sig", solver_dir)
    for datfile in glob.glob("*.dat"):
        shutil.copy(datfile, solver_dir)


def save_it(savedir, it):
    """
    Save data produced in this run of RSPt
    """
    savedir_it = f"{savedir}/outdir-{it}"
    if os.path.exists(savedir_it):
        shutil.move(savedir_it, _free_suffix(savedir_it))
    os.makedirs(savedir_it)
    shutil.copy("out", savedir_it)
    shutil.copy("pot", savedir_it)
    shutil.copy("eparm", savedir_it)
    if os.path.exists("sig"):
        shutil.copy("sig", savedir_it)
    band_files = glob.glob("*band*.data") + glob.glob("*band*.gpi")
    if band_files:
        os.makedirs(f"{savedir_it}/band", exist_ok=True)
        for bandfile in band_files:
            shutil.move(bandfile, f"{savedir_it}/band")
    if len(glob.glob("*dos*.dat")) > 0:
        os.makedirs(f"{savedir_it}/dos", exist_ok=True)
        for dosfile in glob.glob("*dos*.dat"):
            shutil.move(dosfile, f"{savedir_it}/dos")
    if (len(glob.glob("real-*.dat")) + len(glob.glob("imag-*.dat"))) > 0:
        os.makedirs(f"{savedir_it}/dat", exist_ok=True)
        for datfile in glob.glob("real-*.dat") + glob.glob("imag-*.dat"):
            shutil.move(datfile, f"{savedir_it}/dat")
    for hdffile in glob.glob("*.h5"):
        shutil.move(hdffile, savedir_it)
    for solverdir in glob.glob("solver-it*"):
        shutil.move(solverdir, savedir_it)


def backup_sig():
    """
    Copy sig to sig_last. Done after every RSPt run that stopped before the
    density, so a restart keeps the solver progress of the current iteration.
    """
    if os.path.exists("sig"):
        shutil.copy("sig", "sig_last")


def backup_state_files():
    """
    Copy the current state files to their *_last backups.
    """
    if os.path.exists("out"):
        shutil.copy("out", "out_last")
    shutil.copy("pot", "pot_last")
    shutil.copy("eparm", "eparm_last")
    backup_sig()


def log_convergence_step(fsq, etot, delta_e):
    """
    Append one iteration to runsConvgeLog (same role as in the original runs).
    """
    with open("runsConvgeLog", "a") as f:
        f.write(f" {fsq:15.8e} {etot:.10f} {delta_e:15.8e}\n")


def check_inputs():
    """
    Before the first RSPt call: setups RSPt would stop on (preflight),
    then green.inp. Raises RuntimeError; --no-verify skips both.
    """
    from .preflight import preflight

    problems = preflight(".")
    if problems:
        raise RuntimeError(
            "RSPt would not run here:\n  - " + "\n  - ".join(problems)
            + "\n(--no-verify skips these checks)"
        )
    verify_green_inputs()


def verify_green_inputs():
    """
    Verify green.inp (and any green.inp-* iteration variants) before running.
    Findings are logged; errors raise RuntimeError so the run aborts before
    the first RSPt call. A failure of the verifier itself never blocks a run.
    """
    from ..read.greeninp import ERROR as V_ERROR, WARNING as V_WARNING
    from ..verify import verify_green

    files = sorted(
        fname
        for fname in glob.glob("green.inp*")
        if fname == "green.inp" or fname.startswith("green.inp-")
    )
    n_errors = 0
    for fname in files:
        try:
            findings = verify_green(".", fname)
        except Exception as exc:
            logger.warning(f"Could not verify {fname}: {exc}")
            continue
        for finding in findings:
            level = {V_ERROR: logging.ERROR, V_WARNING: logging.WARNING}.get(
                finding.level, logging.DEBUG
            )
            logger.log(level, f"{fname}: {finding}")
        n_errors += sum(finding.level == V_ERROR for finding in findings)
    if n_errors:
        raise RuntimeError(
            f"green.inp verification found {n_errors} error(s) that would "
            "stop or corrupt the run; fix them or rerun with --no-verify"
        )


def runs(
    rspt_binary: list[str],
    run_prefix: list[str],
    fsq_conv: float,
    e_conv: float,
    max_iter: int,
    max_solver_it: int,
    save: bool,
    save_solver_it: bool,
    verbosity: int = 0,
    verify_inputs: bool = True,
    check_rspt: bool = True,
    h_max: int = 3,
    max_boundary_mismatch: float = 1e-3,
    max_core_leakage: float = 1e-3,
    warn_node_count: bool = False,
):
    """
    Run RSPt iterations until convergence is achieved.
    Parameters:
    ===========
    rspt_binary: list[str] - The RSPt executable to run (usually ["rspt"])
    run_prefix: list[str]  - Launcher command (ex. ["mpirun", "-n", "64"])
    fsq_conv: float  - convergence criteria for FSQ
    e_conv: float    - convergence criteria for total energy
    max_iter: int    - Maximum number of SCF iterations (new densities) to run
    max_solver_it: int - Maximum number of RSPt runs per SCF iteration. Real
                       axis DMFT solvers do one solver step per RSPt run, and
                       RSPt stops before the density until the self-energy has
                       converged, so this must be large for them.
    save: bool      - Save data at each SCF iteration
    save_solver_it  - Save data at each solver iteration
    verbosity: int  - Console detail: -1 summary only, 0 progress, 1 debug
    verify_inputs: bool - Verify green.inp before the first iteration
    check_rspt: bool - Check the RSPt output for common problems
    h_max, max_boundary_mismatch, max_core_leakage - limits for the output checks
    warn_node_count: bool - Only warn when an energy parameter has the wrong
                     number of nodes (an error by default)

    Returns:
    ========
    dict with keys:
      converged: bool  - whether the SCF cycle converged
      diverged: bool   - whether fsq exceeded the divergence guard
      solver_exhausted: bool - max_solver_it RSPt runs ended before the density
      status: str      - converged, diverged, not-converged, solver, stopped
                         or interrupted
      fsq: float       - final fsq
      delta_e: float   - final change in total energy
      etot: float      - final total energy
      it: int          - number of the last completed iteration
    Raises:
    =======
    RuntimeError on errors; KeyboardInterrupt after the summary on Ctrl-C.
    """
    if max_solver_it < 1:
        raise RuntimeError("--max-solver-it must be at least 1")
    setup_logging(verbosity)
    try:
        return _runs(
            rspt_binary,
            run_prefix,
            fsq_conv,
            e_conv,
            max_iter,
            max_solver_it,
            save,
            save_solver_it,
            verify_inputs,
            dict(
                check_rspt=check_rspt,
                h_max=h_max,
                max_boundary_mismatch=max_boundary_mismatch,
                max_core_leakage=max_core_leakage,
                warn_node_count=warn_node_count,
            ),
        )
    except RuntimeError as err:
        log_to_file(f"Error: {err}")
        raise


def _runs(
    rspt_binary,
    run_prefix,
    fsq_conv,
    e_conv,
    max_iter,
    max_solver_it,
    save,
    save_solver_it,
    verify_inputs,
    check_kwargs,
):
    t_start = time.perf_counter()
    save = save or save_solver_it
    notes = []
    state = init_runs(notes)
    savedir = setup_savedir(rotate=state.it == 0) if save else None
    run_command = " ".join(run_prefix + rspt_binary)
    mode = (
        "fresh start"
        if state.it == 0
        else f"continuation (from iteration {state.it})"
    )
    _emit(
        report.header_block(
            mode=mode,
            command=run_command,
            fsq_conv=fsq_conv,
            e_conv=e_conv,
            max_iter=max_iter,
            max_solver_it=max_solver_it,
            saving=savedir if save else "off",
            started=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
    )
    for note in notes:
        logger.info(f"   {note}")
    if state.it != 0:
        logger.debug(
            f"   previous fsq {state.fsq:.3e}, etot {state.etot:.10f} Ry"
        )
    settings = ", ".join(f"{key} = {value}" for key, value in check_kwargs.items())
    logger.debug(f"   settings {settings}")
    with open("hist", "a") as f:
        f.write(f"run command: {run_command}\n")
    if verify_inputs:
        check_inputs()

    fsq = state.fsq
    last_e = state.etot
    etot = state.etot
    # Always run at least one new iteration before declaring convergence;
    # the energy difference is unknown until we have a new total energy.
    delta_e = float("inf")
    status = None  # why the loop ended early; None = decided by the criteria
    detail = ""
    it = state.it
    performed = 0
    invocations = 0
    table_started = False
    warned_single_solver_it = False
    is_converged = False
    try:
        while (
            not (is_converged := converged(fsq, delta_e, fsq_conv, e_conv))
            and performed < max_iter
        ):
            next_it = it + 1
            t_iter = time.perf_counter()
            if os.path.exists(f"green.inp-{next_it}"):
                shutil.copy(f"green.inp-{next_it}", "green.inp")
            stamp = _convergence_stamp()

            produced = False
            for i in range(1, max_solver_it + 1):
                stop_file = stop_requested()
                if stop_file is not None:
                    status, detail = "stopped", stop_file
                    break
                if os.path.exists(f"green.inp-{next_it}-{i}"):
                    shutil.copy(f"green.inp-{next_it}-{i}", "green.inp")
                t_rspt = time.perf_counter()
                try:
                    run_rspt(rspt_binary, run_prefix, **check_kwargs)
                except RunInterrupted as err:
                    status, detail = "interrupted", err.signame
                    break
                t_rspt = time.perf_counter() - t_rspt
                invocations += 1

                if density_produced():
                    produced = True
                    _emit(
                        [report.rspt_time_line(t_rspt, i, max_solver_it)],
                        level=logging.DEBUG,
                    )
                    break
                # RSPt stopped before the density: keep the solver progress.
                backup_sig()
                sigma_acc = read_sigma_acc()
                _emit(
                    [
                        report.solver_step_line(
                            i,
                            max_solver_it,
                            read_sigdiff(sigma_acc=sigma_acc),
                            sigma_acc,
                            t_rspt,
                        )
                    ]
                )
                if max_solver_it == 1 and not warned_single_solver_it:
                    warned_single_solver_it = True
                    logger.warning(
                        "RSPt stopped before the density with --max-solver-it 1; "
                        "real axis solvers need a larger value."
                    )
                if save_solver_it:
                    save_solver(i)
            if status is not None:
                break
            if not produced:
                # No new density: nothing to test for convergence.
                status = "solver"
                break

            it = next_it
            performed += 1
            new_stamp = _convergence_stamp()
            if new_stamp is None or new_stamp == stamp:
                raise RuntimeError(
                    "RSPt produced a density but did not write a new "
                    "'convergence' file; cannot check convergence."
                )
            backup_state_files()
            if save:
                save_it(savedir, it)
            t_iter = time.perf_counter() - t_iter
            new_state = read_convergence()
            fsq = new_state.fsq
            etot = new_state.etot
            delta_e = abs(last_e - etot)
            last_e = etot
            log_convergence_step(fsq, etot, delta_e)
            if not table_started:
                _emit(report.table_header())
                table_started = True
            _emit([report.iteration_row(it, fsq, etot, delta_e, t_iter)])
            if not math.isfinite(fsq) or fsq > FSQ_MAX:
                status = "diverged"
                logger.error(
                    f"SCF cycle diverged: fsq = {fsq:.3e} > {FSQ_MAX:.1e}. Stopping."
                )
                break
    except KeyboardInterrupt:
        status, detail = "interrupted", "Ctrl-C"
        interrupted_by_user = True
    else:
        interrupted_by_user = False

    if status is None:
        status = "converged" if is_converged else "not-converged"
    _emit(
        report.summary_block(
            status=status,
            fsq=fsq,
            delta_e=delta_e,
            etot=etot,
            fsq_conv=fsq_conv,
            e_conv=e_conv,
            it=it,
            performed=performed,
            max_iter=max_iter,
            max_solver_it=max_solver_it,
            invocations=invocations,
            elapsed=time.perf_counter() - t_start,
            detail=detail,
        ),
        level=report.SUMMARY,
    )
    logger.debug("Full log in runs.info, per-iteration convergence in runsConvgeLog")
    if interrupted_by_user:
        raise KeyboardInterrupt

    return dict(
        converged=status == "converged",
        diverged=status == "diverged",
        solver_exhausted=status == "solver",
        status=status,
        fsq=fsq,
        delta_e=delta_e,
        etot=etot,
        it=it,
    )
