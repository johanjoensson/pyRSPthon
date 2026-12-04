"""
Collection of functions for running single RSPt steps and checking the output.
"""

import logging
import subprocess
import os
import signal
import time

logger = logging.getLogger("pyRSPthon.runs.rspt")


class RunInterrupted(Exception):
    """Raised by run_rspt when the driver received SIGTERM during an RSPt run."""

    def __init__(self, signame: str):
        super().__init__(f"Received {signame}")
        self.signame = signame


class NodeCountError(RuntimeError):
    """An energy parameter has the wrong number of radial nodes (RSPt's '*')."""


def node_count_message(t, e, l, npr=None, nprt=None):
    found = ""
    if npr is not None and nprt is not None:
        found = f" (n = {npr} expected, the radial function has n = {nprt})"
    return (
        f"Wrong node count for type {t}, energy set {e}, l {l}{found}: RSPt flagged "
        "('*' in 'Energy parameters' in out) that the energy parameter found a "
        "radial solution with the wrong number of nodes, i.e. it lies outside the "
        "energy window of this principal quantum number (a basis channel, or one "
        "pulled down towards a deeper shell). Change the basis (pyrspthon basis, [basis] in "
        "pyrspthon.toml: energy set / iest of this l), or continue anyway with "
        "--warn-node-count (warn_node_count = true)"
    )


def augmentation_node_count_message(t, e, l, npr, nprt):
    return (
        f"Wrong node count for type {t}, energy set {e}, l {l} (n = {npr} "
        f"expected, the radial function has n = {nprt}): set {e} has no l = {l} "
        f"basis function, so this channel only augments the l = {l} part of set "
        f"{e}'s basis functions inside the sphere. Its energy follows the occupied "
        "centre of gravity (iest 0) and lies just above the top of the n window, "
        "which does not affect RSPt (it never uses the node count); in the cases "
        "tested it moved back within a few iterations. "
        f"iest -1 on this channel (set {e}, l {l} in data) keeps it in the window"
    )


def basis_channels(fname: str = "data"):
    """
    The (type, energy set, l) channels that have basis functions, from the
    Bases lists of the data file, or None when the file cannot be read (the
    node-count check then treats every channel as a basis channel).
    """
    from pyRSPthon.datafile.datafile import DataFile

    try:
        datafile = DataFile.read(fname)
    except FileNotFoundError:
        return None
    except Exception as exc:  # unparsable: stay strict, but say so
        logger.warning(
            f"Could not read the bases from {fname} ({exc}); every wrong node "
            "count is treated as one on a basis channel"
        )
        return None
    return {(t.index, b.eset, b.l) for t in datafile.types for b in t.bases}


def check_reset_fields(
    fields: list[str],
    t: int,
    e: int,
    l: int,
    on_wrong="error",
    basis=None,
    warn_augmentation=True,
):
    """
    Check the node reset flag ("npr(mt) .ne. npr"). When it is set on a basis
    channel, or the radial function has fewer nodes than expected: raise
    NodeCountError (on_wrong="error"), log a warning ("warn") or do nothing
    ("ignore"). A channel without basis functions whose radial function has
    a node too many only augments its set inside the sphere: that is logged
    as a warning unless on_wrong is "ignore" or warn_augmentation is False.
    Parameters:
    ===========
    fields: list[str] - all fields for the energy parameters
    t: int            - type
    e: int            - energy set
    l: int            - l quantum number
    on_wrong: str     - "error", "warn" or "ignore"
    basis: set | None - (type, set, l) channels with basis functions
                        (basis_channels); None counts every channel as one
    warn_augmentation: bool - Log the warning for channels without basis
                        functions (False: already reported)
    Returns:
    ========
    t: int            - type checked
    e: int            - energy set checked
    l: int            - l quantum number checked
    """
    # Spin-polarized runs add a spin column (down/up); the up row of a
    # pair repeats neither t, e nor l.
    fields = [f for f in fields if f not in ("up", "down")]
    if len(fields) == 11:
        t = int(fields[0])
        e = int(fields[1])
        l = int(fields[2])
    elif len(fields) == 10:
        e = int(fields[0])
        l = int(fields[1])
    elif len(fields) == 9:
        l = int(fields[0])
    elif len(fields) != 8:
        return t, e, l
    if fields[-3] == "*":
        npr, nprt = int(fields[-8]), int(fields[-7])
        if basis is not None and (t, e, l) not in basis and nprt > npr:
            if warn_augmentation and on_wrong != "ignore":
                logger.warning(augmentation_node_count_message(t, e, l, npr, nprt))
        elif on_wrong == "error":
            raise NodeCountError(node_count_message(t, e, l, npr, nprt))
        elif on_wrong == "warn":
            logger.warning(node_count_message(t, e, l, npr, nprt))
    return t, e, l


def check_fourier_arguments(fields: list[str]):
    """
    Check if the fourier argument is >= 6
    Parameters:
    ===========
    fields: list[str] - fields to check
    """
    if not fields:
        return
    if int(fields[-1]) <= 5:
        raise RuntimeError(
            f"Fourier mesh is not dense enough. Fourier argument is {fields[-1]} for "
            f"MT radius {fields[0]} (6 needed). Use a finer FFT mesh: ft1 ft2 ft3 in "
            "dta/fourier_grid, then make data (and pyrspthon basis apply), or "
            "fourier_grid = [n1, n2, n3] in [structure] / init --fourier-grid"
        )


def check_boundary_densities(
    fields: list[str], t, h, mt_density, h_max, max_boundary_mismatch
):
    """
    Check matching conditions at the boundaries.
    Parameters:
    ===========
    fields: list[str] - fields to check
    t: int  - type
    h: int  - harmonic
    mt_density: float - current MT density
    Returns:
    ========
    t: int - Type checked
    h: int - Harmonics checked
    mt_density: float - MT density to check
    """
    tol = max_boundary_mismatch if h <= h_max else 0.1
    if len(fields) < 2 or fields[-1] not in ("mt", "int"):
        return t, h, mt_density
    values = [v for v in fields[:-1] if v != "..."]
    # Leading integers label the row (t h, or h); the rest are densities,
    # one per spin channel in spin-polarized runs.
    labels = []
    while values and values[0].lstrip("-").isdigit():
        labels.append(int(values.pop(0)))
    densities = [float(v) for v in values]
    if fields[-1] == "mt":
        if len(labels) == 2:
            t, h = labels
        elif len(labels) == 1:
            h = labels[0]
        mt_density = densities
    else:
        reference = mt_density if isinstance(mt_density, list) else [mt_density]
        mismatch = max(
            (abs(m - i) for m, i in zip(reference, densities)), default=0.0
        )
        if mismatch > tol:
            raise RuntimeError(
                f"Fourier mesh is not dense enough. Density mismatch for type {t} harmonic {h} is {mismatch}."
            )
        mt_density = 0
    return t, h, mt_density


def check_core_leakage(fields: list[str], t: int, max_core_leakage: float):
    """
    Check core state leakage
    Parameters:
    ===========
    fields: list[str] - Fields to check
    t: int - type to check
    max_core_leakage: float - maximum allowed core leakage
    """
    leakage = float(fields[-1])
    if leakage > max_core_leakage:
        raise RuntimeError(f"Core leakage for type {t} is large: {leakage} electrons.")


def check_overlapping_muffin_tins(fields: list[str], ta: int):
    """
    Check for overlapping muffin tins
    Arguments:
    ==========
    fields: list[str] - fields to check
    ta: int - type a
    """
    tb = None
    two_s_over_d = None
    if len(fields) == 8:
        ta = int(fields[0])
        tb = int(fields[1])
        two_s_over_d = float(fields[3])
    elif len(fields) == 7:
        tb = int(fields[0])
        two_s_over_d = float(fields[2])
    if two_s_over_d is not None and two_s_over_d > 1.0:
        raise RuntimeError(
            f"Overlapping muffin tin spheres for type {ta} and type {tb}, 2S/d = {two_s_over_d}"
        )
    return ta


# The full line continues "min_{b+R} |b+R-a|, |b+R-a| < 1.1 (min|R|=...)" where
# the min|R| value is system specific, so only match the prefix.
_NEIGHBOR_TABLE_TRIGGER = "Nearest neighbors: min_{b+R}"


def check_rspt_run(
    h_max: int,
    max_boundary_mismatch: float,
    max_core_leakage: float,
    warn_node_count: bool = False,
    node_count_checked: bool = False,
):
    """
    Check an RSPt run for common errors.
    Checks energy reset parameter, look for stars in second column.
    Checks Fourier mesh, check arguments and density match at MT boundary.
    Check core leakage.
    Parameters:
    ===========
    h_max: int - Maximum harmonics to check for fine matching at the MT boundaries (usually 3 or 4)
    max_boundary_mismatch: float - Maximum allowed density mismatch at MT boundary (default 1e-3)
    max_core_leakage: float - Maximum allowed core leakage in electrons (default 1e-3)
    warn_node_count: bool - Only warn about wrong node counts
    node_count_checked: bool - The node counts were already checked while
                         RSPt ran (check_early_fail): skip repeating warnings
    """
    on_wrong = "error"
    if warn_node_count:
        on_wrong = "ignore" if node_count_checked else "warn"
    basis = basis_channels()
    check_overlapping_mt = False
    check_reset = False
    check_fourier = False
    check_boundary = False
    check_core = False
    t = 0
    e = 0
    l = -1
    h = 0
    density = 0.0
    line = ""
    try:
        with open("out", "rt") as f:
            for line in f:
                if "TIME: COUNTN" in line:
                    check_overlapping_mt = False
                if _NEIGHBOR_TABLE_TRIGGER in line:
                    check_overlapping_mt = True
                    for _ in range(2):
                        line = next(f, "")
                if check_overlapping_mt:
                    t = check_overlapping_muffin_tins(line.strip().split(), t)
                if "TIME: setene" in line:
                    check_reset = False
                if "Energy parameters" in line:
                    check_reset = True
                    for _ in range(4):
                        line = next(f, "")
                if check_reset:
                    t, e, l = check_reset_fields(
                        line.strip().split(), t, e, l, on_wrong, basis,
                        warn_augmentation=not node_count_checked,
                    )
                if "Lm    m1    m2    m3" in line:
                    check_fourier = False
                if "Fourier transform parameters" in line:
                    check_fourier = True
                    for _ in range(2):
                        line = next(f, "")
                if check_fourier:
                    check_fourier_arguments(line.strip().split())
                if "TIME: conden" in line:
                    check_boundary = False
                if "Charge densities at boundaries" in line:
                    check_boundary = True
                    for _ in range(2):
                        line = next(f, "")
                if check_boundary:
                    t, h, density = check_boundary_densities(
                        line.strip().split(),
                        t,
                        h,
                        density,
                        h_max,
                        max_boundary_mismatch,
                    )
                if "TIME: CORED" in line:
                    check_core = False
                if "core states" in line:
                    check_core = True
                if check_core and "type:" in line:
                    t = int(line.strip().split()[-1])
                if check_core and "leakage" in line:
                    check_core_leakage(line.strip().split(), t, max_core_leakage)
    except (ValueError, IndexError) as exc:
        raise RuntimeError(
            f"Could not parse the line {line.strip()!r} in 'out' ({exc})"
        ) from exc


def follow_lines(fname: str, proc: subprocess.Popen, poll_interval: float = 0.05):
    """
    Yield complete lines from fname as they are written (like tail -f).
    Stops when proc has exited and no more data is available.
    """
    while not os.path.exists(fname):
        if proc.poll() is not None:
            if not os.path.exists(fname):
                return
            break
        try:
            proc.wait(timeout=poll_interval)
        except subprocess.TimeoutExpired:
            pass
    with open(fname, "rt") as f:
        buf = ""
        while True:
            chunk = f.readline()
            if chunk:
                buf += chunk
                if buf.endswith("\n"):
                    yield buf
                    buf = ""
                continue
            if proc.poll() is not None:
                while True:
                    chunk = f.readline()
                    if not chunk:
                        break
                    buf += chunk
                    if buf.endswith("\n"):
                        yield buf
                        buf = ""
                if buf:
                    yield buf
                return
            try:
                proc.wait(timeout=poll_interval)
            except subprocess.TimeoutExpired:
                pass


def check_early_fail(proc: subprocess.Popen, warn_node_count: bool = False):
    """
    Watch the out file while RSPt is running and fail fast on fatal setup
    errors (energy-parameter reset flags, overlapping muffin tins).
    Returns once the energy-parameter section has been checked (TIME: setene)
    or when the RSPt process exits.
    """
    check_reset = False
    check_overlapping_mt = False
    t = 0
    e = 0
    l = -1
    basis = basis_channels()
    on_wrong = "warn" if warn_node_count else "error"
    lines = follow_lines("out", proc)
    line = ""
    try:
        for line in lines:
            if "TIME: COUNTN" in line:
                check_overlapping_mt = False
            if _NEIGHBOR_TABLE_TRIGGER in line:
                check_overlapping_mt = True
                for _ in range(2):
                    line = next(lines, "")
            if check_overlapping_mt:
                t = check_overlapping_muffin_tins(line.strip().split(), t)

            if "TIME: setene" in line:
                return
            if "Energy parameters" in line:
                check_reset = True
                for _ in range(4):
                    line = next(lines, "")
            if check_reset:
                t, e, l = check_reset_fields(
                    line.strip().split(), t, e, l, on_wrong, basis
                )
    except (ValueError, IndexError) as exc:
        raise RuntimeError(
            f"Could not parse the line {line.strip()!r} in 'out' ({exc})"
        ) from exc


def run_rspt(rspt_binary: list[str], run_prefix: list[str], check_rspt: bool, **kwargs):
    """
    Run one RSPt cycle and check its output.
    Parameters:
    ===========
    rspt_binary: list[str] - The RSPt executable to run (usually ["rspt"])
    run_prefix: list[str]  - Launcher command (ex. ["mpirun", "-n", "64"])
    check_rspt: bool       - Run check_rspt_run on the out file afterwards
    **kwargs               - Arguments passed on to check_rspt_run
    """
    old_handler = signal.getsignal(signal.SIGTERM)
    proc = None
    received = []

    # Forward SIGTERM (e.g. from a batch system hitting its walltime) to RSPt
    # as SIGINT so it can shut down gracefully, and remember it so that the
    # driver stops afterwards instead of starting another RSPt run.
    def handler(signum, _):
        signame = signal.Signals(signum).name
        received.append(signame)
        logger.warning(f"Signal {signame} ({signum}) received; terminating RSPt.")
        if proc is not None:
            proc.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, handler)
    try:
        try:
            os.replace("out", "out_prev")
        except FileNotFoundError:
            pass
        proc = subprocess.Popen(run_prefix + rspt_binary)
        try:
            if check_rspt:
                check_early_fail(proc, kwargs.get("warn_node_count", False))
            returncode = proc.wait()
        except BaseException as exc:
            # A terminal Ctrl-C already reached RSPt through the process
            # group; signalling it a second time makes mpirun force-quit.
            if not isinstance(exc, KeyboardInterrupt):
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)

    if received:
        raise RunInterrupted(received[0])
    if returncode:
        raise RuntimeError(
            f"RSPt command {' '.join(run_prefix + rspt_binary)} failed! "
            f"Return value was {returncode}."
        )
    if check_rspt:
        check_rspt_run(**kwargs, node_count_checked=True)
