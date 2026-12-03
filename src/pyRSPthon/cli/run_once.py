"""
Run RSPt once, e.g. for post-processing (DOS, bands, fatbands, spectral
functions). Set up data (prnt flags) and green.inp yourself; this command
does not change them.
"""

import os
import shutil
import sys

from pyRSPthon import config
from pyRSPthon.cli import _app
from pyRSPthon.cli.py_runs import (
    add_check_arguments,
    add_launcher_arguments,
    add_verbosity_arguments,
)

EPILOG = (
    "exit codes: 0 success, 1 error (RSPt failed, failed output check or\n"
    "interrupted by SIGTERM), 130 interrupted with Ctrl-C\n"
    "\n"
    "Use --keep-density for post-processing runs that must not disturb a\n"
    "converged SCF: the density/potential files are restored afterwards."
)

# Files holding the self-consistent state that a post-processing run should
# not change.
STATE_FILES = ("pot", "eparm", "sig")


def add_arguments(parser):
    add_launcher_arguments(parser)
    add_check_arguments(parser)
    group = parser.add_argument_group("Run Options")
    group.add_argument(
        "--keep-density",
        action="store_true",
        help=f"Restore {', '.join(STATE_FILES)} (those present) after the run, "
        "so it does not change the self-consistent state",
    )
    add_verbosity_arguments(group)


SECTION = "run"


def config_table(cfg):
    return config.section(cfg, "run", launcher=True)


def run_once(
    runcommand,
    run_prefix="",
    check_rspt=True,
    verify_inputs=True,
    keep_density=False,
    h_max=3,
    max_boundary_mismatch=1e-3,
    max_core_leakage=1e-3,
    warn_node_count=False,
    verbosity=0,
):
    """
    Run RSPt once in the current directory. Raises RuntimeError (or
    RunInterrupted) when RSPt or the output checks fail.
    """
    import importlib

    R = importlib.import_module("pyRSPthon.run.runs")
    from pyRSPthon.run.binaries import resolve_command
    from pyRSPthon.run.rspt import run_rspt

    R.setup_logging(verbosity)
    exe, prefix = resolve_command(runcommand, run_prefix)
    if verify_inputs:
        R.check_inputs()

    saved = {}
    if keep_density:
        for name in STATE_FILES:
            if os.path.exists(name):
                saved[name] = f"{name}.pyrspthon-keep"
                shutil.copy2(name, saved[name])
                R.logger.debug(f"Saved {name} -> {saved[name]}")
    try:
        R.logger.info(f"Running {' '.join(prefix + [exe])}")
        run_rspt(
            [exe],
            prefix,
            check_rspt,
            h_max=h_max,
            max_boundary_mismatch=max_boundary_mismatch,
            max_core_leakage=max_core_leakage,
            warn_node_count=warn_node_count,
        )
        R.logger.info("RSPt finished")
    finally:
        for name, backup in saved.items():
            os.replace(backup, name)
            R.logger.debug(f"Restored {name}")
        if saved:
            R.logger.info(f"Restored {', '.join(saved)}")


def run(args):
    from pyRSPthon.run.rspt import RunInterrupted

    kwargs = _app.command_args(args, "directory")
    try:
        os.chdir(args.directory)
        run_once(**kwargs)
    except (RuntimeError, OSError, RunInterrupted) as err:
        _app.error(err)
        return 1
    return 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
