"""
Run SCF calculations with RSPt.
"""

from argparse import ArgumentTypeError
import os
import sys

from pyRSPthon import config
from pyRSPthon.cli import _app
from pyRSPthon.run import runs
from pyRSPthon.run.binaries import resolve_command


EXIT_CODES = {
    "converged": 0,
    "interrupted": 1,
    "not-converged": 2,
    "diverged": 2,
    "solver": 2,
    "stopped": 3,
}

EPILOG = (
    "exit codes:\n"
    "  0    converged\n"
    "  1    error, or interrupted by SIGTERM\n"
    "  2    not converged (max iterations reached, diverged, or the\n"
    "       self-energy did not converge within --max-solver-it)\n"
    "  3    stopped by a 'stop' or 'stopruns' file (remove it to restart)\n"
    "  130  interrupted with Ctrl-C\n"
    "\n"
    "loops: --max-iter limits the SCF (charge self-consistency) iterations. For\n"
    "DMFT, --max-solver-it limits the RSPt runs per SCF iteration: real axis\n"
    "solvers do one solver step per RSPt run and RSPt stops before the density\n"
    "until the self-energy has converged, so use a large value (ex. 99).\n"
    "\n"
    "Unquoted launcher arguments need '--': py_runs -f 1e-6 -i 50 -- mpirun -n 64 rspt\n"
    "The command and all options can also be set in pyrspthon.toml, ex.\n"
    '  [launcher]  command = "mpirun -n 64 rspt"\n'
    "  [scf]       fsq_conv = 1e-6;  max_iter = 50"
)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ArgumentTypeError(f"invalid integer: {text!r}") from None
    if value < 1:
        raise ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def run_scf(runcommand: list[str], run_prefix: str, **kwargs):
    rspt_executable, prefix_array = resolve_command(runcommand, run_prefix)
    return runs([rspt_executable], prefix_array, **kwargs)


# --------------------------------------------------------------------------
# Option groups shared with `pyrspthon run`
# --------------------------------------------------------------------------


def add_launcher_arguments(parser):
    """
    The RSPt command and launcher prefix ([launcher] in pyrspthon.toml).
    """
    group = parser.add_argument_group("Launcher Options")
    group.add_argument(
        "runcommand",
        nargs="+",
        type=str,
        help="RSPt executable, optionally preceded by launcher arguments "
        '(ex. "rspt", "mpirun -n 64 rspt" or "rspt" together with --run-prefix "mpirun -n 64"); '
        "may instead be set as command in [launcher] of pyrspthon.toml",
    )
    group.add_argument(
        "--run-prefix",
        type=str,
        default="",
        metavar="CMD",
        help='Launcher command (ex. "mpirun -n 64" or "srun -n 128 -c 2")',
    )
    group.add_argument(
        "-d",
        "--directory",
        default=".",
        metavar="DIR",
        help="Calculation directory to run in",
    )
    return group


def add_check_arguments(parser):
    """
    Sanity checks of the RSPt output after each RSPt run.
    """
    group = parser.add_argument_group("Basis & Physical Checks")
    group.add_argument(
        "--max-core-leakage",
        type=float,
        default=1e-3,
        metavar="FLOAT",
        help="Basis sanity check: max allowed core state leakage beyond muffin-tin spheres (electrons).",
    )
    group.add_argument(
        "--max-boundary-mismatch",
        type=float,
        default=1e-3,
        metavar="FLOAT",
        help="Basis sanity check: max allowed charge density mismatch at the muffin-tin boundaries.",
    )
    group.add_argument(
        "--h-max",
        type=int,
        default=3,
        metavar="INT",
        help="Harmonics up to this index must meet --max-boundary-mismatch; "
        "higher harmonics are checked with a loose tolerance of 0.1.",
    )
    group.add_argument(
        "--warn-node-count",
        action="store_true",
        help="Only warn when an energy parameter has the wrong number of radial "
        "nodes ('*' in the energy parameters of out). By default RSPt is stopped "
        "when this happens on a basis channel, or when a channel drops below its "
        "n window; a channel without basis functions with a node too many (it "
        "only augments its set) is always just a warning.",
    )
    group.add_argument(
        "--no-check-rspt",
        action="store_false",
        dest="check_rspt",
        help="Skip all sanity checks of the RSPt output (energy parameter node "
        "counts, Fourier mesh, boundary densities, core leakage).",
    )
    group.add_argument(
        "--no-verify",
        action="store_false",
        dest="verify_inputs",
        help="Skip the input checks before running (data, spts, starting density, "
        "BZ integration vs tetra/green.inp, and the green.inp verification)",
    )
    return group


def add_verbosity_arguments(group):
    verbosity = group.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--quiet",
        "-q",
        action="store_const",
        const=-1,
        dest="verbosity",
        help="Only print the final summary",
    )
    verbosity.add_argument(
        "--verbose",
        "-v",
        action="store_const",
        const=1,
        dest="verbosity",
        help="Also print debug detail (solver status, timings, file operations)",
    )
    group.set_defaults(verbosity=0)


def add_arguments(parser):
    add_launcher_arguments(parser)

    conv_group = parser.add_argument_group("Convergence Criteria")
    conv_group.add_argument(
        "--fsq-conv",
        "-f",
        type=float,
        required=True,
        metavar="FLOAT",
        help="Primary convergence criterion: Force square (fsq) convergence threshold in (Ry/Bohr)^2.",
    )
    conv_group.add_argument(
        "--e-conv",
        "-e",
        type=float,
        default=float("inf"),
        metavar="FLOAT",
        help="Energy convergence threshold in Rydbergs (Ry); off by default. "
        "Note: total energy convergence is not always monotonic during SCF.",
    )
    conv_group.add_argument(
        "--max-iter",
        "-i",
        type=_positive_int,
        required=True,
        metavar="INT",
        help="Maximum number of SCF iterations (new densities) to run in this invocation.",
    )

    add_check_arguments(parser)

    solver_group = parser.add_argument_group("DMFT / Solver Options")
    solver_group.add_argument(
        "--max-solver-it",
        type=_positive_int,
        default=1,
        metavar="INT",
        help="Maximum number of RSPt runs per SCF iteration. Real axis DMFT solvers "
        "do one solver step per RSPt run, so set this high (ex. 99) for them.",
    )
    solver_group.add_argument(
        "--save-solver-it",
        action="store_true",
        help="Save out, sig, *.out, cthyb logs and *.dat of each solver step that "
        "stopped before the density in solver-it-N (implies --save; "
        "costs disk space with many solver steps).",
    )

    misc_group = parser.add_argument_group("Miscellaneous Options")
    misc_group.add_argument(
        "--save",
        action="store_true",
        help="After each SCF iteration, save out, pot, eparm, sig, band/dos/dat "
        "files and *.h5 files in outdir-DATE/outdir-N.",
    )
    add_verbosity_arguments(misc_group)


SECTION = "scf"


def config_table(cfg):
    return config.section(cfg, "scf", launcher=True)


def run(args):
    from pyRSPthon.basis import stale_restart_files

    kwargs = _app.command_args(args, "directory")
    try:
        os.chdir(args.directory)
        stale = stale_restart_files(".")
        if stale:
            print(
                f"warning: {', '.join(stale)} predate the last basis change "
                "(`pyrspthon basis apply --reset` starts afresh)",
                file=sys.stderr,
            )
        result = run_scf(**kwargs)
    except (RuntimeError, OSError) as err:
        _app.error(err)
        return 1
    return EXIT_CODES[result["status"]]


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
