from argparse import (
    SUPPRESS,
    ArgumentDefaultsHelpFormatter,
    ArgumentParser,
    ArgumentTypeError,
    RawDescriptionHelpFormatter,
)
from pyRSPthon.run import runs
from pyRSPthon.run import report
import shlex
import shutil
import sys


EXIT_CODES = {
    "converged": 0,
    "interrupted": 1,
    "not-converged": 2,
    "diverged": 2,
    "solver": 2,
    "stopped": 3,
}


class _Formatter(ArgumentDefaultsHelpFormatter, RawDescriptionHelpFormatter):
    """Show defaults only for options that take a value; keep epilog line breaks."""

    def _get_help_string(self, action):
        text = action.help or ""
        if (
            action.option_strings
            and action.nargs != 0
            and action.default not in (None, "", SUPPRESS)
            and "default" not in text.lower()
        ):
            text += " (default: %(default)s)"
        return text


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ArgumentTypeError(f"invalid integer: {text!r}") from None
    if value < 1:
        raise ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def run(runcommand: list[str], run_prefix: str, **kwargs):
    try:
        run_array = [val for part in runcommand for val in shlex.split(part)]
        prefix_parts = shlex.split(run_prefix)
    except ValueError as err:
        raise RuntimeError(f"Could not parse the command line: {err}") from err
    if not run_array:
        raise RuntimeError("No RSPt executable given.")
    rspt_executable = shutil.which(run_array[-1])
    if rspt_executable is None:
        raise RuntimeError(
            f"Could not find the RSPt executable {run_array[-1]!r} on PATH."
        )
    prefix_array = prefix_parts + run_array[:-1]
    if prefix_array:
        launcher = shutil.which(prefix_array[0])
        if launcher is None:
            raise RuntimeError(
                f"Could not find the launcher {prefix_array[0]!r} on PATH."
            )
        prefix_array[0] = launcher
    return runs([rspt_executable], prefix_array, **kwargs)


def main():
    parser = ArgumentParser(
        description="Run SCF calculations with RSPt.",
        formatter_class=_Formatter,
        epilog=(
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
            "Unquoted launcher arguments need '--': py_runs -f 1e-6 -i 50 -- mpirun -n 64 rspt"
        ),
    )

    run_group = parser.add_argument_group("Launcher Options")
    run_group.add_argument(
        "runcommand",
        nargs="+",
        type=str,
        help="RSPt executable, optionally preceded by launcher arguments "
        '(ex. "rspt", "mpirun -n 64 rspt" or "rspt" together with --run-prefix "mpirun -n 64")',
    )
    run_group.add_argument(
        "--run-prefix",
        type=str,
        default="",
        metavar="CMD",
        help='Launcher command (ex. "mpirun -n 64" or "srun -n 128 -c 2")',
    )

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

    basis_group = parser.add_argument_group("Basis & Physical Checks")
    basis_group.add_argument(
        "--max-core-leakage",
        type=float,
        default=1e-3,
        metavar="FLOAT",
        help="Basis sanity check: max allowed core state leakage beyond muffin-tin spheres (electrons).",
    )
    basis_group.add_argument(
        "--max-boundary-mismatch",
        type=float,
        default=1e-3,
        metavar="FLOAT",
        help="Basis sanity check: max allowed charge density mismatch at the muffin-tin boundaries.",
    )
    basis_group.add_argument(
        "--h-max",
        type=int,
        default=3,
        metavar="INT",
        help="Harmonics up to this index must meet --max-boundary-mismatch; "
        "higher harmonics are checked with a loose tolerance of 0.1.",
    )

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
        "--no-check-rspt",
        action="store_false",
        dest="check_rspt",
        help="Skip the sanity checks of the RSPt output (energy parameters, "
        "Fourier mesh, boundary densities, core leakage).",
    )
    misc_group.add_argument(
        "--save",
        action="store_true",
        help="After each SCF iteration, save out, pot, eparm, sig, band/dos/dat "
        "files and *.h5 files in outdir-DATE/outdir-N.",
    )
    misc_group.add_argument(
        "--no-verify",
        action="store_false",
        dest="verify_inputs",
        help="Skip the green.inp verification before the first iteration",
    )
    verbosity = misc_group.add_mutually_exclusive_group()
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
    parser.set_defaults(verbosity=0)
    args = parser.parse_args()
    try:
        result = run(**vars(args))
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, OSError) as err:
        message = f"Error: {err}"
        if report.detect_style(sys.stderr):
            message = report.colorize(message, "red")
        print(message, file=sys.stderr)
        sys.exit(1)
    sys.exit(EXIT_CODES[result["status"]])


if __name__ == "__main__":
    main()
