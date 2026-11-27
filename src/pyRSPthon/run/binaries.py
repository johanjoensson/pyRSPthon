"""Locating RSPt helper binaries."""

import os
import shlex
import shutil


def find_rspt_binary(name, bin_dir=None):
    """
    Locate an RSPt helper binary: --rspt-bin-dir, then $RSPTHOME/bin, then PATH.
    """
    candidates = []
    if bin_dir:
        candidates.append(os.path.join(bin_dir, name))
    if "RSPTHOME" in os.environ:
        candidates.append(os.path.join(os.environ["RSPTHOME"], "bin", name))
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which(name)


def resolve_command(runcommand, run_prefix=""):
    """
    Turn the command line pieces into (rspt_executable, prefix_array):
    the last word of `runcommand` is the RSPt executable, everything before
    it plus `run_prefix` is the launcher. Both are resolved on PATH.
    Raises RuntimeError when something cannot be parsed or found.
    """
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
    return rspt_executable, prefix_array
