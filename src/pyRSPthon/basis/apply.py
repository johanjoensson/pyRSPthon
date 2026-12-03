"""
Apply a basis spec to the dataForm and data files of a calculation.

Both files are edited: `make data` regenerates data from dataForm, and
RSPt reads data. Applying is idempotent; changed files are backed up once
as <name>.orig.
"""

import difflib
import json
import os
import shutil

from pyRSPthon.datafile import DataFile

from .spec import build

DATA_FILES = ("dataForm", "data")
# Files that hold a self-consistent state computed with the old basis.
RESTART_FILES = ("pot", "eparm")
# Everything an SCF restart would pick up: the state files, the SCF
# driver's backups (restored when a convergence file exists) and the
# Broyden mixing history, whose dimensions follow the basis.
RESET_FILES = RESTART_FILES + ("pot_last", "eparm_last", "convergence", "jacob1", "jacob2")
STAMP = ".pyrspthon_basis.json"


def plan(directory, spec, files=DATA_FILES, warnings=None):
    """
    {fname: (old text, new text)} for every file present in directory.
    Raises BasisSpecError/DataFileError without touching anything. Warnings
    about questionable flags are appended to the list warnings, if given.
    """
    result = {}
    for fname in files:
        path = os.path.join(directory, fname)
        if not os.path.exists(path):
            continue
        with open(path, "rt") as f:
            old = f.read()
        datafile = DataFile.parse(old)
        build(datafile, spec)
        if warnings is not None:
            warnings.extend(w for w in datafile.warnings if w not in warnings)
        result[fname] = (old, datafile.render())
    if not result:
        raise FileNotFoundError(
            f"no {' or '.join(files)} in {directory!r} (run symt -all and make data first)"
        )
    return result


def diff(changes):
    """A unified diff of plan() results."""
    out = []
    for fname, (old, new) in changes.items():
        out.extend(
            difflib.unified_diff(
                old.splitlines(), new.splitlines(), f"{fname} (current)", f"{fname} (new)", lineterm=""
            )
        )
    return "\n".join(out)


def apply(directory, spec, files=DATA_FILES, backup=True, warnings=None):
    """
    Apply spec to the data files in directory. Returns the names of the
    files that changed (warnings as for plan).
    """
    changes = plan(directory, spec, files, warnings)
    changed = [fname for fname, (old, new) in changes.items() if old != new]
    for fname in changed:
        path = os.path.join(directory, fname)
        if backup and not os.path.exists(path + ".orig"):
            shutil.copy2(path, path + ".orig")
        with open(path, "wt") as f:
            f.write(changes[fname][1])
    if changed:
        stamp = {"files": changed, "mtime": {f: os.path.getmtime(os.path.join(directory, f)) for f in changed}}
        with open(os.path.join(directory, STAMP), "wt") as f:
            json.dump(stamp, f, indent=1)
    return changed


def stale_restart_files(directory):
    """
    Restart files (pot, eparm) older than the last basis change, which
    therefore belong to a different basis.
    """
    path = os.path.join(directory, STAMP)
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            changed_at = max(json.load(f)["mtime"].values())
    except (OSError, ValueError, KeyError):
        return []
    stale = []
    for name in RESTART_FILES:
        p = os.path.join(directory, name)
        if os.path.exists(p) and os.path.getmtime(p) < changed_at:
            stale.append(name)
    return stale


def reset_restart_files(directory, suffix=".prebasis"):
    """
    Move the SCF state aside (to <name>.prebasis): pot, eparm, their *_last
    backups, the convergence file and the mixing history, so the next RSPt
    run starts from the atomic densities with the new basis. Returns the
    moved names.
    """
    moved = []
    for name in RESET_FILES:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            os.replace(p, p + suffix)
            moved.append(name)
    return moved
