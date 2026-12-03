"""Relaxation outputs: extxyz trajectory and a relaxed symt.inp."""

import logging
import os
import shutil
import tempfile

import ase.io
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.units import Ry

from ..ase.atoms import read_symt, write_symt
from .geometry import atoms_at, forces_from_gradient, reference_sites

logger = logging.getLogger(__name__)


def parse_key(key, ndof):
    vals = [float(t) for t in key.split(",")]
    return np.array(vals[:ndof]), vals[ndof], np.array(vals[ndof + 1 :])


def write_outputs(engine, cellp, x, v, a, symt="sym/symt.inp"):
    """
    Write relax/trajectory.extxyz (every successful evaluation, in the order
    they were run) and sym/symt.inp.relaxed (final geometry, for reference
    only; never fed back to symt). Skipped with a warning when the reference
    structure sym/symt.inp is absent or does not match symcof.
    Returns the list of written files.
    """
    directory = engine.directory
    path = os.path.join(directory, symt)
    if not os.path.exists(path):
        logger.warning(f"{symt} not found: trajectory and relaxed symt.inp not written")
        return []
    try:
        reference = read_symt(path)
        sites = reference_sites(directory, engine.basis, cellp, reference)
    except Exception as err:  # reference structure unusable: outputs are optional
        logger.warning(f"Could not set up the output structure: {err}")
        return []
    frames = []
    for key, entry in engine._cache.items():
        if entry["status"] != "ok":
            continue
        xe, ve, ae = parse_key(key, engine.basis.ndof)
        atoms = atoms_at(reference, sites, engine.basis, cellp, xe, ve, ae)
        atoms.info = {"energy_Ry": entry["energy"]}  # RSPt setup info is not extxyz-safe
        results = dict(energy=entry["energy"] * Ry, free_energy=entry["energy"] * Ry)
        if entry.get("forces_h"):
            results["forces"] = forces_from_gradient(
                engine.basis, sites, len(atoms), engine.basis.gradient(entry["forces_h"])
            )
        atoms.calc = SinglePointCalculator(atoms, **results)
        frames.append(atoms)
    written = []
    if frames:
        traj = os.path.join(engine.relax_dir, "trajectory.extxyz")
        ase.io.write(traj, frames, format="extxyz")
        written.append(traj)
    final = atoms_at(reference, sites, engine.basis, cellp, x, v, a)
    final.info.update(reference.info)
    with tempfile.TemporaryDirectory() as tmp:
        write_symt(final, prefix=tmp, pad_tol=0)  # the relaxed positions as they are
        target = os.path.join(os.path.dirname(path), "symt.inp.relaxed")
        shutil.copy(os.path.join(tmp, "symt.inp"), target)
    written.append(target)
    return written
