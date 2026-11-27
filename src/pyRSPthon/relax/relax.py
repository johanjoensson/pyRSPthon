"""
Structural relaxation driver: internal positions (deltatau coefficients)
and/or the cell (volume plus symcof-invariant strain modes), with or
without RSPt forces.
"""

import json
import logging
import os

import numpy as np

from ..read import read_symcof, read_symcof_types
from ..read.data import read_data, read_mt_radii
from ..write.data import fix_mt_radii
from ..read.harmonic_file import read_harmonic_file
from .engine import RSPtEngine, working_directory
from .harmonics import DisplacementBasis
from .outputs import write_outputs
from .optimize import (
    OptResult,
    bfgs_trust,
    fd_gradient,
    line_minimum,
    nelder_mead,
    quadratic_cell_search,
)
from .strain import CellParameters

logger = logging.getLogger(__name__)


def load_system(directory):
    """
    Build (basis, cell, data) from the symcof/data files of a calculation.

    The reference cell (length scale and strain matrix of the first run) is
    stored in relax/reference.json, because the engine overwrites
    length_scale/strain_matrix/data when the cell changes and the cached
    (v, a) are relative to the reference. `cell.files_modified` tells whether
    the files in the directory currently differ from that reference.
    """
    with working_directory(directory):
        data = read_data("data")
        if data.length_scale is None:
            raise RuntimeError("Could not read the length scale from data")
        current_strain = np.eye(3)
        if os.path.exists("strain_matrix") and data.prnt_flag(19):
            current_strain = np.loadtxt("strain_matrix", skiprows=2)
        ref_file = os.path.join("relax", "reference.json")
        if os.path.exists(ref_file):
            with open(ref_file, "rt") as f:
                ref = json.load(f)
            length_scale0 = float(ref["length_scale"])
            strain0 = np.array(ref["strain"], float)
        else:
            length_scale0, strain0 = data.length_scale, current_strain
            os.makedirs("relax", exist_ok=True)
            with open(ref_file, "wt") as f:
                json.dump(
                    dict(length_scale=float(length_scale0), strain=strain0.tolist()), f
                )
        types = read_symcof_types("symcof")
        sym = read_symcof("symcof")
        basis = DisplacementBasis.from_symcof(types, length_scale0)
        cell = CellParameters(length_scale0, sym.rotations, strain0)
        cell.files_modified = bool(
            abs(data.length_scale - length_scale0) > 1e-9 * length_scale0
            or np.max(np.abs(current_strain - strain0)) > 1e-9
        )
    return basis, cell, data


def read_start_coefficients(directory, basis):
    """Current deltatau coefficients (zeros when there is no deltatau file)."""
    path = os.path.join(directory, "deltatau")
    if not os.path.exists(path):
        return np.zeros(basis.ndof)
    per_type = read_harmonic_file(path)
    return basis.flatten(per_type)


def _setup_log(directory):
    handler = logging.FileHandler(os.path.join(directory, "relax.info"))
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    root = logging.getLogger("pyRSPthon.relax")
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return root, handler


def _relax_internal(
    engine, x0, v, a, use_forces, fmax, etol, max_steps, fd_delta, radius, curvature,
    method="auto",
):
    """Relax the deltatau coefficients at fixed cell. Returns OptResult."""
    basis = engine.basis
    proj_mat = basis.translation_projector()
    ndof_eff = int(round(np.trace(proj_mat)))
    if ndof_eff == 0:
        ev = engine.evaluate(x0, v, a)
        if not ev.ok:
            raise RuntimeError(f"Evaluation failed ({ev.status})")
        return OptResult(np.asarray(x0, float), ev.energy, True, 0)
    scale_min = float(np.min(basis.force_scale()))
    gtol = fmax * scale_min

    def energy(x):
        ev = engine.evaluate(x, v, a)
        return ev.energy if ev.ok else None

    if use_forces:

        def fun_and_grad(x):
            ev = engine.evaluate(x, v, a, need_forces=True)
            if not ev.ok or ev.forces_h is None:
                return None
            return ev.energy, basis.gradient(ev.forces_h)

    elif method == "nelder-mead":
        return nelder_mead(
            energy, x0, step=radius, xtol=gtol / curvature, ftol=etol,
            max_evals=10 * max_steps, project=lambda m: proj_mat @ m,
        )
    else:
        if ndof_eff == 1 and basis.ndof == 1:
            return line_minimum(energy, x0[0], fd_delta, xtol=gtol / curvature)

        def fun_and_grad(x):
            return fd_gradient(energy, x, fd_delta)

    return bfgs_trust(
        fun_and_grad,
        x0,
        gtol=gtol,
        max_steps=max_steps,
        radius=radius,
        max_radius=5 * radius,
        curvature=curvature,
        project=lambda g: proj_mat @ g,
        etol=etol,
    )


def relax(
    directory=".",
    rspt_binary=("rspt",),
    run_prefix=(),
    positions=True,
    cell=False,
    forces="auto",
    fmax=1e-3,
    etol=1e-7,
    max_steps=30,
    fd_delta=0.002,
    radius=0.01,
    curvature=5.0,
    cell_box=0.02,
    cell_tol=1e-4,
    max_cell_steps=8,
    restart_density="reset",
    fsq_conv=1e-9,
    max_iter=80,
    mt_radii="keep",
    method="auto",
    **runs_kwargs,
):
    """
    Relax a prepared RSPt calculation directory.

    Parameters:
    ===========
    positions: relax the symmetry-allowed internal coordinates (deltatau)
    cell: relax volume and symmetry-allowed shape (energy-only, no stress)
    forces: "auto" (use RSPt forces when supported), "on", or "off"
    fmax: force convergence in Ry/Bohr (also for energy-only gradients)
    etol: accept steps whose energy change is below this (Ry)
    fd_delta: finite-difference step in deltatau coefficients (energy-only)
    cell_box, cell_tol: trust box and tolerance of the cell search
    method: optimiser of the internal coordinates: "auto" (forces + BFGS, or
        finite-difference BFGS / line search when energy-only) or
        "nelder-mead" (derivative-free, energy-only: forces are not used;
        robust against noisy gradients, costs more SCFs)
    mt_radii: "keep" (radii of 'v' type scale with the volume) or "fixed"
        (convert the radii of the last RSPt run in `out` to absolute values
        in `data` and `dataForm`, backups are kept as *.orig)

    Returns:
    ========
    dict with status, energy, x (deltatau coefficients), v, a, nruns
    """
    if forces not in ("auto", "on", "off"):
        raise ValueError("forces must be auto, on or off")
    if method not in ("auto", "nelder-mead"):
        raise ValueError("method must be auto or nelder-mead")
    if mt_radii not in ("keep", "fixed"):
        raise ValueError("mt_radii must be keep or fixed")
    if not positions and not cell:
        raise ValueError("nothing to relax: enable positions and/or cell")
    directory = os.path.abspath(directory)
    log, handler = _setup_log(directory)
    try:
        if mt_radii == "fixed":
            with working_directory(directory):
                pairs = read_mt_radii("out", both=True)
                radii = [p[0] for p in pairs]
                n = fix_mt_radii(radii, [p[1] for p in pairs])
            logger.info(f"MT radii fixed to {radii} Bohr ({n} table rows changed)")
        basis, cellp, data = load_system(directory)
        if positions and basis.ndof == 0:
            logger.info("No internal degrees of freedom allowed by symmetry")
            positions = False
            if not cell:
                raise RuntimeError("Nothing to relax: all sites are fixed by symmetry")
        engine = RSPtEngine(
            directory,
            basis,
            # a cell left behind by an earlier run must be reset explicitly
            cell=cellp if (cell or cellp.files_modified) else None,
            rspt_binary=rspt_binary,
            run_prefix=run_prefix,
            fsq_conv=fsq_conv,
            max_iter=max_iter,
            restart_density=restart_density,
            **runs_kwargs,
        )
        level, reason = engine.forces_supported()
        use_forces = False
        if method == "nelder-mead":
            logger.info("Nelder-Mead: energy-only, forces are not used")
        elif positions and forces != "off":
            if level == "no":
                if forces == "on":
                    raise RuntimeError(f"Forces cannot be used: {reason}")
                logger.info(f"Forces disabled: {reason}")
            elif level == "unverified" and forces == "auto":
                logger.info(f"Forces not used in auto mode: {reason}")
            else:
                if level == "unverified":
                    logger.warning(f"Using forces although {reason}")
                use_forces = True
        logger.info(
            f"Relaxation: positions={positions} (ndof {basis.ndof}), "
            f"cell={cell} (shape modes {cellp.nshape}), forces={use_forces}"
        )
        if cell:
            logger.warning(
                "Cell relaxation is energy-only; MT radii of type 'v' follow the volume."
            )
        x = read_start_coefficients(directory, basis)
        v = 0.0
        a = np.zeros(cellp.nshape)
        state = {"x": x}

        def inner(p):
            vv, aa = p[0], p[1:]
            if positions:
                res = _relax_internal(
                    engine, state["x"], vv, aa, use_forces, fmax, etol,
                    max_steps, fd_delta, radius, curvature, method,
                )
                if not res.converged:
                    logger.warning(f"Internal relaxation not converged at v={vv:.5f}")
                state["x"] = res.x
                return res.energy
            ev = engine.evaluate(state["x"], vv, aa)
            return ev.energy if ev.ok else None

        converged = True
        if cell:
            p0 = np.concatenate([[v], a])
            res = quadratic_cell_search(
                inner, p0, box=cell_box, ptol=cell_tol, etol=etol,
                max_iter=max_cell_steps,
            )
            v, a = res.x[0], res.x[1:]
            energy, converged = res.energy, res.converged
            x = state["x"]
        else:
            res = _relax_internal(
                engine, x, v, a, use_forces, fmax, etol, max_steps, fd_delta,
                radius, curvature, method,
            )
            x, energy, converged = res.x, res.energy, res.converged
        engine.apply(x, v, a)
        outputs = write_outputs(engine, cellp, x, v, a)
        logger.info(
            f"Finished: converged={converged} E={energy:.8f} Ry, x={x}, v={v:.5f}, a={a}"
        )
        return dict(
            status="converged" if converged else "not-converged",
            converged=converged,
            energy=float(energy),
            x=x,
            v=float(v),
            a=a,
            nruns=engine.nruns,
            outputs=outputs,
        )
    finally:
        log.removeHandler(handler)
        handler.close()
