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
from ..read.symcof import rotations_in_lattice_basis
from ..read.data import read_data, read_mt_radii
from ..write.data import fix_mt_radii
from ..read.harmonic_file import read_harmonic_file
from .engine import RSPtEngine, working_directory
from .harmonics import DisplacementBasis
from .outputs import write_outputs
from .optimize import (
    OptResult,
    StartFailed,
    bfgs_trust,
    fd_gradient,
    line_minimum,
    nelder_mead,
    quadratic_cell_search,
)
from .constraints import (
    build_constraints,
    needs_reference,
    parse_atom_specs,
    parse_cell_specs,
    specs_from_ase,
)
from .geometry import reference_sites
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


def load_reference(directory, basis, cellp, symt="sym/symt.inp", with_atoms=False):
    """
    (sites, ref_cell) from the reference structure: the symt.inp atom of
    every symcof site and the reference lattice vectors (rows, Angstrom).
    With with_atoms=True: (sites, ref_cell, reference Atoms).
    """
    from ..ase.atoms import read_symt

    path = os.path.join(directory, symt)
    if not os.path.exists(path):
        raise ValueError(
            f"{symt} not found: atom numbers and lattice directions need it; "
            "use type:N to select symcof types instead"
        )
    reference = read_symt(path)
    sites = reference_sites(directory, basis, cellp, reference)
    ref_cell = np.asarray(reference.cell[:], float)
    try:  # the constraint directions assume symt.inp is in RSPt's cartesian frame
        rotations_in_lattice_basis(read_symcof(os.path.join(directory, "symcof")).rotations,
                                   ref_cell)
    except ValueError as err:
        raise ValueError(
            f"{symt} is not in the cartesian frame of symcof ({err}); cartesian/lattice "
            "constraints and atom numbers need it to be - use type:N instead"
        ) from None
    if with_atoms:
        return sites, ref_cell, reference
    return sites, ref_cell


def setup_constraints(directory, basis, cellp, fix_atoms=(), fix_cell=(), ase_constraints=()):
    """
    Build the Constraints (reading sym/symt.inp only when needed).
    ase_constraints: FixAtoms/FixCartesian/FixScaled on the atom indices of
    sym/symt.inp (0-based, as in ASE), combined with the string specs.
    """
    atom_specs = parse_atom_specs(fix_atoms) + specs_from_ase(ase_constraints)
    cell_specs = parse_cell_specs(fix_cell)
    sites = ref_cell = None
    if needs_reference(atom_specs, cell_specs):
        sites, ref_cell = load_reference(directory, basis, cellp)
    return build_constraints(basis, cellp, atom_specs, cell_specs, sites, ref_cell)


ASE_OPTIMIZERS = {"ase-bfgs": "BFGS", "ase-fire": "FIRE"}
METHODS = ("auto", "trust-bfgs", "nelder-mead") + tuple(ASE_OPTIMIZERS)


def _relax_internal(
    engine, x0, v, a, use_forces, fmax, etol, max_steps, fd_delta, radius, curvature,
    method="auto", Q=None, ase_setup=None,
):
    """
    Relax the deltatau coefficients at fixed cell, within x = x0 + Q z
    (Q: orthonormal columns spanning the free coefficients; all when None).
    method: "auto"/"trust-bfgs" (bfgs_trust, or Brent for one energy-only
    dof), "nelder-mead", or an ASE optimiser ("ase-bfgs", "ase-fire", which
    need `ase_setup` from relax()).
    Returns OptResult with the full coefficients.
    """
    basis = engine.basis
    x0 = np.asarray(x0, float)
    Q = np.eye(basis.ndof) if Q is None else np.asarray(Q, float)
    nfree = Q.shape[1]
    # rigid translations inside the free space are zero modes of the energy
    reduced = DisplacementBasis(basis.B @ Q, [nfree], basis.type_of_site)
    proj_mat = reduced.translation_projector()
    ndof_eff = int(round(np.trace(proj_mat))) if nfree else 0
    if ndof_eff == 0:
        ev = engine.evaluate(x0, v, a)
        if not ev.ok:
            raise StartFailed(f"Evaluation failed ({ev.status})")
        return OptResult(x0.copy(), ev.energy, True, 0)
    if method in ASE_OPTIMIZERS:
        return _relax_internal_ase(
            ase_setup, method, x0, v, a, fmax, max_steps, radius, Q
        )
    scale_min = float(np.min(basis.force_scale()))
    gtol = fmax * scale_min

    def full(z):
        return x0 + Q @ np.atleast_1d(np.asarray(z, float))

    def energy(z):
        ev = engine.evaluate(full(z), v, a)
        return ev.energy if ev.ok else None

    z0 = np.zeros(nfree)
    if use_forces:

        def fun_and_grad(z):
            ev = engine.evaluate(full(z), v, a, need_forces=True)
            if not ev.ok or ev.forces_h is None:
                return None
            return ev.energy, Q.T @ basis.gradient(ev.forces_h)

    elif method == "nelder-mead":
        res = nelder_mead(
            energy, z0, step=radius, xtol=gtol / curvature, ftol=etol,
            max_evals=10 * max_steps, project=lambda m: proj_mat @ m,
        )
        return _to_full(res, full)
    else:
        # Brent only for a genuinely 1-dof system; a 1-D constrained space
        # is cheaper with finite-difference BFGS (Brent re-centres its window)
        if ndof_eff == 1 and nfree == 1 and basis.ndof == 1:
            res = line_minimum(energy, 0.0, fd_delta, xtol=gtol / curvature)
            return _to_full(res, full)

        def fun_and_grad(z):
            return fd_gradient(energy, z, fd_delta)

    res = bfgs_trust(
        fun_and_grad,
        z0,
        gtol=gtol,
        max_steps=max_steps,
        radius=radius,
        max_radius=5 * radius,
        curvature=curvature,
        project=lambda g: proj_mat @ g,
        etol=etol,
    )
    return _to_full(res, full)


def _relax_internal_ase(setup, method, x0, v, a, fmax, max_steps, radius, Q):
    """
    Relax the positions at fixed cell (v, a) with an ASE optimiser on Atoms
    kept in the allowed space by RSPtConstraint. fmax (Ry/Bohr) is passed to
    ASE as the max per-atom cartesian force in eV/Angstrom. A failed SCF ends
    the run (ASE has no recovery): the last good geometry is returned as not
    converged.
    """
    import ase.optimize
    from ase.units import Bohr, Ry

    from ..ase.constraint import RSPtConstraint
    from .geometry import atoms_at

    calc, reference, sites = setup["calc"], setup["reference"], setup["sites"]
    basis, cellp = calc.basis, calc.cell_params
    a = np.asarray(a, float)
    atoms = atoms_at(reference, sites, basis, cellp, x0, v, a)
    atoms.info = {}
    atoms.set_constraint(RSPtConstraint(
        reference, sites, basis, cellp, Q=Q, x0=x0,
        p0=np.concatenate([[v], a]), adjust_cell=False,
    ))
    atoms.calc = calc
    # largest atomic move allowed per step: the trust radius of bfgs_trust
    # (5 * radius, in coefficients) converted to Angstrom
    unit = np.max(np.linalg.norm(basis.B.reshape(-1, 3, basis.ndof), axis=1))
    ratio = cellp.length_scale(v) / cellp.length_scale0
    kwargs = dict(logfile=os.path.join(calc.engine.relax_dir, "ase.log"),
                  trajectory=os.path.join(calc.engine.relax_dir, "ase.traj"),
                  append_trajectory=True)  # nested cell search: one file
    if method == "ase-bfgs":
        kwargs["maxstep"] = max(5 * radius * unit * Bohr * ratio, 1e-3)
    opt = getattr(ase.optimize, ASE_OPTIMIZERS[method])(atoms, **kwargs)
    history = []

    def record():
        x, _, _ = calc._parameters(atoms)
        history.append((x, atoms.get_potential_energy() / Ry))

    try:
        # recorded here: ASE skips the initial observer call when it appends
        # to a non-empty trajectory
        record()
    except RuntimeError as err:
        opt.close()
        raise StartFailed(f"The starting point could not be evaluated ({err})") from None
    opt.attach(record)
    try:
        converged = bool(opt.run(fmax=fmax * Ry / Bohr, steps=max_steps))
    except RuntimeError as err:
        logger.warning(
            f"{err}; stopping {ASE_OPTIMIZERS[method]} at the last good geometry "
            "(rerun with --method trust-bfgs, which recovers from failed SCFs)"
        )
        x, e = history[-1]
        return OptResult(x, e, False, len(history) - 1, None, history, failed=True)
    finally:
        opt.close()
    x, _, _ = calc._parameters(atoms)
    return OptResult(x, atoms.get_potential_energy() / Ry, converged, opt.nsteps, None, history)


def _to_full(res, full):
    """OptResult in reduced coordinates -> full deltatau coefficients."""
    res.x = full(res.x)
    res.history = [(full(z), e) for z, e in res.history]
    return res


def _choose_method(method, use_forces, directory, basis, cellp, engine, fd_delta):
    """Resolve "auto" and set up the ASE calculator for the ASE methods."""
    if method == "auto":
        if not use_forces:
            return "trust-bfgs", None
        method = "ase-bfgs"
        explicit = False
    else:
        explicit = True
    if method not in ASE_OPTIMIZERS:
        return method, None
    from ..ase.calculator import RSPt

    try:
        sites, _, reference = load_reference(directory, basis, cellp, with_atoms=True)
    except ValueError as err:
        if explicit:
            raise ValueError(f"{method} needs the reference structure: {err}") from None
        logger.info(f"ASE optimiser not used ({err}); using trust-bfgs")
        return "trust-bfgs", None
    calc = RSPt(directory, reference=reference, engine=engine,
                forces="on" if use_forces else "fd", fd_delta=fd_delta)
    if not use_forces:
        logger.info(f"{method}: finite-difference forces (2 SCFs per coefficient)")
    return method, dict(calc=calc, reference=reference, sites=sites)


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
    fix_atoms=(),
    fix_cell=(),
    ase_constraints=(),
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
    method: optimiser of the internal coordinates:
        "auto": with forces "ase-bfgs" (needs sym/symt.inp, else
            "trust-bfgs"); energy-only: finite-difference "trust-bfgs" or a
            line search for a single dof
        "ase-bfgs" / "ase-fire": ASE optimiser on Atoms constrained to the
            symcof-allowed space; fmax is then the max per-atom force. A
            failed SCF stops the run (no recovery); energy-only it uses
            finite-difference forces (2 SCFs per free coefficient per step)
        "trust-bfgs": trust-region BFGS that rejects bad steps and recovers
            from failed SCFs; fmax is the max gradient per coefficient
        "nelder-mead": derivative-free, energy-only (forces are not used;
            robust against noisy gradients, costs more SCFs)
    fix_atoms: atom constraints, e.g. ["1", "3:z", "type:2:xy"] (see
        relax.constraints); fixed coordinates keep their starting values and
        constraints propagate to symmetry-equivalent atoms
    fix_cell: cell constraints among "volume", "shape", "a", "b", "c"
    ase_constraints: ASE FixAtoms / FixCartesian / FixScaled (or a list of
        them) on the atoms of sym/symt.inp (0-based ASE indices; needs
        symt.inp), combined with fix_atoms and propagated to
        symmetry-equivalent atoms in the same way
    mt_radii: "keep" (radii of 'v' type scale with the volume) or "fixed"
        (convert the radii of the last RSPt run in `out` to absolute values
        in `data` and `dataForm`, backups are kept as *.orig)

    Returns:
    ========
    dict with status, energy, x (deltatau coefficients), v, a, nruns,
    nfree_positions, nfree_cell
    """
    if forces not in ("auto", "on", "off"):
        raise ValueError("forces must be auto, on or off")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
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
        if ase_constraints is None:
            ase_constraints = ()
        if (fix_atoms or ase_constraints) and not positions:
            logger.warning("Atom constraints ignored: positions are not relaxed")
        if fix_cell and not cell:
            logger.warning("Cell constraints ignored: the cell is not relaxed")
        cons = setup_constraints(
            directory, basis, cellp,
            fix_atoms if positions else (), fix_cell if cell else (),
            ase_constraints if positions else (),
        )
        for line in cons.describe(basis):
            logger.info(f"Constraint: {line}")
        if positions and cons.nfree == 0:
            if basis.ndof == 0:
                logger.info("No internal degrees of freedom allowed by symmetry")
            else:
                logger.info("All internal degrees of freedom are fixed by the constraints")
            positions = False
            if not cell:
                raise RuntimeError("Nothing to relax: all sites are fixed")
        if cell and cons.nfree_cell == 0:
            raise RuntimeError(
                "Nothing to relax in the cell: volume and shape are all fixed"
            )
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
        ase_setup = None
        if positions:
            method, ase_setup = _choose_method(
                method, use_forces, directory, basis, cellp, engine, fd_delta
            )
        logger.info(
            f"Relaxation: positions={positions} (ndof {basis.ndof}, free {cons.nfree}), "
            f"cell={cell} (shape modes {cellp.nshape}, free {cons.nfree_cell}), "
            f"forces={use_forces}, method={method}"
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
                try:
                    res = _relax_internal(
                        engine, state["x"], vv, aa, use_forces, fmax, etol,
                        max_steps, fd_delta, radius, curvature, method, cons.Q, ase_setup,
                    )
                except StartFailed as err:
                    logger.warning(f"Cell point v={vv:.5f} skipped: {err}")
                    return None
                state["x"] = res.x
                if res.failed:  # not relaxed: its energy must not enter the cell fit
                    logger.warning(f"Cell point v={vv:.5f} skipped: internal relaxation failed")
                    return None
                if not res.converged:
                    logger.warning(f"Internal relaxation not converged at v={vv:.5f}")
                return res.energy
            ev = engine.evaluate(state["x"], vv, aa)
            return ev.energy if ev.ok else None

        converged = True
        if cell:
            Pc = cons.Pc
            res = quadratic_cell_search(
                lambda w: inner(Pc @ w), np.zeros(Pc.shape[1]), box=cell_box,
                ptol=cell_tol, etol=etol, max_iter=max_cell_steps,
            )
            p = Pc @ res.x
            v, a = p[0], p[1:]
            energy, converged = res.energy, res.converged
            x = state["x"]
        else:
            res = _relax_internal(
                engine, x, v, a, use_forces, fmax, etol, max_steps, fd_delta,
                radius, curvature, method, cons.Q, ase_setup,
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
            nfree_positions=cons.nfree if positions else 0,
            nfree_cell=cons.nfree_cell if cell else 0,
        )
    finally:
        log.removeHandler(handler)
        handler.close()
