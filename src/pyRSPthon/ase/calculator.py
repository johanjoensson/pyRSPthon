"""
ASE calculator for RSPt on a prepared calculation directory.

The structure is not free: atoms may only move along the symmetry-allowed
displacements (deltatau harmonics) and the cell may only change by the
symmetry-allowed volume/shape modes, because RSPt keeps the symmetry of the
`symcof` file. Both are checked and violations raise a clear error; attach
`calc.constraint(atoms)` to keep an ASE optimiser inside the allowed space.
"""

import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Bohr, Ry

from ..relax.engine import RSPtEngine
from ..relax.geometry import SymmetryError, forces_from_gradient, reference_sites
from ..relax.optimize import fd_gradient
from ..relax.relax import load_system


class RSPt(Calculator):
    """
    Parameters:
    ===========
    directory: prepared RSPt calculation (data, symcof, spts, ...)
    reference: Atoms in the geometry the directory was set up for (the
               atom order defines the order of forces); default is read
               from sym/symt.inp
    forces: "auto" (RSPt forces when supported, else none) | "on" (RSPt
            forces) | "off" (no forces) | "fd" (central finite differences
            of the energy in the symmetry-allowed coefficients: 2 SCFs per
            coefficient left free by an attached RSPtConstraint, all
            coefficients without one; works where RSPt forces are refused)
    fd_delta: finite-difference step in deltatau coefficients ("fd")
    engine: an existing RSPtEngine to share (cache, run counter); by
            default one is created from engine_kwargs
    engine_kwargs: rspt_binary, run_prefix, fsq_conv, max_iter, ... passed
            to RSPtEngine
    """

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, directory=".", reference=None, forces="auto",
                 symmetry_tol=1e-3, fd_delta=0.002, engine=None, **engine_kwargs):
        super().__init__()
        if forces not in ("auto", "on", "off", "fd"):
            raise ValueError("forces must be auto, on, off or fd")
        self.directory = os.path.abspath(directory)
        self.symmetry_tol = symmetry_tol
        self.fd_delta = fd_delta
        self.basis, self.cell_params, _ = load_system(self.directory)
        if reference is None:
            from .atoms import read_symt

            reference = read_symt(os.path.join(self.directory, "sym", "symt.inp"))
        self.reference = reference.copy()
        self.reference.set_constraint()
        if engine is None:
            engine = RSPtEngine(
                self.directory, self.basis, cell=self.cell_params, **engine_kwargs
            )
            if not self.cell_params.files_modified:
                # the files already hold the reference cell: evaluating there
                # must not regenerate data with stick
                engine.assume_cell()
        self.engine = engine
        self.force_mode = "none"
        if forces == "fd":
            self.force_mode = "fd"
        elif forces != "off":
            level, reason = self.engine.forces_supported()
            if forces == "on" and level == "no":
                raise RuntimeError(f"Forces cannot be used: {reason}")
            if forces == "on" or level == "ok":
                self.force_mode = "rspt"
        self.use_forces = self.force_mode != "none"
        if not self.use_forces:
            self.implemented_properties = ["energy", "free_energy"]
        self._site_atoms = None

    # -- geometry mapping ------------------------------------------------
    def _sites(self):
        """Index of the Atoms atom for every symcof site (cached)."""
        if self._site_atoms is None:
            self._site_atoms = reference_sites(
                self.directory, self.basis, self.cell_params, self.reference,
                tol=self.symmetry_tol,
            )
        return self._site_atoms

    def _parameters(self, atoms):
        """(x, v, a) for `atoms`, raising SymmetryError when not representable."""
        ref_cell = np.array(self.reference.cell[:])
        new_cell = np.array(atoms.cell[:])
        deformation = new_cell.T @ np.linalg.inv(ref_cell.T)
        v, a, residual, angle = self.cell_params.decompose(deformation)
        if residual > self.symmetry_tol or angle > self.symmetry_tol:
            raise SymmetryError(
                f"Cell change not allowed by the symmetry (shape residual "
                f"{residual:.2e}, rotation {angle:.2e} rad)"
            )
        F = deformation
        sites = self._sites()
        ref_pos = self.reference.positions[sites] @ F.T
        new_cell_inv = np.linalg.inv(new_cell.T)
        d = atoms.positions[sites] - ref_pos
        frac = d @ new_cell_inv.T
        d = (frac - np.rint(frac)) @ new_cell
        u = d.reshape(-1) / Bohr * (self.cell_params.length_scale0 /
                                    self.cell_params.length_scale(v))
        x, resid = self.basis.project(u)
        if resid > self.symmetry_tol * max(1.0, np.linalg.norm(u)):
            raise SymmetryError(
                f"Displacement breaks the RSPt symmetry (residual {resid:.2e} Bohr); "
                "lower the symmetry first (identity labels / separate types)"
            )
        return x, v, a

    def constraint(self, atoms=None, fix_atoms=(), fix_cell=(), ase_constraints=(),
                   adjust_cell=True):
        """
        RSPtConstraint for `atoms` (default: the reference): the symmetry plus
        the user constraints (string specs as for relax(), and/or ASE
        FixAtoms/FixCartesian/FixScaled on the reference atom indices).
        Fixed directions keep the values they have in `atoms`.
        """
        from ..relax.constraints import build_constraints
        from .constraint import RSPtConstraint

        atoms = self.reference if atoms is None else atoms
        x0, v, a = self._parameters(atoms)
        cons = build_constraints(
            self.basis, self.cell_params, fix_atoms, fix_cell,
            sites=self._sites(), ref_cell=np.asarray(self.reference.cell[:], float),
            ase_constraints=ase_constraints,
        )
        return RSPtConstraint(
            self.reference, self._sites(), self.basis, self.cell_params,
            Q=cons.Q, Pc=cons.Pc, x0=x0, p0=np.concatenate([[v], a]),
            adjust_cell=adjust_cell,
        )

    # -- calculation ------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        x, v, a = self._parameters(atoms)
        want_forces = self.use_forces and "forces" in properties
        rspt_forces = want_forces and self.force_mode == "rspt"
        ev = self.engine.evaluate(x, v, a, need_forces=rspt_forces)
        if not ev.ok:
            raise RuntimeError(f"RSPt evaluation failed: {ev.status}")
        # ev.energy is the force-consistent F(T) whenever RSPt writes it
        self.results["energy"] = ev.energy * Ry
        self.results["free_energy"] = ev.energy * Ry
        if not want_forces:
            return
        if rspt_forces:  # RSPt forces are cartesian: no length-scale factor
            g, ratio = self.basis.gradient(ev.forces_h), 1.0
        else:
            # only along the directions an attached RSPtConstraint leaves free
            from .constraint import RSPtConstraint

            Q = next((c.Q for c in atoms.constraints if isinstance(c, RSPtConstraint)),
                     np.eye(self.basis.ndof))

            def energy(z):
                e = self.engine.evaluate(x + Q @ z, v, a)
                return e.energy if e.ok else None

            res = fd_gradient(energy, np.zeros(Q.shape[1]), self.fd_delta)
            if res is None:
                raise RuntimeError("RSPt evaluation failed in a finite-difference point")
            g = Q @ res[1]
            ratio = self.cell_params.length_scale(v) / self.cell_params.length_scale0
        self.results["forces"] = forces_from_gradient(
            self.basis, self._sites(), len(atoms), g, ratio
        )
