"""
ASE calculator for RSPt on a prepared calculation directory.

The structure is not free: atoms may only move along the symmetry-allowed
displacements (deltatau harmonics) and the cell may only change by the
symmetry-allowed volume/shape modes, because RSPt keeps the symmetry of the
`symcof` file. Both are checked and violations raise a clear error.
"""

import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Bohr, Ry

from ..relax.engine import RSPtEngine
from ..relax.geometry import SymmetryError, reference_sites
from ..relax.relax import load_system


class RSPt(Calculator):
    """
    Parameters:
    ===========
    directory: prepared RSPt calculation (data, symcof, spts, ...)
    reference: Atoms in the geometry the directory was set up for (the
               atom order defines the order of forces); default is read
               from sym/symt.inp
    forces: "auto" | "on" | "off" - use RSPt forces (else finite differences
            of the energy are not attempted: forces are then unavailable)
    engine_kwargs: rspt_binary, run_prefix, fsq_conv, max_iter, ... passed
            to RSPtEngine
    """

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, directory=".", reference=None, forces="auto",
                 symmetry_tol=1e-3, **engine_kwargs):
        super().__init__()
        self.directory = os.path.abspath(directory)
        self.symmetry_tol = symmetry_tol
        self.basis, self.cell_params, _ = load_system(self.directory)
        if reference is None:
            from .atoms import read_symt

            reference = read_symt(os.path.join(self.directory, "sym", "symt.inp"))
        self.reference = reference.copy()
        self.engine = RSPtEngine(
            self.directory, self.basis, cell=self.cell_params, **engine_kwargs
        )
        level, reason = self.engine.forces_supported()
        self.use_forces = forces == "on" or (forces == "auto" and level == "ok")
        if forces == "on" and level == "no":
            raise RuntimeError(f"Forces cannot be used: {reason}")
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

    # -- calculation ------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        x, v, a = self._parameters(atoms)
        want_forces = self.use_forces and "forces" in properties
        ev = self.engine.evaluate(x, v, a, need_forces=want_forces)
        if not ev.ok:
            raise RuntimeError(f"RSPt evaluation failed: {ev.status}")
        # ev.energy is the force-consistent F(T) whenever RSPt writes it
        self.results["energy"] = ev.energy * Ry
        self.results["free_energy"] = ev.energy * Ry
        if want_forces:
            g = self.basis.gradient(ev.forces_h)
            f_sites = -np.linalg.pinv(self.basis.B).T @ g  # Ry/Bohr per site
            forces = np.zeros((len(atoms), 3))
            forces[self._sites()] = f_sites.reshape(-1, 3) * Ry / Bohr
            self.results["forces"] = forces
