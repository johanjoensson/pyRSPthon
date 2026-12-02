"""
RSPtEngine: one geometry in, energy (and forces) out.

The geometry is given in reduced coordinates: deltatau coefficients `x`
(see DisplacementBasis) and, optionally, cell parameters (v, a) (see
CellParameters). Every evaluation is cached in `relax/evaluations.json` so
that any optimiser built on top of the engine is restartable.
"""

import contextlib
import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..read.data import read_data
from ..read.energy import read_e_entropy
from ..read.harmonic_file import read_harmonic_file
from ..run import run_rspt, runs
from ..run.binaries import find_rspt_binary
from ..run.runs import jacob_files, last_files
from ..write.data import (
    ensure_strain_include,
    reset_pot_iteration,
    set_prnt_flag,
    write_length_scale,
    write_strain_matrix,
)
from ..write.deltatau import write_deltatau

logger = logging.getLogger(__name__)

FORCE_FLAG = 17
STRAIN_FLAG = 19
ARCHIVE_FILES = [
    "out",
    "forces",
    "deltatau",
    "length_scale",
    "strain_matrix",
    "convergence",
    "e_entropy",
]


class RunInterrupted(Exception):
    """The SCF was stopped (stop file, SIGTERM, Ctrl-C): abort, never cache."""


@dataclass
class Evaluation:
    status: str  # ok | not-converged | diverged | overlap | failed
    energy: float | None = None  # Ry, force-consistent when smearing is used
    free_energy: float | None = None
    forces_h: list | None = None  # flat RSPt harmonic forces, all types
    fsq: float | None = None
    iterations: int | None = None
    directory: str | None = None
    cached: bool = field(default=False, compare=False)

    @property
    def ok(self):
        return self.status == "ok"


@contextlib.contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _key(x, v, a):
    values = list(np.asarray(x, float)) + [float(v)] + list(np.asarray(a, float))
    return ",".join(f"{val:.10e}" for val in values)


class RSPtEngine:
    """
    Parameters:
    ===========
    directory: calculation directory (data, symcof, spts, ... present)
    basis: DisplacementBasis
    cell: optional CellParameters; needed to evaluate with (v, a)
    rspt_binary, run_prefix: as for run.runs
    fsq_conv, max_iter: SCF settings
    restart_density: "keep" (reuse pot/eparm) or "reset" (start from the
        pot as is but with a fresh iteration counter -- never deletes pot)
    stick: path to RSPt's stick binary (looked up when None)
    runs_kwargs: further keyword arguments for run.runs
    """

    def __init__(
        self,
        directory,
        basis,
        cell=None,
        rspt_binary=("rspt",),
        run_prefix=(),
        fsq_conv=1e-9,
        e_conv=float("inf"),
        max_iter=80,
        restart_density="reset",
        stick=None,
        **runs_kwargs,
    ):
        if restart_density not in ("keep", "reset"):
            raise ValueError("restart_density must be 'keep' or 'reset'")
        self.directory = os.path.abspath(directory)
        self.basis = basis
        self.cell = cell
        self.rspt_binary = list(rspt_binary)
        self.run_prefix = list(run_prefix)
        self.fsq_conv = fsq_conv
        self.e_conv = e_conv
        self.max_iter = max_iter
        self.restart_density = restart_density
        self.stick = stick
        self.runs_kwargs = runs_kwargs
        self.relax_dir = os.path.join(self.directory, "relax")
        self.cache_file = os.path.join(self.relax_dir, "evaluations.json")
        os.makedirs(self.relax_dir, exist_ok=True)
        self._cache = self._load_cache()
        self._cell_state = None  # (v, a) last written to data
        self.nevaluations = self._last_archive_number()
        self.nruns = 0  # number of RSPt evaluations done in this session

    def _last_archive_number(self):
        """Highest eval-NNNN number on disk (or the cache size if larger)."""
        numbers = [len(self._cache)]
        for name in os.listdir(self.relax_dir):
            if name.startswith("eval-") and name[5:].isdigit():
                numbers.append(int(name[5:]))
        return max(numbers)

    # -- cache ----------------------------------------------------------
    def _load_cache(self):
        try:
            with open(self.cache_file, "rt") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _store(self, key, evaluation):
        entry = asdict(evaluation)
        entry.pop("cached", None)
        self._cache[key] = entry
        tmp = self.cache_file + ".tmp"
        with open(tmp, "wt") as f:
            json.dump(self._cache, f, indent=1)
        os.replace(tmp, self.cache_file)

    # -- capabilities ---------------------------------------------------
    def forces_supported(self):
        """
        Returns (level, reason) with level ok | unverified | no.
        Collinear spin-polarised runs are refused: RSPt's ibspar.F adds the
        Pulay force term once per spin channel although it has no spin index.
        """
        with working_directory(self.directory):
            if os.path.exists("green.inp"):
                return "no", "green.inp present (DFT+U/DMFT: no force terms)"
            data = read_data("data")
        if data.fullrel:
            return "no", "fully relativistic: spin-orbit force term is missing"
        if data.spinpol:
            return "no", "spin-polarised forces double count the Pulay term (ibspar.F)"
        return "ok", "non-magnetic scalar-relativistic"

    # -- evaluation -----------------------------------------------------
    def evaluate(self, x, v=0.0, a=(), need_forces=False):
        x = np.asarray(x, float)
        a = np.asarray(a, float)
        if x.size != self.basis.ndof:
            raise ValueError(f"expected {self.basis.ndof} coefficients")
        key = _key(x, v, a)
        hit = self._cache.get(key)
        if hit and (hit["status"] != "ok" or not need_forces or hit["forces_h"]):
            ev = Evaluation(**hit)
            ev.cached = True
            return ev
        try:
            ev = self._evaluate(x, v, a, need_forces)
        except (RuntimeError, subprocess.CalledProcessError, OSError) as err:
            msg = str(err)
            status = "overlap" if "Overlapping muffin tin" in msg else "failed"
            logger.warning(f"Evaluation failed ({status}): {msg}")
            self._cell_state = None  # files may be half written
            ev = Evaluation(status=status, directory=None)
        if ev.status != "failed":  # transient failures are retried next time
            self._store(key, ev)
        return ev

    def _evaluate(self, x, v, a, need_forces):
        self.nruns += 1
        self.nevaluations += 1
        archive = os.path.join(self.relax_dir, f"eval-{self.nevaluations:04d}")
        started = time.time()
        with working_directory(self.directory):
            write_deltatau(
                self.basis.split(x), "deltatau", expected=self.basis.nharm_per_type
            )
            self._apply_cell(v, a)
            self._prepare_restart()
            result = runs(
                self.rspt_binary,
                self.run_prefix,
                fsq_conv=self.fsq_conv,
                e_conv=self.e_conv,
                max_iter=self.max_iter,
                max_solver_it=1,
                save=False,
                save_solver_it=False,
                verbosity=-1,
                **self.runs_kwargs,
            )
            if result["status"] in ("stopped", "interrupted"):
                raise RunInterrupted(f"SCF {result['status']}")
            if result["status"] != "converged":
                status = "diverged" if result.get("diverged") else "not-converged"
                self._archive(archive)
                return Evaluation(
                    status=status,
                    fsq=result.get("fsq"),
                    iterations=result.get("it"),
                    directory=archive,
                )
            ent = read_e_entropy("e_entropy", newer_than=started)
            energy = ent.ft if ent is not None else result["etot"]
            forces_h = self._force_iteration() if need_forces else None
            self._archive(archive)
        return Evaluation(
            status="ok",
            energy=float(energy),
            free_energy=float(ent.ft) if ent is not None else None,
            forces_h=None if forces_h is None else [float(f) for f in forces_h],
            fsq=result["fsq"],
            iterations=result["it"],
            directory=archive,
        )

    def apply(self, x, v=0.0, a=()):
        """Leave the directory set up for geometry (x, v, a) without running."""
        with working_directory(self.directory):
            write_deltatau(
                self.basis.split(np.asarray(x, float)),
                "deltatau",
                expected=self.basis.nharm_per_type,
            )
            self._apply_cell(v, a)

    @staticmethod
    def _cell_key(v, a):
        return (round(float(v), 14), tuple(round(float(t), 14) for t in a))

    def assume_cell(self, v=0.0, a=None):
        """Record that the files already describe the cell (v, a), so that
        evaluating there does not rewrite length_scale/strain_matrix/data."""
        if a is None:
            a = np.zeros(self.cell.nshape if self.cell is not None else 0)
        self._cell_state = self._cell_key(v, a)

    def _apply_cell(self, v, a):
        """Rewrite length_scale / strain_matrix and regenerate data."""
        if self.cell is None:
            return
        state = self._cell_key(v, a)
        if state == self._cell_state:
            return
        write_length_scale(self.cell.length_scale(v))
        write_strain_matrix(self.cell.strain_matrix(a))
        ensure_strain_include()
        stick = self.stick or find_rspt_binary("stick")
        if stick is None:
            raise RuntimeError("Cannot find RSPt's stick binary (set RSPTHOME)")
        with open("data.tmp", "wt") as out:
            subprocess.run([stick, "dataForm"], stdout=out, check=True)
        os.replace("data.tmp", "data")
        set_prnt_flag(STRAIN_FLAG, True)
        set_prnt_flag(FORCE_FLAG, False)
        self._cell_state = state

    def _prepare_restart(self):
        """Make runs() start a fresh SCF from the existing pot/eparm."""
        for name in ["convergence"] + jacob_files + [f + "_last" for f in last_files]:
            with contextlib.suppress(FileNotFoundError):
                os.remove(name)
        # recover from a force iteration that was killed half way
        for name in ("pot", "eparm"):
            if os.path.exists(name + ".relax_keep"):
                os.replace(name + ".relax_keep", name)
        with contextlib.suppress(ValueError):
            set_prnt_flag(FORCE_FLAG, False)
        if self.restart_density == "reset":
            try:
                reset_pot_iteration("pot")
            except ValueError as err:
                logger.warning(f"Could not reset the pot iteration counter: {err}")

    def _force_iteration(self):
        """One RSPt iteration with force output; pot/eparm are restored."""
        saved = {}
        for name in ("pot", "eparm"):
            if os.path.exists(name):
                shutil.copy(name, name + ".relax_keep")
                saved[name] = name + ".relax_keep"
        with contextlib.suppress(FileNotFoundError):
            os.remove("forces")
        set_prnt_flag(FORCE_FLAG, True)
        try:
            run_rspt(self.rspt_binary, self.run_prefix, check_rspt=False)
            with contextlib.suppress(FileNotFoundError):
                shutil.copy("out", "out.force")
            per_type = read_harmonic_file("forces")
        finally:
            set_prnt_flag(FORCE_FLAG, False)
            for name, backup in saved.items():
                os.replace(backup, name)
        counts = [len(p) for p in per_type]
        if counts != self.basis.nharm_per_type:
            raise RuntimeError(
                f"forces file has {counts} values per type, expected "
                f"{self.basis.nharm_per_type}"
            )
        return self.basis.flatten(per_type)

    def _archive(self, target):
        os.makedirs(target, exist_ok=True)
        for name in ARCHIVE_FILES + ["out.force"]:
            if os.path.exists(name):
                shutil.copy(name, os.path.join(target, name))
