"""
Structural relaxation with RSPt: internal positions (deltatau) and/or the
cell (volume + symmetry-allowed shape), with or without forces.
"""

import logging
import subprocess
import sys
import numpy as np

from pyRSPthon import config
from pyRSPthon.cli import _app
from pyRSPthon.relax.engine import RunInterrupted
from pyRSPthon.run.binaries import resolve_command


def add_launcher_args(p):
    p.add_argument("runcommand", nargs="+",
                   help="RSPt executable, optionally preceded by launcher arguments "
                        "(or command in [launcher] of pyrspthon.toml)")
    p.add_argument("--run-prefix", default="", metavar="CMD", help='Launcher command (ex. "mpirun -n 64")')
    p.add_argument("-f", "--fsq-conv", type=float, default=1e-9, help="SCF fsq convergence")
    p.add_argument("-i", "--max-iter", type=int, default=80, help="Max SCF iterations per geometry")
    p.add_argument("--restart-density", choices=["keep", "reset"], default="reset",
                   help="reset: reuse pot/eparm with a fresh iteration counter (default); keep: leave the counter (can falsely converge)")
    p.add_argument("--max-core-leakage", type=float, default=1e-3)
    p.add_argument("--warn-node-count", action="store_true",
                   help="Only warn about energy parameters with the wrong number of nodes "
                   "(channels without basis functions with a node too many only warn anyway)")
    p.add_argument("--no-check-rspt", action="store_false", dest="check_rspt")


def _scf_kwargs(args):
    exe, prefix = resolve_command(args.runcommand, args.run_prefix)
    return dict(
        rspt_binary=[exe],
        run_prefix=prefix,
        fsq_conv=args.fsq_conv,
        max_iter=args.max_iter,
        restart_density=args.restart_density,
        max_core_leakage=args.max_core_leakage,
        check_rspt=args.check_rspt,
        warn_node_count=args.warn_node_count,
    )


def add_constraint_args(p):
    p.add_argument("--fix", action="append", default=[], metavar="SPEC",
                   help="Keep atoms/coordinates at their starting values: atom number in "
                        "sym/symt.inp (1-based) or type:N, optionally :COMPONENTS from "
                        "xyz (cartesian) / abc (lattice). Ex. --fix 1 --fix 3:z --fix 2-4:xy "
                        "--fix type:2. Symmetry-equivalent atoms are constrained too.")
    p.add_argument("--fix-cell", action="append", default=[], metavar="WHAT",
                   help="Keep cell quantities fixed: volume, shape, a, b, c (lattice lengths); "
                        "repeat or comma separate")


def cmd_info(args):
    from pyRSPthon.relax.engine import RSPtEngine
    from pyRSPthon.relax.relax import load_system, setup_constraints

    basis, cell, data = load_system(args.directory)
    engine = RSPtEngine(args.directory, basis)
    level, reason = engine.forces_supported()
    print(f"Length scale: {data.length_scale} Bohr")
    print(f"Internal degrees of freedom per type: {basis.nharm_per_type}")
    print(f"Rigid-translation zero modes: {len(basis.translation_modes())}")
    print(f"Allowed cell shape modes: {cell.nshape}")
    print(f"Forces: {level} ({reason})")
    if args.fix or args.fix_cell:
        from pyRSPthon.relax.harmonics import DisplacementBasis

        cons = setup_constraints(args.directory, basis, cell, args.fix, args.fix_cell)
        reduced = DisplacementBasis(basis.B @ cons.Q, [cons.nfree], basis.type_of_site)
        print("With constraints:")
        print(f"  Free internal degrees of freedom: {cons.nfree} of {basis.ndof}")
        print(f"  Rigid-translation zero modes: {len(reduced.translation_modes())}")
        print(f"  Free cell parameters: {cons.nfree_cell} of {1 + cell.nshape} (volume + shape)")
        for line in cons.describe(basis):
            print(f"  {line}")


def cmd_check_forces(args):
    from pyRSPthon.relax.check import check_forces
    from pyRSPthon.relax.engine import RSPtEngine
    from pyRSPthon.relax.relax import load_system, read_start_coefficients

    basis, cell, _ = load_system(args.directory)
    engine = RSPtEngine(args.directory, basis, **_scf_kwargs(args))
    x = read_start_coefficients(args.directory, basis)
    x = x + args.displace
    for row in check_forces(engine, x, args.delta):
        print("dof {dof}: force-gradient {force_gradient:+.6f}  "
              "finite-difference {fd_gradient:+.6f}  ratio {ratio:.3f}".format(**row))


def cmd_run(args):
    from pyRSPthon.relax.relax import relax

    result = relax(
        args.directory,
        positions=not args.cell_only,
        cell=args.cell or args.cell_only,
        forces=args.forces,
        fmax=args.fmax,
        etol=args.etol,
        max_steps=args.max_steps,
        fd_delta=args.fd_delta,
        cell_box=args.cell_box,
        max_cell_steps=args.max_cell_steps,
        mt_radii=args.mt_radii,
        method=args.method,
        fix_atoms=args.fix,
        fix_cell=args.fix_cell,
        **_scf_kwargs(args),
    )
    print(f"{result['status']}: E = {result['energy']:.8f} Ry after {result['nruns']} RSPt evaluations")
    print(f"deltatau coefficients: {np.array2string(result['x'], precision=6)}")
    if args.cell or args.cell_only:
        print(f"volume parameter v = {result['v']:.6f}, shape = {np.array2string(result['a'], precision=6)}")
    return 0 if result["converged"] else 2


def add_arguments(parser):
    parser.add_argument("-d", "--directory", default=".", help="Calculation directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="Show allowed degrees of freedom and force support "
                                    "(with --fix/--fix-cell: what the constraints leave free)")
    add_constraint_args(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("check-forces", help="Compare RSPt forces with finite differences")
    add_launcher_args(p)
    p.add_argument("--delta", type=float, default=0.002, help="Finite-difference step (deltatau units)")
    p.add_argument("--displace", type=float, default=0.0,
                   help="Offset added to all coefficients before checking (forces vanish at the minimum)")
    p.set_defaults(func=cmd_check_forces)

    p = sub.add_parser("run", help="Relax the structure")
    add_launcher_args(p)
    p.add_argument("--cell", action="store_true", help="Also relax volume and symmetry-allowed shape")
    p.add_argument("--cell-only", action="store_true", help="Relax only the cell")
    p.add_argument("--forces", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--fmax", type=float, default=1e-3, help="Force convergence (Ry/Bohr)")
    p.add_argument("--etol", type=float, default=1e-7, help="Energy tolerance (Ry)")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--cell-box", type=float, default=0.02, help="Initial trust box of the cell search (log-volume / strain units)")
    p.add_argument("--max-cell-steps", type=int, default=8)
    p.add_argument("--fd-delta", type=float, default=0.002)
    p.add_argument("--method", choices=["auto", "ase-bfgs", "ase-fire", "trust-bfgs", "nelder-mead"],
                   default="auto",
                   help="Optimiser of the positions. auto: ase-bfgs with forces (trust-bfgs without "
                        "sym/symt.inp), finite-difference trust-bfgs energy-only. ase-*: ASE optimiser, "
                        "--fmax is the max per-atom force, a failed SCF stops the run. trust-bfgs: "
                        "rejects bad steps and recovers from failed SCFs, --fmax per coefficient. "
                        "nelder-mead: derivative-free, energy-only")
    p.add_argument("--mt-radii", choices=["keep", "fixed"], default="keep",
                   help="fixed: make the muffin-tin radii absolute so they do not follow the volume")
    add_constraint_args(p)
    p.set_defaults(func=cmd_run)


SECTION = "relax"


def config_table(cfg):
    return config.section(cfg, "relax", launcher=True)


def run(args):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return args.func(args) or 0
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError, RunInterrupted) as err:
        _app.error(err)
        return 1


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
