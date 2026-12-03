"""
Convert any ASE-readable structure file into RSPt input.

Writes sym/symt.inp and can optionally drive the canonical RSPt setup chain
(symt -all, then stick) to produce a runnable calculation directory.
"""

import os
import subprocess
import sys

from pyRSPthon import config
from pyRSPthon.cli import _app
from pyRSPthon.setup.bz import METHODS, width_type

DESCRIPTION = (
    "Convert a structure file (CIF, POSCAR, xyz, ...) to RSPt input "
    "(sym/symt.inp), optionally running symt + stick."
)


def report_symmetry(atoms, rundir):
    """
    Cross-check the generated symcof against spglib, if available.
    """
    symcof_path = os.path.join(rundir, "symcof")
    if not os.path.exists(symcof_path):
        return
    try:
        from pyRSPthon.read.symcof import read_symcof, validate_against_spglib

        group = read_symcof(symcof_path)
        report = validate_against_spglib(atoms, group)
    except ImportError:
        print("spglib not installed; skipping symmetry validation.")
        return
    except Exception as err:
        print(f"Symmetry validation failed: {err}")
        return
    print(f"Space group (spglib): {report['spacegroup']}")
    print(
        f"Point-group operations: symt kept {report['symcof_order']}, "
        f"spglib finds {report['spglib_order']}"
    )
    if report.get("nonsymmorphic_ops"):
        print(
            f"  {len(report['nonsymmorphic_ops'])} of spglib's operations need a "
            "fractional translation (screw axis or glide plane); symt does not use those."
        )
    if report["weeded_ops"]:
        print(
            f"  {len(report['weeded_ops'])} operations were not kept by symt: a spin "
            "axis or different identity labels (up/dn) remove them, and so do "
            "positions that are not exact to machine precision (symt's tolerance; "
            "--symmetrize, or a larger --pad-tol for rounded special positions)."
        )
    if report["extra_ops"]:
        print(
            f"  WARNING: symcof contains {len(report['extra_ops'])} operations "
            "spglib does not find — check the structure!"
        )


def apply_basis(args):
    """
    Apply the [basis] of the input file to the freshly generated dataForm
    and data, so the input file stays the source of truth.
    """
    from pyRSPthon.basis import apply, spec_from_config

    spec = spec_from_config(getattr(args, "_config", {}) or {})
    if spec is None or not args.apply_basis:
        return
    warnings = []
    changed = apply(args.output_dir, spec, backup=False, warnings=warnings)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if changed:
        print(f"Applied [basis] from {args._config_path} to {', '.join(changed)}")


def bz_settings(args):
    """The dict make_all takes for the BZ integration, or None (keep symt's)."""
    if args.smearing is None:
        if args.smearing_width is not None or args.mp_order is not None:
            raise ValueError("--smearing-width/--mp-order need --smearing (smearing = ...)")
        return None
    return dict(method=args.smearing, width=args.smearing_width, mp_order=args.mp_order)


def add_arguments(parser):
    parser.add_argument("structure", type=str, help="Structure file to convert")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=".",
        type=str,
        help="Calculation directory to set up (default: current directory)",
    )
    parser.add_argument("--spinpol", action="store_true", help="Spin polarized")
    parser.add_argument(
        "--fullrel", action="store_true", help="Fully relativistic (spin-orbit)"
    )
    parser.add_argument(
        "--spinaxis",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Spin quantization axis (lattice coordinates)",
    )
    parser.add_argument(
        "--mtradii",
        type=int,
        default=None,
        help="Muffin-tin radius algorithm (0-3, see the RSPt manual)",
    )
    parser.add_argument("--lmax", type=int, default=None, help="Maximum l (default 8)")
    parser.add_argument(
        "--moments",
        action="append",
        default=[],
        metavar="SYMBOL=VALUE",
        help="Initial magnetic moment per element, e.g. --moments Fe=2.2",
    )
    parser.add_argument(
        "--symmetrize",
        action="store_true",
        help="Refine the cell with spglib before writing symt.inp",
    )
    parser.add_argument("--symprec", type=float, default=1e-5)
    parser.add_argument(
        "--pad-tol",
        type=float,
        default=1e-4,
        metavar="TOL",
        help="Write fractional coordinates within TOL of a multiple of 1/24 as that "
        "fraction in full (0.333333 from a CIF -> 1/3): symt compares positions to "
        "machine precision and misses symmetry otherwise. 0 writes them as given",
    )
    cell = parser.add_mutually_exclusive_group()
    cell.add_argument(
        "--primitive",
        dest="primitive",
        action="store_true",
        default=False,
        help="Reduce to the primitive cell with spglib (a CIF is usually read "
        "as the conventional cell)",
    )
    cell.add_argument(
        "--conventional",
        dest="primitive",
        action="store_false",
        help="Use the cell exactly as the structure file gives it (the default; "
        "overrides primitive = true in the input file)",
    )
    parser.add_argument(
        "--make-all",
        action="store_true",
        help="Run 'symt -all' and 'stick' to produce a runnable data file "
        "(needs the RSPt binaries)",
    )
    bz = parser.add_argument_group(
        "Brillouin-zone integration (with --make-all; written to "
        "dta/brillouin_zone_integration before 'make data')"
    )
    bz.add_argument(
        "--smearing",
        choices=list(METHODS),
        default=None,
        help="Integration method. symt's default is the tetrahedron method "
        "(pyrspthon kpts grid writes its tetra file); green.inp/DMFT need fermi. "
        "Default: keep symt's",
    )
    bz.add_argument(
        "--smearing-width",
        type=width_type,
        default=None,
        metavar="WIDTH",
        help="Smearing width: kT for fermi, the width for gaussian and "
        "methfessel-paxton. A number in Ry or with a unit: 2.5mRy, 0.03eV, 400K",
    )
    bz.add_argument(
        "--mp-order",
        type=int,
        default=None,
        metavar="N",
        help="Order of the Methfessel-Paxton smearing (default 1)",
    )
    parser.add_argument(
        "--fourier-grid",
        nargs=3,
        type=int,
        default=None,
        metavar=("N1", "N2", "N3"),
        help="With --make-all: the interstitial FFT mesh (dta/fourier_grid), when "
        "symt's is too coarse ('Fourier mesh is not dense enough' from pyrspthon scf)",
    )
    parser.add_argument(
        "--no-basis",
        dest="apply_basis",
        action="store_false",
        help="With --make-all: do not apply the [basis] section of the input file",
    )
    parser.add_argument(
        "--rspt-bin-dir",
        type=str,
        default=None,
        help="Directory holding the RSPt binaries (default: $RSPTHOME/bin or PATH)",
    )


SECTION = "structure"


def config_table(cfg):
    return config.section(cfg, "structure")


def run(args):
    from pyRSPthon.setup import (
        load_structure,
        make_all,
        prepare_atoms,
        reduction_note,
        write_input,
    )

    try:
        atoms = load_structure(
            args.structure,
            primitive=args.primitive,
            symmetrize=args.symmetrize,
            symprec=args.symprec,
        )
        bz = bz_settings(args)
        if not args.make_all:
            unused = [name for name, value in (("smearing", bz), ("fourier_grid", args.fourier_grid))
                      if value is not None]
            if unused:
                print(f"note: {' and '.join(unused)} not applied without --make-all "
                      "(make_all = true): written to dta/ before 'make data'", file=sys.stderr)
        note = reduction_note(atoms)
        if note:
            print(note)
        prepare_atoms(
            atoms,
            spinpol=args.spinpol,
            fullrel=args.fullrel,
            spinaxis=args.spinaxis,
            mtradii=args.mtradii,
            lmax=args.lmax,
            moments=args.moments,
        )
        padding = {}
        print(f"Wrote {write_input(atoms, args.output_dir, args.pad_tol, padding)}")
        if padding.get("padded"):
            print(f"  completed {padding['padded']} rounded coordinate(s) to exact "
                  f"fractions of 1/24 (largest change {padding['max_shift']:.1e}; "
                  "--pad-tol 0 keeps them as given)")

        if args.make_all:
            done = make_all(args.output_dir, args.rspt_bin_dir, bz=bz,
                            fourier_grid=args.fourier_grid)
            print(f"In {args.output_dir}: {'; '.join(done)}")
            report_symmetry(atoms, args.output_dir)
            apply_basis(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        _app.error(err)
        return 1
    return 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
