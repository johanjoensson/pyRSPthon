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
    and data, so the input file stays the source of truth. First the input
    file gets pyrspthon's default basis (write_default_basis) for every
    type its [basis] leaves out, and the default tails if it has none, so
    the basis RSPt runs with is always spelled out there.
    """
    from pyRSPthon.basis import BasisSpec, apply, spec_from_config

    if not args.apply_basis:
        return
    cfg = getattr(args, "_config", None) or {}
    path = write_default_basis(args, spec_from_config(cfg))
    if path is not None:
        cfg = config.load_config(path)
        args._config, args._config_path = cfg, path
    spec = spec_from_config(cfg) or BasisSpec()
    spec.pin_all = True
    warnings = []
    changed = apply(args.output_dir, spec, backup=False, warnings=warnings)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if changed:
        print(f"Applied [basis] from {args._config_path} to {', '.join(changed)}")


BASIS_NOTE = """\
# [basis]: written by `pyrspthon init` from symt's orbitals and core, with
# pyrspthon's default tails (all negative: a positive kappa^2 has a pole at
# |k+G|^2 = kappa^2 that can wreck the SCF on dense meshes) and three tails
# for every valence (set 1) orbital. Edit it freely: `pyrspthon init` applies
# it after every symt run, `pyrspthon basis apply` in a set-up directory.
"""


def write_default_basis(args, spec):
    """
    Add pyrspthon's default basis to the input file for the types of the
    fresh dataForm that spec (the input file's [basis], or None) does not
    cover, and the default tails when [basis] has no tails. Creates
    pyrspthon.toml in the calculation directory when there is no input
    file. Returns the path written, or None when nothing was missing.
    """
    import re

    from pyRSPthon.basis import spec_to_toml
    from pyRSPthon.basis.spec import DEFAULT_TAILS, default_spec, resolve_types
    from pyRSPthon._toml import toml_value
    from pyRSPthon.datafile import DataFile

    datafile = DataFile.read(os.path.join(args.output_dir, "dataForm"))
    covered = set(resolve_types(datafile, spec)) if spec is not None else set()
    missing = [t.index for t in datafile.types if t.index not in covered]
    need_tails = spec is None or spec.tails is None
    if not missing and not need_tails:
        return None
    dspec, comments = default_spec(datafile, missing)
    path = getattr(args, "_config_path", None) or os.path.join(args.output_dir, config.CONFIG_NAME)
    text = ""
    if os.path.exists(path):
        with open(path) as f:
            text = f.read()
    if text and not text.endswith("\n"):
        text += "\n"
    tails_line = (f"tails = {toml_value(list(DEFAULT_TAILS))}"
                  "    # tail energies kappa^2 (Ry), referred to by number")
    if spec is None:
        text += ("\n" if text else "") + BASIS_NOTE + spec_to_toml(dspec, comments)
    else:
        if need_tails:
            header = re.search(r"^\[basis\][ \t]*(#.*)?$", text, re.M)
            first = re.search(r"^\[basis\.types\.", text, re.M)
            if header:
                text = text[:header.end()] + "\n" + tails_line + text[header.end():]
            elif first:  # only [basis.types.X] tables: [basis] goes before them
                text = text[:first.start()] + "[basis]\n" + tails_line + "\n\n" + text[first.start():]
            else:
                text += "\n[basis]\n" + tails_line + "\n"
        if missing:
            text += ("\n# added by `pyrspthon init`: pyrspthon's default basis for the "
                     "types [basis] leaves out\n") + spec_to_toml(dspec, comments, header=False)
    with open(path, "w") as f:
        f.write(text)
    what = []
    if need_tails:
        what.append("tails")
    if missing:
        what.append("[basis.types." + "], [basis.types.".join(dspec.types) + "]")
    print(f"Wrote pyrspthon's default {' and '.join(what)} to {path}")
    return path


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
        metavar="KEY=VALUE",
        help="Initial magnetic moment per element or per site (1-based, in file "
        "order; a site overrides its element): a number, whose sign gives the up/dn "
        "label of symt.inp and whose size the spin split of the starting density, "
        "or symt's own tag up/dn (Hund's rule). E.g. --moments Fe=2.2, --moments 1=up "
        "--moments 2=dn. Input file: moments = { Fe = 2.2 } or { 1 = \"up\", 2 = \"dn\" }",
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
        "--reduce",
        dest="reduce",
        action="store_true",
        default=False,
        help="Reduce the cell by its symmetry to the primitive cell with spglib "
        "(a CIF is usually read as the conventional cell). By element only: "
        "never for a magnetic supercell",
    )
    cell.add_argument(
        "--no-reduce",
        dest="reduce",
        action="store_false",
        help="Use the cell exactly as the structure file gives it (the default; "
        "overrides reduce = true in the input file)",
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
        "--atomdens-only",
        action="store_true",
        help="Only rewrite the atom/ inputs from [atoms] and the moments and rebuild "
        "atomdens (after symt -all ran; the up/dn labels in sym/symt.inp must not change)",
    )
    parser.add_argument(
        "--no-basis",
        dest="apply_basis",
        action="store_false",
        help="With --make-all: keep symt's dataForm and data as they are (no [basis], "
        "and symt's iest 0 on the basis channels instead of -1)",
    )
    parser.add_argument(
        "--rspt-bin-dir",
        type=str,
        default=None,
        help="Directory holding the RSPt binaries (default: $RSPTHOME/bin or PATH)",
    )


SECTION = "structure"


def config_table(cfg):
    table = config.section(cfg, "structure")
    moments = table.get("moments")
    if isinstance(moments, dict):
        bad = [k for k, v in moments.items() if isinstance(v, (bool, dict, list))]
        if bad:
            raise config.ConfigError(
                f"[structure] moments.{bad[0]}: expected a number or \"up\"/\"dn\""
            )
        table["moments"] = [f"{key}={value}" for key, value in moments.items()]
    elif moments is not None:
        raise config.ConfigError(
            "[structure] moments: expected a table, e.g. moments = { Fe = 2.2 } or "
            "{ 1 = \"up\", 2 = \"dn\" } (element or site number = moment or up/dn)"
        )
    return table


def atom_starts(atoms, args):
    """{(Z, label): Start} from the moments and the [atoms] section."""
    from pyRSPthon.setup.atomdens import site_starts, spec_from_config

    return site_starts(atoms, spec_from_config(getattr(args, "_config", None) or {}))


def check_labels(atoms, rundir):
    """The up/dn labels of atoms must be those symt.inp was written with."""
    from pyRSPthon.ase import read_symt
    from pyRSPthon.ase.atoms import moment_string

    path = os.path.join(rundir, "sym", "symt.inp")
    if not os.path.exists(path):
        raise RuntimeError(f"{path} not found: run pyrspthon init (with make_all) first")
    written = read_symt(path).info.get("labels")
    labels = atoms.info.get("labels", [None] * len(atoms))
    wanted = [moment_string(m, lab) for m, lab in zip(atoms.get_initial_magnetic_moments(), labels)]
    if written is not None and list(written) != wanted:
        raise ValueError(
            "the moments give other up/dn labels than sym/symt.inp has "
            f"({' '.join(wanted)} instead of {' '.join(written)}): run pyrspthon init "
            "without --atomdens-only"
        )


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
            reduce=args.reduce,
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
        starts = atom_starts(atoms, args)
        if args.atomdens_only:
            from pyRSPthon.setup import remake_atomdens

            check_labels(atoms, args.output_dir)
            changed = remake_atomdens(args.output_dir, args.rspt_bin_dir, starts)
            what = f"rewrote {', '.join(changed)}; " if changed else ""
            print(f"In {args.output_dir}: {what}atomdens rebuilt")
            return 0
        padding = {}
        print(f"Wrote {write_input(atoms, args.output_dir, args.pad_tol, padding)}")
        if padding.get("padded"):
            print(f"  completed {padding['padded']} rounded coordinate(s) to exact "
                  f"fractions of 1/24 (largest change {padding['max_shift']:.1e}; "
                  "--pad-tol 0 keeps them as given)")

        if args.make_all:
            done = make_all(args.output_dir, args.rspt_bin_dir, bz=bz,
                            fourier_grid=args.fourier_grid, starts=starts)
            print(f"In {args.output_dir}: {'; '.join(done)}")
            report_symmetry(atoms, args.output_dir)
            apply_basis(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        _app.error(err)
        return 1
    if starts and not args.make_all:
        print("note: [atoms] and the moment sizes go into the atom/ inputs, which "
              "symt -all writes: use make_all = true (or --atomdens-only afterwards)",
              file=sys.stderr)
    return 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
