"""
Show and change the LMTO basis and core configuration of a calculation.

The basis is described in the [basis] section of pyrspthon.toml and applied
to dataForm and data (both: `make data` rebuilds data from dataForm).
Start from the current basis with `pyrspthon basis show >> pyrspthon.toml`.
"""

import os
import sys

from pyRSPthon.cli import _app

EPILOG = """\
example ([basis] in pyrspthon.toml): Ni 3s and 3p as semicore states
  [basis.types.Ni]
  core = "[Ne] 3s=0 3p=0"     # occupation 0: kept as reference levels
  orbitals = { "4s" = [1, 2], "4p" = [1, 2], "3d" = [1, 2], "3s" = [1, 2], "3p" = [1, 2] }

core states:  "[Ar]" noble-gas core, "3d" full shell, "3p=0" empty,
              "5f5/2=2" one j with an occupation, or
              { state = "5f5/2=2", flag = 2 } with a core flag
orbitals:     "nl" = [tail numbers]; per l the highest n is energy set 1,
              the next n set 2 (semicore), ...
tails:        [basis] tails = [kappa^2, ...] in Ry, numbered from 1
iest:         { "4s" = 20 } energy-parameter flags per orbital (default 0)
Types not mentioned keep their basis. Keys: element, type label, or type
number (see `pyrspthon basis show`)."""


def add_arguments(parser):
    parser.add_argument(
        "-d", "--directory", default=".", metavar="DIR", help="Calculation directory"
    )
    sub = parser.add_subparsers(dest="action", metavar="ACTION", required=True)

    p = sub.add_parser(
        "show",
        help="Print the current basis as a [basis] section for pyrspthon.toml",
    )
    p.add_argument(
        "--file",
        default=None,
        help="Read this data file (default: DIR/dataForm, else DIR/data)",
    )
    p.set_defaults(func=cmd_show)

    p = sub.add_parser(
        "diff", help="Show what applying [basis] from pyrspthon.toml would change"
    )
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("apply", help="Apply [basis] from pyrspthon.toml to dataForm and data")
    p.add_argument("--no-backup", dest="backup", action="store_false",
                   help="Do not keep the first version as <file>.orig")
    p.add_argument(
        "--reset",
        action="store_true",
        help="Move the SCF state aside (pot, eparm, *_last, convergence, jacob*; as *.prebasis) so the next SCF starts from atomic densities",
    )
    p.set_defaults(func=cmd_apply)


def run(args):
    from pyRSPthon.basis import BasisSpecError
    from pyRSPthon.datafile import DataFileError

    try:
        return args.func(args)
    except (BasisSpecError, DataFileError, OSError) as err:
        _app.error(err)
        return 1


def _spec(args):
    from pyRSPthon.basis import spec_from_config

    if args._config_path is None:
        raise FileNotFoundError(
            f"no pyrspthon.toml in {args.directory!r} (or --input); "
            "start one with `pyrspthon basis show > pyrspthon.toml`"
        )
    spec = spec_from_config(args._config)
    if spec is None:
        raise FileNotFoundError(f"{args._config_path} has no [basis] section")
    return spec


def cmd_show(args):
    from pyRSPthon.basis import spec_from_datafile, spec_to_toml
    from pyRSPthon.datafile import DataFile

    fname = args.file
    if fname is None:
        for name in ("dataForm", "data"):
            if os.path.exists(os.path.join(args.directory, name)):
                fname = os.path.join(args.directory, name)
                break
        else:
            raise FileNotFoundError(f"no dataForm or data in {args.directory!r}")
    from pyRSPthon.basis import BasisSpecError, validate

    datafile = DataFile.read(fname)
    spec = spec_from_datafile(datafile)
    try:
        notes = validate(datafile)
    except BasisSpecError as err:
        notes = [f"RSPt would reject this file: {err}"]
    comments = {}
    for key in spec.types:
        types = [
            t for t in datafile.types
            if key in (t.element, t.label, str(t.index))
        ]
        comments[key] = "; ".join(
            f"type {t.index} ({t.label}), {t.natom} atom(s), Z = {t.z:g}" for t in types
        )
    print(f"# Basis of {fname}: {len(datafile.types)} type(s), {datafile.nsets} energy set(s), "
          f"zval = {datafile.zval:g}")
    for note in notes:
        print("# warning: " + note.replace("\n", "\n# "))
    print(spec_to_toml(spec, comments), end="")
    return 0


def _report_green(directory):
    from pyRSPthon.read.greeninp import ERROR
    from pyRSPthon.cli.rspt_verify import green_inp_files
    from pyRSPthon.verify import verify_green

    for fname in green_inp_files(directory):
        try:
            findings = verify_green(directory, fname)
        except Exception:  # the verifier must never block a basis change
            continue
        errors = [f for f in findings if f.level == ERROR]
        for finding in errors:
            print(f"warning: {fname} no longer matches the basis: {finding}", file=sys.stderr)


def _warn(warnings):
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)


def cmd_diff(args):
    from pyRSPthon.basis import diff, plan

    warnings = []
    changes = plan(args.directory, _spec(args), warnings=warnings)
    _warn(warnings)
    text = diff(changes)
    if text:
        print(text)
    else:
        print("The basis is already as specified; nothing to change.")
    return 0


def cmd_apply(args):
    from pyRSPthon.basis import apply, reset_restart_files

    warnings = []
    changed = apply(args.directory, _spec(args), backup=args.backup, warnings=warnings)
    _warn(warnings)
    if changed:
        print(f"Updated {', '.join(changed)}" + (" (backups: *.orig)" if args.backup else ""))
        _report_green(args.directory)
    else:
        print("The basis is already as specified; nothing to change.")
    if args.reset:
        moved = reset_restart_files(args.directory)
        if moved:
            print(f"Moved {', '.join(moved)} aside (*.prebasis); the SCF starts from atomic densities")
    elif changed:
        present = [n for n in ("pot", "eparm") if os.path.exists(os.path.join(args.directory, n))]
        if present:
            print(
                f"warning: {', '.join(present)} belong to the old basis; rerun with --reset "
                "(or remove them) to start the SCF afresh",
                file=sys.stderr,
            )
    return 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv, prog="pyrspthon basis"))


if __name__ == "__main__":
    main()
