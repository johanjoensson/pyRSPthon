"""
Write, check and show the pyrspthon.toml input file.

`pyrspthon config template` writes the commented template;
`pyrspthon config init STRUCTURE` writes the same template with the
settings that follow from a structure file (cell, k-mesh, band path, ...)
filled in, as a starting point for a new calculation.
"""

import datetime
import os
import re
import sys

from pyRSPthon import config as _config
from pyRSPthon.cli import _app
from pyRSPthon.setup.bz import METHODS, width_type

TEMPLATE = '''\
# pyrspthon input file. Every pyrspthon command reads its section(s) from
# here; command line flags override these settings. Keys are the long
# option names of the command (see `pyrspthon <command> --help`), with
# dashes or underscores. Relative paths are relative to this file.
# Check the file with `pyrspthon config show`.

[launcher]                      # used by scf, run and relax
command = "rspt"                # ex. "mpirun -n 64 rspt"
# run_prefix = "srun -n 128"

[structure]                     # pyrspthon init
# structure = "POSCAR"          # any ASE-readable file
# spinpol = true
# fullrel = false
# lmax = 8
# moments = { Fe = 2.2 }        # per element or site number: a moment, or "up"/"dn" (symt's tags)
# symmetrize = true
# reduce = true                 # reduce the cell by symmetry (spglib; never a magnetic supercell)
# pad_tol = 1e-4                # complete rounded special positions (0.333333 -> 1/3)
# make_all = true               # run symt -all + stick (and apply [basis])
# smearing = "tetrahedron"      # BZ integration: tetrahedron, fermi, gaussian, methfessel-paxton
# smearing_width = 0.0025       # Ry (kT for fermi; not for tetrahedron); or "2.5mRy", "400K"
# mp_order = 1                  # methfessel-paxton only
# fourier_grid = [40, 40, 40]   # interstitial FFT mesh, when symt's is too coarse

[kpoints.grid]                  # pyrspthon kpts grid
# nk = [12, 12, 12]
# time_reversal = false

[kpoints.path]                  # pyrspthon kpts path
# path = "GXWLG"
# points_per_segment = 20

[scf]                           # pyrspthon scf
fsq_conv = 1e-9
max_iter = 80
# e_conv = 1e-6
# max_solver_it = 1             # DMFT: RSPt runs per SCF iteration
# save = false
# warn_node_count = true        # wrong node count on a basis channel: warn instead of stopping

[run]                           # pyrspthon run (a single RSPt invocation)
# keep_density = true           # restore pot/eparm/sig afterwards

[relax]                         # pyrspthon relax (all subcommands)
# fix = ["1", "3:z"]
# [relax.run]
# cell = true
# fmax = 1e-3
# method = "auto"

[verify]                        # pyrspthon verify
# strict = false

[plot]                          # style of all plot commands
# palette = "..."
# dpi = 200
# figsize = [6.0, 4.0]
# [plot.band]                   # one plot command
# emin = -0.5
# emax = 0.5

# [atoms.Ni]                    # starting atoms for atomdens (an element, or [atoms.Ni.up])
# configuration = "[Ar] 3d=8 4s=2"            # replaces symt's shells; "3d=5,3": majority,minority

# [basis]                       # LMTO basis and core (pyrspthon basis --help)
# tails = [-0.3, -1.5, -2.3]    # tail energies kappa^2 (Ry), the default; referred to by number (1-based)
# [basis.types.Ni]              # an element, a type label or a type number
#                               # (`pyrspthon basis show` prints the current basis)
# orbitals = ["4s", "4p", "3d", "3s", "3p"]   # default tails; or { "4s" = [1, 2, 3], ... }
#                               # semicore (3s, 3p) leaves the core by itself
# sets = [["4s", "4p", "3d"], ["3s", "3p"]]   # energy sets (default: highest n of each l in set 1)
# iest = { "4s" = 20, "4p" = 21 }   # basis channels default to -1 (band centre)
# core = "[Ne] 3s=0 3p=0"       # core states, when symt's need changing
'''


_HEADER = re.compile(r"^(#\s*)?\[([\w.\-]+)\]")
_SETTING = re.compile(r"^(#\s*)?([A-Za-z_][\w\-]*)\s*=\s*(.*?)(?:\s+#\s?(.*))?$")
_COMMENT_COLUMN = 32


def _setting_line(key, value, comment=None, commented=False):
    from pyRSPthon._toml import toml_value

    text = f"{'# ' if commented else ''}{key} = {toml_value(value)}"
    if comment:
        text = f"{text:<{_COMMENT_COLUMN - 1}} # {comment}" if len(text) < _COMMENT_COLUMN else f"{text}  # {comment}"
    return text


def render_template(values=None, notes=None, hints=None, header=None, basis=None):
    """
    The pyrspthon.toml template text with settings filled in.

    values: {(section, key): value} written as active settings;
    hints: {(section, key): value} written commented out (suggestions);
    notes: {(section, key): comment} replacing the line's comment;
    header: comment lines put first; basis: [basis] text replacing the
    commented [basis] example. Template lines for a key are replaced;
    keys the template lacks are added at the end of their section.
    With no arguments this is exactly TEMPLATE.
    """
    values = values or {}
    hints = hints or {}
    notes = notes or {}
    pending = dict.fromkeys(list(values) + [k for k in hints if k not in values])

    def line_for(section, key, old_comment=None):
        pending.pop((section, key), None)
        comment = notes.get((section, key), old_comment)
        if (section, key) in values:
            return _setting_line(key, values[(section, key)], comment)
        return _setting_line(key, hints[(section, key)], comment, commented=True)

    out = []
    section = None
    section_end = {}  # section -> index in out after its last setting line

    for line in TEMPLATE.splitlines():
        if basis is not None and section == "basis":
            continue
        header_match = _HEADER.match(line)
        if header_match:
            section = header_match.group(2)
            if basis is not None and section == "basis":
                out.append(basis.rstrip("\n"))
                continue
            out.append(line)
            section_end[section] = len(out)
            continue
        setting = _SETTING.match(line)
        if setting and section is not None:
            key = setting.group(2).replace("-", "_")
            if (section, key) in values or (section, key) in hints:
                out.append(line_for(section, key, setting.group(4)))
                section_end[section] = len(out)
                continue
            out.append(line)
            section_end[section] = len(out)
            continue
        out.append(line)

    # Keys the template has no line for: append to their section.
    for section_name in reversed(list(section_end)):
        extra = [k for k in pending if k[0] == section_name]
        if extra:
            at = section_end[section_name]
            out[at:at] = [line_for(*k) for k in extra]
    if pending:
        missing = ", ".join(f"[{s}] {k}" for s, k in pending)
        raise ValueError(f"no section in the template for {missing}")

    text = "\n".join(out) + "\n"
    if header:
        text = "".join(f"# {line}\n" for line in header) + "#\n" + text
    return text


def add_arguments(parser):
    parser.add_argument(
        "-d",
        "--directory",
        default=".",
        metavar="DIR",
        help="Calculation directory (where pyrspthon.toml is looked for)",
    )
    sub = parser.add_subparsers(dest="action", metavar="ACTION", required=True)
    p = sub.add_parser("template", help="Write a commented pyrspthon.toml")
    p.add_argument("-o", "--output", default=None, help="File to write (default: DIR/pyrspthon.toml)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing file")
    p.set_defaults(func=write_template)
    p = sub.add_parser(
        "init",
        help="Write a pyrspthon.toml pre-filled from a structure file "
        "(`pyrspthon init` then writes sym/symt.inp from it)",
    )
    p.add_argument("structure", help="Structure file (CIF, POSCAR, ...; anything ASE reads)")
    p.add_argument("-o", "--output", default=None, help="File to write (default: DIR/pyrspthon.toml)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing file")
    p.add_argument(
        "--reduce",
        action="store_true",
        help="Reduce the cell by its symmetry to the primitive cell with spglib "
        "(and write reduce = true). By default the structure is used exactly as given",
    )
    p.add_argument(
        "--symmetrize",
        action="store_true",
        help="Refine the structure with spglib first",
    )
    p.add_argument("--symprec", type=float, default=1e-5, help="spglib symmetry tolerance (Å)")
    p.add_argument(
        "--kspacing",
        type=float,
        default=None,
        metavar="DK",
        help="k-point spacing (1/Å, no 2π) for [kpoints.grid] nk (default: 0.03)",
    )
    p.add_argument(
        "--smearing",
        choices=list(METHODS),
        default="tetrahedron",
        help="BZ integration method to write (default: tetrahedron, symt's; "
        "pyrspthon kpts grid writes the tetra file it needs. green.inp/DMFT "
        "need fermi)",
    )
    p.add_argument(
        "--smearing-width",
        type=width_type,
        default=None,
        metavar="WIDTH",
        help="Smearing width in Ry, or with a unit: 2.5mRy, 0.03eV, 400K "
        "(kT for fermi; default 0.0025 Ry)",
    )
    p.add_argument("--mp-order", type=int, default=None, metavar="N",
                   help="Methfessel-Paxton order (with --smearing methfessel-paxton)")
    p.add_argument(
        "--with-basis",
        action="store_true",
        help="Run symt and stick in a scratch directory and write pyrspthon's "
        "default basis (symt's orbitals, default tails) into [basis] (needs the "
        "RSPt binaries; without it `pyrspthon init` writes [basis] itself)",
    )
    p.add_argument(
        "--rspt-bin-dir",
        default=None,
        help="Directory holding the RSPt binaries (default: $RSPTHOME/bin or PATH)",
    )
    p.set_defaults(func=write_initial)
    p = sub.add_parser(
        "show",
        help="Check the input file and show the settings each command gets from it",
    )
    p.set_defaults(func=show)


def run(args):
    return args.func(args)


def write_template(args):
    output = args.output or os.path.join(args.directory, _config.CONFIG_NAME)
    if os.path.exists(output) and not args.force:
        _app.error(f"{output} exists; pass --force to overwrite it")
        return 1
    with open(output, "w") as f:
        f.write(render_template())
    print(f"Wrote {output}")
    return 0


def default_basis(atoms, bin_dir=None):
    """
    pyrspthon's default basis for atoms as [basis] text: symt -all and
    stick run in a scratch directory, the resulting dataForm is read back
    and given the default tails (pyRSPthon.basis.spec.default_spec).
    """
    import tempfile

    from pyRSPthon.basis import default_spec, spec_to_toml
    from pyRSPthon.datafile import DataFile
    from pyRSPthon.setup import make_all, write_input

    with tempfile.TemporaryDirectory(prefix="pyrspthon-basis-") as scratch:
        write_input(atoms.copy(), scratch)
        make_all(scratch, bin_dir, atomdens=False)
        for name in ("dataForm", os.path.join("dta", "dataForm"), "data"):
            path = os.path.join(scratch, name)
            if os.path.exists(path):
                datafile = DataFile.read(path)
                break
        else:
            raise RuntimeError("symt and stick produced no dataForm or data")
    spec, comments = default_spec(datafile)
    text = spec_to_toml(spec, comments)
    return (
        "# [basis]: pyrspthon's default basis for this structure (`pyrspthon basis\n"
        "# --help`): symt's orbitals and core from a non-spin-polarized, scalar-\n"
        "# relativistic symt run, all-negative tails, three tails per valence orbital.\n"
        "# `pyrspthon init` applies it after every symt run (and writes it itself\n"
        "# when [basis] is missing); edit it here. Regenerate it (config init\n"
        "# --with-basis --force) if you change spinpol, fullrel or lmax.\n" + text
    )


def write_initial(args):
    import subprocess

    from pyRSPthon.setup import load_structure, reduction_note
    from pyRSPthon.setup.defaults import DEFAULT_KSPACING, header_lines, suggest_settings

    output = args.output or os.path.join(args.directory, _config.CONFIG_NAME)
    if os.path.exists(output) and not args.force:
        _app.error(f"{output} exists; pass --force to overwrite it")
        return 1
    kspacing = DEFAULT_KSPACING if args.kspacing is None else args.kspacing
    if args.smearing == "tetrahedron" and (args.smearing_width is not None or args.mp_order is not None):
        _app.error("--smearing-width/--mp-order are for a smearing method; the default "
                   "is the tetrahedron method (--smearing fermi, gaussian, ...)")
        return 1
    try:
        atoms = load_structure(
            args.structure,
            reduce=args.reduce,
            symmetrize=args.symmetrize,
            symprec=args.symprec,
        )
        note = reduction_note(atoms)
        if note:
            print(note)
        values, notes, hints = suggest_settings(
            atoms,
            args.structure,
            toml_dir=os.path.dirname(os.path.abspath(output)),
            kspacing=kspacing,
            reduce=args.reduce,
            symmetrize=args.symmetrize,
            symprec=args.symprec,
            smearing=args.smearing,
            smearing_width=args.smearing_width,
            mp_order=args.mp_order,
        )
        header = header_lines(atoms, args.structure, args.reduce, args.symprec)
        header.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
        basis = default_basis(atoms, args.rspt_bin_dir) if args.with_basis else None
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        _app.error(err)
        return 1
    with open(output, "w") as f:
        f.write(render_template(values, notes, hints, header=header, basis=basis))
    print(f"Wrote {output}: {atoms.get_chemical_formula()}, {len(atoms)} atom(s), "
          f"nk = {values[('kpoints.grid', 'nk')]}, "
          f"path {values.get(('kpoints.path', 'path'), '(none: see the comment)')}")
    if hints:
        print("Suggestions left commented out: " + ", ".join(f"[{s}] {k}" for s, k in hints))
    print(
        "Next: `pyrspthon init` (symt.inp, symt -all, BZ integration, data, atomdens), "
        "`pyrspthon kpts grid` (spts, tetra), `pyrspthon scf`; for bands `pyrspthon kpts path`"
    )
    return 0


def _settings(parser, path=()):
    """
    (subcommand path, dest, value, origin) of every setting the input file
    gave in a parser tree.
    """
    for dest, (value, origin) in sorted(getattr(parser, "_config_set", {}).items()):
        yield path, dest, value, origin
    for name, sub in _app.subparsers(parser).items():
        if not getattr(sub, "_lazy", False):
            yield from _settings(sub, path + (name,))


def check(cfg, path):
    """
    Validate every command section of cfg. Returns a list of
    (command, settings or None, error or None).
    """
    from pyRSPthon.cli.main import COMMANDS, SECTION_NAMES, build_parser

    base_dir = os.path.dirname(path)
    results = []
    for name in COMMANDS:
        if name == "config":
            continue
        parser, tables = build_parser(name)
        try:
            table = tables[name](cfg)
        except _config.ConfigError as err:
            results.append((name, None, str(err)))
            continue
        if not table:
            continue
        try:
            _app.apply_config(parser, {name: table}, base_dir, section_names=SECTION_NAMES)
        except _config.ConfigError as err:
            results.append((name, None, str(err)))
            continue
        results.append((name, list(_settings(_app.subparsers(parser)[name])), None))
    if "basis" in cfg:
        try:
            from pyRSPthon.basis import spec_from_config

            spec_from_config(cfg)
        except ValueError as err:
            results.append(("basis", None, str(err)))
    if "atoms" in cfg:
        from pyRSPthon.setup.atomdens import spec_from_config as atoms_spec

        try:
            atoms_spec(cfg)
        except ValueError as err:
            results.append(("atoms", None, str(err)))
    return results


def show(args):
    path = args._config_path
    if path is None:
        _app.error(
            f"no input file: none given with --input and no {_config.CONFIG_NAME} "
            f"in {args.directory!r} (`pyrspthon config template` writes one)"
        )
        return 1
    print(f"Input file: {path}")
    n_errors = 0
    for name, settings, err in check(args._config, path):
        if err is not None:
            n_errors += 1
            _app.error(f"pyrspthon {name}: {err}")
            continue
        if not settings:
            continue
        print(f"\npyrspthon {name}:")
        for sub, dest, value, origin in settings:
            where = " ".join(sub)
            label = f"{where} {dest}" if where else dest
            print(f"  {label:<28} = {value!r:<30} # {origin}")
    if "basis" in args._config and n_errors == 0:
        print("\n[basis]: valid; `pyrspthon basis diff` shows what it changes")
    return 1 if n_errors else 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv, prog="pyrspthon config"))


if __name__ == "__main__":
    main()
