"""
pyrspthon: set up, run and analyse RSPt calculations.

Settings for every command can be kept in pyrspthon.toml in the
calculation directory (see `pyrspthon config template`); command line
flags override them.
"""

import argparse
import importlib
import os
import sys

from pyRSPthon import config as _config
from pyRSPthon.cli import _app

# name -> (module, one-line help, input-file section)
COMMANDS = {
    "init": ("pyRSPthon.cli.rspt_structure", "Set up a calculation: structure file -> sym/symt.inp (-> data)"),
    "kpts": ("pyRSPthon.cli.rspt_kpts", "Generate k-point meshes (spts, tetra) and band paths (spts.band)"),
    "basis": ("pyRSPthon.cli.basis", "Show and change the LMTO basis and core configuration"),
    "scf": ("pyRSPthon.cli.py_runs", "Run SCF iterations to convergence"),
    "run": ("pyRSPthon.cli.run_once", "Run RSPt once (post-processing: DOS, bands, spectra, ...)"),
    "relax": ("pyRSPthon.cli.rspt_relax", "Relax internal positions and/or the cell"),
    "verify": ("pyRSPthon.cli.rspt_verify", "Verify the input files (green.inp)"),
    "plot": None,  # group, see PLOT_COMMANDS
    "config": ("pyRSPthon.cli.config_cmd", "Write (from a structure file or the template), check and show pyrspthon.toml"),
}

PLOT_HELP = "Plot DOS, bands and DMFT data"
PLOT_COMMANDS = {
    "dos": ("pyRSPthon.cli.plot_dos", "Total density of states (dos.dat)"),
    "pdos": ("pyRSPthon.cli.plot_pdos", "Cluster-projected DOS (pdos-<cluster>.dat)"),
    "band": ("pyRSPthon.cli.plot_band", "Band structures / spectral functions"),
    "pband": ("pyRSPthon.cli.plot_pband", "Cluster-projected spectral functions (pband-<cluster>.data)"),
    "dat": ("pyRSPthon.cli.plot_dat", "DMFT data sets (real-/imag-<dataset>-<cluster>.dat, ...)"),
}


def _version():
    try:
        from importlib.metadata import version

        return version("pyRSPthon")
    except Exception:
        return "unknown"


def _fill(subparser, module_path):
    module = importlib.import_module(module_path)
    subparser.description = _app.description(module)
    subparser.epilog = getattr(module, "EPILOG", None)
    _app.make_parser(module, parser=subparser)
    subparser.set_defaults(_module=module, _prog=subparser.prog)
    return module


def build_parser(selected=None, selected_plot=None, build_all=False):
    """
    The pyrspthon parser. Only the selected command is fully built (so
    that, e.g., `pyrspthon scf` does not import matplotlib); the others
    are placeholders marked lazy. With build_all everything is built.
    Returns (parser, {command: table function}).
    """
    parser = argparse.ArgumentParser(
        prog="pyrspthon",
        description=__doc__.strip(),
        formatter_class=_app.Formatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    tables = {}
    for name, entry in COMMANDS.items():
        help_text = PLOT_HELP if entry is None else entry[1]
        p = sub.add_parser(name, help=help_text, formatter_class=_app.Formatter)
        if not (build_all or name == selected):
            p._lazy = True
            continue
        if entry is None:
            p.description = PLOT_HELP
            psub = p.add_subparsers(dest="plot_command", metavar="PLOT", required=True)
            for pname, (module_path, phelp) in PLOT_COMMANDS.items():
                pp = psub.add_parser(pname, help=phelp, formatter_class=_app.Formatter)
                _fill(pp, module_path)
            tables[name] = lambda cfg: dict(cfg.get("plot", {}))
        else:
            module = _fill(p, entry[0])
            tables[name] = _app.default_table(module)
    return parser, tables


# The pyrspthon.toml section of each command (where they differ).
SECTION_NAMES = {"init": "structure", "kpts": "kpoints"}


def apply_tables(parser, tables, cfg, base_dir):
    _app.apply_config(
        parser,
        {name: fn(cfg) for name, fn in tables.items()},
        base_dir,
        section_names=SECTION_NAMES,
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    selected = argv[0] if argv and argv[0] in COMMANDS else None
    parser, tables = build_parser(selected)
    if not argv:
        parser.print_help()
        sys.exit(2)
    if selected is None:
        parser.parse_args(argv)  # --help, --version or an error
        sys.exit(2)
    try:
        path, cfg = _app.load_input(argv[1:])
        if path is not None:
            apply_tables(parser, tables, cfg, os.path.dirname(path))
    except _config.ConfigError as err:
        parser.error(str(err))
    parser.set_defaults(_config=cfg, _config_path=path)
    args = parser.parse_args(argv)
    sys.exit(_app.execute(args._module, args))


if __name__ == "__main__":
    main()
