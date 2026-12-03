"""
The pyrspthon.toml input file.

One TOML file per calculation directory holds the settings of all
subcommands, one section each, with command line flags overriding it::

    [launcher]                 # shared by scf, run and relax
    command = "mpirun -n 64 rspt"

    [scf]
    fsq_conv = 1e-9
    max_iter = 80

    [plot]                     # style shared by all plot commands
    palette = "..."
    [plot.band]                # options of one plot command
    emin = -5.0

Keys are the long option names (``fsq-conv`` or ``fsq_conv``). The
[basis] section is not command line options; see pyRSPthon.basis.
"""

import os
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONFIG_NAME = "pyrspthon.toml"

# Top-level sections and what reads them.
SECTIONS = {
    "launcher": "RSPt launch command, shared by scf, run and relax",
    "structure": "pyrspthon init (structure file -> symt.inp -> data)",
    "kpoints": "pyrspthon kpts ([kpoints.grid], [kpoints.path])",
    "scf": "pyrspthon scf",
    "run": "pyrspthon run (a single RSPt invocation)",
    "relax": "pyrspthon relax ([relax.run], [relax.check-forces], ...)",
    "verify": "pyrspthon verify",
    "plot": "pyrspthon plot (style; [plot.dos], [plot.band], ...)",
    "basis": "LMTO basis and core configuration (pyrspthon basis)",
    "atoms": "starting atomic configurations for atomdens (pyrspthon init)",
}


class ConfigError(ValueError):
    """An invalid pyrspthon.toml."""


def find_config(path=None, directory=None):
    """
    The input file to use: path if given (must exist), otherwise
    pyrspthon.toml in directory (default: the current directory) if present.
    Returns None when there is none.
    """
    if path is not None:
        if not os.path.isfile(path):
            raise ConfigError(f"input file {path!r} does not exist")
        return os.path.abspath(path)
    candidate = os.path.join(directory or ".", CONFIG_NAME)
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)
    return None


def load_config(path):
    """
    Read and lightly validate an input file. Returns a dict of sections.
    """
    try:
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"{path}: {err}") from None
    unknown = [key for key in cfg if key not in SECTIONS]
    if unknown:
        raise ConfigError(
            f"{path}: unknown section(s) {', '.join(map(repr, unknown))}; "
            f"known sections are {', '.join(SECTIONS)}"
        )
    for key, value in cfg.items():
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: {key!r} must be a [section], not a value")
    return cfg


class Sourced:
    """A setting taken from another section, with where it came from."""

    def __init__(self, value, origin):
        self.value = value
        self.origin = origin


def section(cfg, name, launcher=False):
    """
    The settings of one section (a copy), with the [launcher] settings
    underneath when launcher is set.
    """
    table = {}
    if launcher:
        table = {k: Sourced(v, f"[launcher] {k}") for k, v in cfg.get("launcher", {}).items()}
    table.update(cfg.get(name, {}))
    return table
