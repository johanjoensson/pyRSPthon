"""
Shared machinery of the command line tools.

Every command module in pyRSPthon.cli provides

    DESCRIPTION             (optional; defaults to the module docstring)
    add_arguments(parser)   adds its options (and subcommands) to a parser
    run(args) -> int        does the work, returns the exit status
    config_table(cfg)       (optional) its settings from pyrspthon.toml

and is reachable both as ``pyrspthon <command>`` (cli/main.py) and as its
own script (``main(argv)`` here), sharing one code path.

Settings from the input file become parser defaults, so command line
flags override them. Repeatable options (``--fix``) add to the file's list.
"""

import argparse
import difflib
import os
import shlex
import sys

from pyRSPthon import config as _config

# Config keys that name another option.
ALIASES = {"command": "runcommand"}

# Destinations holding paths; relative paths in the input file are taken
# relative to the file.
PATH_DESTS = {
    "directory",
    "output",
    "output_dir",
    "structure",
    "symt",
    "symcof",
    "rspt_bin_dir",
    "compare",
}

_SKIP = (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)


class Formatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show defaults only for options that take a value; keep line breaks."""

    def _get_help_string(self, action):
        text = action.help or ""
        if (
            action.option_strings
            and action.nargs != 0
            and action.default not in (None, "", argparse.SUPPRESS, [])
            and "default" not in text.lower()
        ):
            text += " (default: %(default)s)"
        return text


def make_parser(module, prog=None, parser=None):
    """
    A parser for a command module (or fill the given subparser).
    """
    if parser is None:
        parser = argparse.ArgumentParser(
            prog=prog,
            description=description(module),
            epilog=getattr(module, "EPILOG", None),
            formatter_class=Formatter,
        )
    add_input_argument(parser)
    module.add_arguments(parser)
    _add_input_to_subcommands(parser)
    parser.set_defaults(_prog=parser.prog)
    return parser


def _add_input_to_subcommands(parser):
    """
    Accept --input after a nested subcommand too (`kpts grid --input F`).
    The file itself is found from argv; SUPPRESS keeps the subparser from
    overwriting the value parsed by its parent.
    """
    for sub in subparsers(parser).values():
        if not any("--input" in a.option_strings for a in sub._actions):
            sub.add_argument(
                "--input",
                dest="input_file",
                metavar="FILE",
                default=argparse.SUPPRESS,
                help=f"Input file with default settings (default: {_config.CONFIG_NAME})",
            )
        _add_input_to_subcommands(sub)


def description(module):
    return getattr(module, "DESCRIPTION", None) or (module.__doc__ or "").strip() or None


def add_input_argument(parser):
    parser.add_argument(
        "--input",
        dest="input_file",
        metavar="FILE",
        default=None,
        help=f"Input file with default settings (default: {_config.CONFIG_NAME} "
        "in the calculation directory, if present)",
    )


# --------------------------------------------------------------------------
# Input file -> parser defaults
# --------------------------------------------------------------------------


def _norm(key):
    return key.replace("-", "_")


def _actions(parser):
    return [
        a
        for a in parser._actions
        if not isinstance(a, _SKIP) and a.dest not in (argparse.SUPPRESS, "input_file")
    ]


def subparsers(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def _convert_one(action, value, origin):
    if isinstance(value, (dict, list)):
        raise _config.ConfigError(f"{origin}: expected a single value, got {value!r}")
    if action.type is None:
        if isinstance(value, bool):
            raise _config.ConfigError(f"{origin}: expected a string, got {value!r}")
        converted = str(value)
    else:
        try:
            converted = action.type(value if isinstance(value, str) else str(value))
        except (argparse.ArgumentTypeError, TypeError, ValueError) as err:
            raise _config.ConfigError(f"{origin}: invalid value {value!r} ({err})") from None
    if action.choices is not None and converted not in action.choices:
        choices = ", ".join(map(repr, action.choices))
        raise _config.ConfigError(f"{origin}: {value!r} is not one of {choices}")
    return converted


def _convert(action, value, origin, base_dir):
    """
    Check and convert a value from the input file the way argparse would
    convert it from the command line.
    """
    if action.dest == "runcommand" and isinstance(value, str):
        value = shlex.split(value)
    if action.nargs == 0:  # flags
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if not isinstance(value, bool):
                raise _config.ConfigError(f"{origin}: expected true or false, got {value!r}")
            return value
        if isinstance(action, argparse._StoreConstAction):
            return value
        raise _config.ConfigError(f"{origin}: cannot be set in the input file")

    many = isinstance(action, argparse._AppendAction) or action.nargs in (
        "+",
        "*",
        argparse.REMAINDER,
    ) or isinstance(action.nargs, int)
    if many:
        values = value if isinstance(value, list) else [value]
        if isinstance(action.nargs, int) and not isinstance(action, argparse._AppendAction):
            if len(values) != action.nargs:
                raise _config.ConfigError(
                    f"{origin}: expected a list of {action.nargs} values, got {value!r}"
                )
        converted = [_convert_one(action, v, origin) for v in values]
        if action.dest in PATH_DESTS and base_dir:
            converted = [_path(v, base_dir) for v in converted]
        return converted
    converted = _convert_one(action, value, origin)
    if action.dest in PATH_DESTS and base_dir:
        converted = _path(converted, base_dir)
    return converted


def _path(value, base_dir):
    if isinstance(value, str) and not os.path.isabs(value):
        return os.path.normpath(os.path.join(base_dir, value))
    return value


def apply_config(parser, table, base_dir=None, where="", inherited=None, section_names=None):
    """
    Make the settings in table the defaults of parser.

    Plain keys apply to the parser and to all its subcommands that know
    them; a sub-table [where.NAME] applies to subcommand NAME only. Raises
    ConfigError for keys or tables nothing uses. Subparsers marked lazy
    (not built) are skipped. Returns the keys used.
    """
    origin_prefix = f"[{where}] " if where else ""
    subs = subparsers(parser)
    scalars = {}
    tables = {}
    for key, value in table.items():
        if isinstance(value, dict):
            tables[key] = value
        elif isinstance(value, _config.Sourced):
            scalars[_norm(key)] = (value.value, value.origin)
        else:
            scalars[_norm(key)] = (value, f"{origin_prefix}{key}")
    for name in tables:
        if name not in subs:
            hint = f"; subcommands are {', '.join(subs)}" if subs else ""
            raise _config.ConfigError(f"{origin_prefix}unknown table {name!r}{hint}")

    merged = dict(inherited or {})
    merged.update(scalars)
    by_dest = {}
    for action in _actions(parser):
        by_dest.setdefault(action.dest, action)

    used = set()
    defaults = {}
    for key, (value, origin) in merged.items():
        dest = ALIASES.get(key, key)
        action = by_dest.get(dest)
        if action is None:
            continue
        defaults[dest] = _convert(action, value, origin, base_dir)
        _make_optional(parser, dest)
        used.add(key)
        if not hasattr(parser, "_config_set"):
            parser._config_set = {}
        parser._config_set[dest] = (defaults[dest], origin)
    if defaults:
        parser.set_defaults(**defaults)

    lazy = False
    for name, sub in subs.items():
        if getattr(sub, "_lazy", False):
            lazy = True
            continue
        sub_where = f"{where}.{name}" if where else (section_names or {}).get(name, name)
        used |= apply_config(sub, tables.get(name, {}), base_dir, sub_where, merged)

    unknown = set(scalars) - used
    if unknown and not lazy:
        key = sorted(unknown)[0]
        known = sorted(_all_dests(parser) | {k for k, v in ALIASES.items() if v in _all_dests(parser)})
        close = difflib.get_close_matches(key, known, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise _config.ConfigError(f"{origin_prefix}unknown key {key!r}{hint}")
    return used


def _all_dests(parser):
    dests = {a.dest for a in _actions(parser)}
    for sub in subparsers(parser).values():
        if not getattr(sub, "_lazy", False):
            dests |= _all_dests(sub)
    return dests


def _make_optional(parser, dest):
    """
    A value from the input file satisfies a required option or positional.
    """
    for action in parser._actions:
        if action.dest != dest:
            continue
        action.required = False
        if not action.option_strings:
            if action.nargs == "+":
                action.nargs = "*"
            elif action.nargs is None:
                action.nargs = "?"


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def _preparse(argv):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--input", dest="input_file", default=None)
    pre.add_argument("-d", "--directory", default=None)
    head = argv[: argv.index("--")] if "--" in argv else argv
    known, _ = pre.parse_known_args(head)
    return known


def load_input(argv):
    """
    Find and read the input file named by --input or found in the -d
    directory. Returns (path or None, config dict).
    """
    known = _preparse(argv)
    path = _config.find_config(known.input_file, known.directory)
    if path is None:
        return None, {}
    return path, _config.load_config(path)


def parse(parser, argv, table_fn, where=""):
    """
    Parse argv with the input file's settings (table_fn(cfg)) as defaults.
    where names the section in messages.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        path, cfg = load_input(argv)
        if path is not None:
            apply_config(parser, table_fn(cfg), base_dir=os.path.dirname(path), where=where)
    except _config.ConfigError as err:
        parser.error(str(err))
    parser.set_defaults(_config=cfg, _config_path=path)
    return parser.parse_args(argv)


def default_table(module):
    fn = getattr(module, "config_table", None)
    if fn is None:
        return lambda cfg: {}
    return fn


def execute(module, args):
    """
    Run a command module, mapping Ctrl-C to exit status 130.
    """
    try:
        if getattr(module, "PLOT", False):
            from pyRSPthon.cli._common import run_plot

            code = run_plot(args, module.run)
        else:
            code = module.run(args)
    except KeyboardInterrupt:
        return 130
    return 0 if code is None else int(code)


def main(module, argv=None, prog=None):
    """
    Entry point of a command module run as its own script.
    """
    parser = make_parser(module, prog=prog or getattr(module, "PROG", None))
    args = parse(parser, argv, default_table(module), getattr(module, "SECTION", ""))
    return execute(module, args)


def error(message, styled_stream=sys.stderr):
    """
    Print an error message to stderr (red on a terminal).
    """
    from pyRSPthon.run import report

    text = f"Error: {message}"
    if report.detect_style(styled_stream):
        text = report.colorize(text, "red")
    print(text, file=sys.stderr)


def command_args(args, *exclude):
    """
    vars(args) without the bookkeeping attributes added by the framework.
    """
    skip = {
        "input_file",
        "_config",
        "_config_path",
        "_module",
        "_prog",
        "command",
        "func",
        "plot_command",
        *exclude,
    }
    return {k: v for k, v in vars(args).items() if k not in skip}
