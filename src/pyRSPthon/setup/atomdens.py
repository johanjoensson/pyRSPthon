"""
The starting atomic configurations behind atomdens.

`symt -all` writes one input for RSPt's `atom` program per distinct
(Z, label) of symt.inp, atom/data_<Z>.<label>, and `make` in atom/ turns
them into atomdens (the superposed atomic densities RSPt starts from):

     Ni                                   label
        28         60.       0.025   669     2      Z, r_inf, dx, n, corr
        12       0.300    50     1.0e-09            states, mix, iterations, tol
         1    -1          2.     0     r            n, kappa, occupation, spin, status
         ...
         3     2          5.     1     s            spin +-1: a scalar state holding
         3     2          3.    -1     s            up to 2l + 1 electrons (kappa = l, s: -1)

symt fills the shells of the neutral atom and, for the labels up and dn
only, splits the open d (or f) shell by Hund's rule: the majority spin
has atom spin +1 for up and -1 for dn. This module rewrites those inputs
from the [atoms] section of pyrspthon.toml and from numeric moments:

    [atoms.Ni]                              # an element, or [atoms.Ni.up]
    configuration = "[Ar] 3d=8 4s=2"        # the shells named replace symt's
    # configuration = "[Ar] 3d=5,3 4s=2"    # up,down: majority first

A numeric moment m (from [structure] moments or the structure file)
splits the open shell (f, else d, else the outermost open p or s) as
(occ + |m|)/2 majority and (occ - |m|)/2 minority electrons; the up/dn
label of symt.inp carries its sign, exactly as symt does.
"""

import os
import re
from dataclasses import dataclass, field

from pyRSPthon.basis.notation import L_LETTERS, NOBLE_GASES, NotationError, nl_label

_TOKEN = re.compile(r"^(?P<n>\d+)(?P<l>[a-z])(?:=(?P<occ>[0-9.]+)(?:,(?P<dn>[0-9.]+))?)?$")


class AtomConfigError(ValueError):
    pass


@dataclass
class Shell:
    """One nl shell: occ electrons, split into (majority, minority) or not."""

    occ: float
    split: tuple | None = None


@dataclass
class AtomInput:
    """An atom/data_<Z>.<label> file."""

    name: str
    header: list  # [the Z line, the counts line after the number of states]
    z: int
    shells: dict = field(default_factory=dict)  # (n, l) -> Shell, symt's order
    majority_spin: int = 1  # atom spin of the majority lines

    # ------------------------------------------------------------------
    @classmethod
    def parse(cls, text):
        lines = text.splitlines()
        if len(lines) < 3:
            raise AtomConfigError("not an atom input: fewer than 3 lines")
        name = lines[0].strip()
        zline = lines[1].split()
        counts = lines[2].split()
        try:
            z = int(float(zline[0]))
            nstates = int(counts[0])
        except (IndexError, ValueError):
            raise AtomConfigError("not an atom input: cannot read Z and the number of states") from None
        states = [ln.split() for ln in lines[3 : 3 + nstates]]
        if len(states) != nstates or any(len(s) != 5 for s in states):
            raise AtomConfigError(f"expected {nstates} state lines (n kappa occ spin status)")
        rest = lines[2][re.match(r"\s*\S+", lines[2]).end():]
        out = cls(name=name, header=[lines[1], rest], z=z)
        spins = {}
        for n, kappa, occ, spin, _status in states:
            n, kappa, occ, spin = int(n), int(kappa), float(occ), int(spin)
            l = kappa if kappa > 0 else -kappa - 1
            shell = out.shells.setdefault((n, l), Shell(0.0))
            shell.occ += occ
            if spin:
                spins.setdefault((n, l), {})[spin] = spins.get((n, l), {}).get(spin, 0.0) + occ
        for nl, by_spin in spins.items():
            up, dn = by_spin.get(1, 0.0), by_spin.get(-1, 0.0)
            # symt writes the majority first; remember which atom spin it is
            out.majority_spin = 1 if up >= dn else -1
            out.shells[nl].split = (max(up, dn), min(up, dn))
        return out

    @classmethod
    def read(cls, path):
        with open(path) as f:
            return cls.parse(f.read())

    # ------------------------------------------------------------------
    @property
    def electrons(self):
        return sum(s.occ for s in self.shells.values())

    def render(self):
        lines = [f" {self.name}", self.header[0]]
        states = []
        for (n, l), shell in sorted(self.shells.items(), key=lambda kv: _symt_order(*kv[0])):
            if shell.split is not None:
                kappa = l if l > 0 else -1
                major, minor = shell.split
                states.append((n, kappa, major, self.majority_spin, "s"))
                states.append((n, kappa, minor, -self.majority_spin, "s"))
            elif l == 0:
                states.append((n, -1, shell.occ, 0, "r"))
            else:
                low = min(shell.occ, 2 * l)  # j = l - 1/2 (kappa = l) first, as symt
                states.append((n, l, low, 0, "r"))
                states.append((n, -(l + 1), shell.occ - low, 0, "r"))
        lines.append(f" {len(states):5d}" + self.header[1])
        for n, kappa, occ, spin, status in states:
            lines.append(f" {n:5d} {kappa:5d} {_occ(occ):>11} {spin:5d}     {status}")
        return "\n".join(lines) + "\n"


def _occ(x):
    """symt writes '5.'; keep that for whole numbers."""
    return f"{x:.0f}." if float(x).is_integer() else f"{x:.6g}"


def _symt_order(n, l):
    """symt prints, per n: ns, (n-2)f, (n-1)d, np."""
    group = n + {0: 0, 1: 0, 2: 1, 3: 2}.get(l, l - 1)
    within = {0: 0, 3: 1, 2: 2, 1: 3}.get(l, 4)
    return (group, within, n)


def capacity(l):
    return 2 * (2 * l + 1)


# --------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------


def parse_configuration(text):
    """
    "[Ar] 3d=8 4s=2", "3d=5,3" (majority,minority), "4s" (full) ->
    {(n, l): Shell}. Whitespace separates the shells.
    """
    tokens = text.split() if isinstance(text, str) else list(text)
    if not tokens or not all(isinstance(t, str) for t in tokens):
        raise AtomConfigError(f"configuration: expected shells like \"[Ar] 3d=8 4s=2\", got {text!r}")
    shells = {}
    for token in tokens:
        if token.startswith("["):
            gas = token.strip("[]").capitalize()
            if gas not in NOBLE_GASES:
                raise AtomConfigError(f"configuration: unknown noble-gas core {token!r}")
            for nl in NOBLE_GASES[gas]:
                n, l = int(nl[:-1]), L_LETTERS.index(nl[-1])
                shells[(n, l)] = Shell(float(capacity(l)))
            continue
        m = _TOKEN.match(token.lower())
        if not m or m.group("l") not in L_LETTERS:
            raise AtomConfigError(
                f"configuration: cannot read {token!r} (expected e.g. '3d', '3d=8' or '3d=5,3')"
            )
        n, l = int(m.group("n")), L_LETTERS.index(m.group("l"))
        if n < l + 1:
            raise AtomConfigError(f"configuration: {token!r} is impossible (n < l + 1)")
        try:
            if m.group("occ") is None:
                shell = Shell(float(capacity(l)))
            elif m.group("dn") is None:
                shell = Shell(float(m.group("occ")))
            else:
                up, dn = float(m.group("occ")), float(m.group("dn"))
                shell = Shell(up + dn, (up, dn))
        except ValueError:
            raise AtomConfigError(f"configuration: cannot read the occupation in {token!r}") from None
        if shell.split is not None and shell.split[1] > shell.split[0]:
            raise AtomConfigError(
                f"configuration: {token!r}: give the majority spin first "
                "(the up/dn label or the moment's sign says which spin it is)"
            )
        _check_shell(n, l, shell, token)
        shells[(n, l)] = shell
    return shells


def _check_shell(n, l, shell, what):
    if shell.occ < 0 or shell.occ > capacity(l) + 1e-9:
        raise AtomConfigError(
            f"{what}: {shell.occ:g} electrons in the {nl_label(n, l)} shell (at most {capacity(l)})"
        )
    if shell.split is not None and max(shell.split) > 2 * l + 1 + 1e-9:
        raise AtomConfigError(
            f"{what}: {max(shell.split):g} electrons of one spin in {nl_label(n, l)} "
            f"(at most {2 * l + 1})"
        )


def magnetic_shell(shells):
    """
    The shell a moment goes into: the open f shell, else the open d, else
    the outermost open p or s shell (None if all are closed or empty).
    """
    open_shells = [nl for nl, s in shells.items() if 0 < s.occ < capacity(nl[1])]
    for l in (3, 2):
        hits = [nl for nl in open_shells if nl[1] == l]
        if hits:
            return max(hits)
    return max(open_shells, key=lambda nl: (nl[0], nl[1]), default=None)


@dataclass
class Start:
    """What to do with one atom input (one (Z, label) of symt.inp)."""

    configuration: dict | None = None  # {(n, l): Shell} from [atoms]
    moment: float | None = None  # |moment| to put in the open shell
    spin: int = 0  # +1 for the up label, -1 for dn, 0 non-magnetic
    sources: list = field(default_factory=list)


def apply_start(atom, start, where):
    """Apply start to atom (an AtomInput), in place."""
    if start.configuration:
        for nl, shell in start.configuration.items():
            atom.shells[nl] = Shell(shell.occ, shell.split)
        if any(s.split is not None for s in start.configuration.values()) and not start.spin:
            raise AtomConfigError(
                f"{where}: spin-split shells need a magnetic site (moment, or the up/dn "
                "label) to say which spin is the majority"
            )
    # non-magnetic sites: no split at all
    if not start.spin:
        for shell in atom.shells.values():
            shell.split = None
    else:
        atom.majority_spin = start.spin
        explicit = {nl for nl, s in (start.configuration or {}).items() if s.split is not None}
        if start.moment is not None and not explicit:
            for shell in atom.shells.values():
                shell.split = None
            nl = magnetic_shell(atom.shells)
            if nl is None:
                raise AtomConfigError(
                    f"{where}: no open shell to carry the moment {start.moment:g}; "
                    "give a configuration with an open shell"
                )
            shell = atom.shells[nl]
            m = abs(start.moment)
            up, dn = (shell.occ + m) / 2, (shell.occ - m) / 2
            if dn < -1e-9 or up > 2 * nl[1] + 1 + 1e-9:
                raise AtomConfigError(
                    f"{where}: a moment of {m:g} does not fit in {nl_label(*nl)} with "
                    f"{shell.occ:g} electrons (at most {min(shell.occ, capacity(nl[1]) - shell.occ):g}); "
                    "give the split explicitly, e.g. configuration = \"3d=5,3\""
                )
            shell.split = (round(up, 10), round(dn, 10))
        elif start.moment is not None:
            got = sum(atom.shells[nl].split[0] - atom.shells[nl].split[1] for nl in explicit)
            if abs(got - abs(start.moment)) > 1e-6:
                raise AtomConfigError(
                    f"{where}: the configuration's spin split gives a moment of {got:g}, "
                    f"the moment asked for is {abs(start.moment):g}; give one of them"
                )
        elif start.configuration and not explicit:
            # up/dn label only: Hund's rule on the open shell, as symt does
            for shell in atom.shells.values():
                shell.split = None
            nl = magnetic_shell(atom.shells)
            if nl is not None and nl[1] >= 2:
                shell = atom.shells[nl]
                up = min(shell.occ, 2 * nl[1] + 1)
                shell.split = (up, shell.occ - up)
    for nl, shell in atom.shells.items():
        _check_shell(*nl, shell, where)
    if abs(atom.electrons - atom.z) > 1e-6:
        raise AtomConfigError(
            f"{where}: {atom.electrons:g} electrons for Z = {atom.z}; the starting "
            "density is built from neutral atoms"
        )
    return atom


# --------------------------------------------------------------------------
# The [atoms] section
# --------------------------------------------------------------------------

ATOM_KEYS = {"configuration"}


def spec_from_config(cfg):
    """
    {key: {(n, l): Shell}} from the [atoms] section; key is an element
    ("Ni") or element.label ("Ni.up"). None without [atoms].
    """
    if "atoms" not in cfg:
        return None
    out = {}
    for element, table in cfg["atoms"].items():
        if not isinstance(table, dict):
            raise AtomConfigError(f"[atoms] {element}: expected a table [atoms.{element}]")
        for key, value in table.items():
            if isinstance(value, dict):  # [atoms.Ni.up]
                unknown = set(value) - ATOM_KEYS
                if unknown:
                    raise AtomConfigError(
                        f"[atoms.{element}.{key}]: unknown key(s) {', '.join(sorted(unknown))}; "
                        "known: configuration"
                    )
                if "configuration" in value:
                    out[f"{element}.{key}"] = _parse(value["configuration"], f"[atoms.{element}.{key}]")
            elif key not in ATOM_KEYS:
                raise AtomConfigError(
                    f"[atoms.{element}]: unknown key {key!r}; known: configuration "
                    f"(and [atoms.{element}.<label>] tables)"
                )
        if "configuration" in table:
            out[element] = _parse(table["configuration"], f"[atoms.{element}]")
    return out


def _parse(value, where):
    try:
        return parse_configuration(value)
    except (AtomConfigError, NotationError) as err:
        raise AtomConfigError(f"{where} {err}") from None


def site_starts(atoms, spec=None):
    """
    {(Z, label): Start} for the atom inputs that need rewriting, from the
    moments that init stored in atoms.info (numeric sizes) and the [atoms]
    spec. Raises AtomConfigError for sites of one (Z, label) with different
    moments, or a spec key that matches nothing.
    """
    from ase.data import chemical_symbols

    from pyRSPthon.ase.atoms import moment_string

    spec = spec or {}
    sizes = atoms.info.get("moment_sizes") or [None] * len(atoms)
    labels = atoms.info.get("labels", [None] * len(atoms))
    magmoms = atoms.get_initial_magnetic_moments()
    groups = {}
    for i, (z, m, label) in enumerate(zip(atoms.get_atomic_numbers(), magmoms, labels)):
        tag = moment_string(m, label)
        groups.setdefault((int(z), tag), []).append((i, sizes[i]))
    starts = {}
    for (z, tag), sites in groups.items():
        values = {size for _, size in sites}
        if len(values) > 1:
            listing = ", ".join(f"site {i + 1}: {size}" for i, size in sites)
            raise AtomConfigError(
                f"{chemical_symbols[z]} sites with the label {tag} get different moments "
                f"({listing}); they share one starting density (atom/data_{z}.{tag}). "
                "Give them the same moment"
            )
        size = values.pop()
        element = chemical_symbols[z]
        config = None
        sources = []
        for key in (element, f"{element}.{tag}"):
            if key in spec:
                config = {**(config or {}), **spec[key]}
                sources.append(key)
        spin = 1 if tag == "up" else -1 if tag == "dn" else 0
        if size is None and config is None:
            continue
        starts[(z, tag)] = Start(config, size, spin, sources)
    known = {chemical_symbols[z] for z, _ in groups} | {
        f"{chemical_symbols[z]}.{tag}" for z, tag in groups
    }
    unused = sorted(set(spec) - known)
    if unused:
        raise AtomConfigError(
            f"[atoms.{unused[0]}] matches no atom (elements and labels: {', '.join(sorted(known))})"
        )
    return starts


def write_starts(rundir, starts):
    """
    Rewrite rundir/atom/data_<Z>.<label> for every start, always from
    symt's own file (kept as data_<Z>.<label>.symt), and restore symt's
    file for the inputs without a start. Returns the names of the files
    that changed.
    """
    import glob
    import shutil

    from ase.data import chemical_symbols

    atom_dir = os.path.join(rundir, "atom")
    done = []
    wanted = {f"data_{z}.{tag}" for z, tag in starts}
    for original in sorted(glob.glob(os.path.join(atom_dir, "data_*.symt"))):
        path = original[: -len(".symt")]
        if os.path.basename(path) not in wanted:
            if not _same(original, path):
                shutil.copy(original, path)
                done.append(os.path.basename(path))
    for (z, tag), start in sorted(starts.items()):
        name = f"data_{z}.{tag}"
        path = os.path.join(atom_dir, name)
        original = path + ".symt"
        if not os.path.exists(original):
            if not os.path.exists(path):
                raise AtomConfigError(f"{path} not found: did symt -all run?")
            shutil.copy(path, original)
        where = f"{chemical_symbols[z]} ({tag}, atom/{name})"
        text = apply_start(AtomInput.read(original), start, where).render()
        if os.path.exists(path):
            with open(path) as f:
                if f.read() == text:
                    continue
        with open(path, "w") as f:
            f.write(text)
        done.append(name)
    return done


def _same(a, b):
    if not os.path.exists(b):
        return False
    with open(a) as fa, open(b) as fb:
        return fa.read() == fb.read()


def describe(atom):
    """'[Ar] 3d=5,3 4s=1' style summary of an AtomInput's valence."""
    parts = []
    closed = set()
    for gas, shells in sorted(NOBLE_GASES.items(), key=lambda kv: -len(kv[1])):
        nls = [(int(s[:-1]), L_LETTERS.index(s[-1])) for s in shells]
        if all(nl in atom.shells and atom.shells[nl].occ == capacity(nl[1])
               and atom.shells[nl].split is None for nl in nls):
            parts.append(f"[{gas}]")
            closed = set(nls)
            break
    for nl, shell in sorted(atom.shells.items(), key=lambda kv: _symt_order(*kv[0])):
        if nl in closed or (shell.occ == 0 and shell.split is None):
            continue
        if shell.split is not None:
            parts.append(f"{nl_label(*nl)}={shell.split[0]:g},{shell.split[1]:g}")
        else:
            parts.append(f"{nl_label(*nl)}={shell.occ:g}")
    return " ".join(parts)
