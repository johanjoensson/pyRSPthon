"""
The [basis] section of pyrspthon.toml: LMTO basis and core configuration
per atom type.

    [basis]
    tails = [0.3, -2.3, -0.6]        # tail energies kappa^2 (Ry); a basis
                                     # function names its tail by number (1-based)

    [basis.types.Fe]                 # element, type label or type number
    core = "[Ne] 3s=0 3p=0"          # core states (occupation 0: reference
                                     # level only, as symt writes semicore)
    orbitals = { "4s" = [1, 2, 3], "4p" = [1, 2, 3], "3d" = [1, 2],
                 "3s" = [1, 2], "3p" = [1, 2] }
    iest = { "4s" = 20, "4p" = 21 }  # energy-parameter flags (default 0)

Energy sets follow from the orbitals: for each l the highest n is in set 1,
the next (semicore) in set 2, and so on. The principal quantum numbers of
the linearization energies (nqu) follow from the orbitals too; l channels
without an orbital get the lowest shell above the occupied core. Explicit
low-level arrays can be given instead:

    bases = [[0, 1, 1], [0, 1, 2], ...]   # [l, energy set, tail]
    nqu   = [[4, 4, 3, 4, ...], [3, 3, 3, 4, ...]]   # per set (and spin)
    iest  = [[20, 21, 0, ...], [0, 0, 0, ...]]

Settings for an element apply to all its types; a type label or number
overrides them key by key. Types not mentioned keep their basis.
"""

import copy
from dataclasses import dataclass, field

from pyRSPthon._toml import toml_key as _toml_key, toml_value as _toml_value
from pyRSPthon.datafile import Basis, CoreState

from .notation import (
    NotationError,
    compact_core,
    expand_core,
    full_occupation,
    nl_label,
    parse_orbital,
)

TYPE_KEYS = {"core", "orbitals", "iest", "nqu", "bases"}


class BasisSpecError(ValueError):
    pass


@dataclass
class TypeSpec:
    core: list | None = None  # [(n, kappa, occ, flag)]
    orbitals: dict | None = None  # {(n, l): [tails]} (insertion ordered)
    iest: dict | list | None = None  # {(n, l): flag} or [set][spin][l]
    nqu: list | None = None  # [set][spin][l]
    bases: list | None = None  # [(l, set, tail)]

    def merged(self, other):
        """self with the fields other sets."""
        out = copy.deepcopy(self)
        for name in TYPE_KEYS:
            value = getattr(other, name)
            if value is not None:
                setattr(out, name, copy.deepcopy(value))
        return out


@dataclass
class BasisSpec:
    tails: list | None = None
    types: dict = field(default_factory=dict)  # key -> TypeSpec


# --------------------------------------------------------------------------
# Reading the TOML section
# --------------------------------------------------------------------------


def _array(value, what):
    if not isinstance(value, list) or not value:
        raise BasisSpecError(f"{what} must be a non-empty list")
    return value


def _type_spec(key, table):
    where = f"[basis.types.{key}]"
    if not isinstance(table, dict):
        raise BasisSpecError(f"{where} must be a table")
    unknown = set(table) - TYPE_KEYS
    if unknown:
        raise BasisSpecError(
            f"{where}: unknown key(s) {', '.join(sorted(unknown))}; "
            f"known keys are {', '.join(sorted(TYPE_KEYS))}"
        )
    ts = TypeSpec()
    try:
        if "core" in table:
            ts.core = expand_core(table["core"])
        if "orbitals" in table:
            orbitals = table["orbitals"]
            if not isinstance(orbitals, dict):
                raise BasisSpecError(f'{where} orbitals must be a table {{ "4s" = [1, 2], ... }}')
            ts.orbitals = {}
            for token, tails in orbitals.items():
                n, l = parse_orbital(token)
                if isinstance(tails, int):
                    tails = [tails]
                if not isinstance(tails, list) or not tails or not all(
                    isinstance(t, int) and not isinstance(t, bool) for t in tails
                ):
                    raise BasisSpecError(
                        f"{where} orbitals.{token}: expected a list of tail numbers, got {tails!r}"
                    )
                if (n, l) in ts.orbitals:
                    raise BasisSpecError(f"{where}: orbital {token!r} given twice")
                ts.orbitals[(n, l)] = list(tails)
        if "iest" in table:
            iest = table["iest"]
            if isinstance(iest, dict):
                ts.iest = {parse_orbital(k): int(v) for k, v in iest.items()}
            else:
                ts.iest = _per_set_spin(iest, f"{where} iest")
        if "nqu" in table:
            ts.nqu = _per_set_spin(table["nqu"], f"{where} nqu")
        if "bases" in table:
            bases = _array(table["bases"], f"{where} bases")
            if not all(isinstance(b, list) and len(b) == 3 for b in bases):
                raise BasisSpecError(f"{where} bases: expected [[l, set, tail], ...]")
            ts.bases = [tuple(int(v) for v in b) for b in bases]
    except NotationError as err:
        raise BasisSpecError(f"{where}: {err}") from None
    if ts.bases is not None and ts.orbitals is not None:
        raise BasisSpecError(f"{where}: give either orbitals or bases, not both")
    if isinstance(ts.iest, dict) and ts.orbitals is None:
        raise BasisSpecError(f"{where}: iest by orbital needs orbitals; otherwise give iest per set")
    return ts


def _per_set_spin(value, what):
    """
    [set][l] or [set][spin][l] -> [set][spin][l] (spin axis of length 1
    meaning 'same for all spins').
    """
    if not isinstance(value, list) or not value:
        raise BasisSpecError(f"{what}: expected a list per energy set")
    out = []
    for per_set in value:
        if not isinstance(per_set, list) or not per_set:
            raise BasisSpecError(f"{what}: expected a list per energy set")
        if all(isinstance(v, int) for v in per_set):
            out.append([list(per_set)])
        elif all(isinstance(v, list) for v in per_set):
            out.append([list(map(int, row)) for row in per_set])
        else:
            raise BasisSpecError(f"{what}: mixed values and lists")
    return out


def spec_from_table(table):
    """
    A BasisSpec from the [basis] table of pyrspthon.toml.
    """
    unknown = set(table) - {"tails", "types"}
    if unknown:
        raise BasisSpecError(
            f"[basis]: unknown key(s) {', '.join(sorted(unknown))}; "
            "known keys are tails and the [basis.types.<type>] tables"
        )
    spec = BasisSpec()
    if "tails" in table:
        tails = table["tails"]
        if not isinstance(tails, list) or not tails or not all(
            isinstance(t, (int, float)) and not isinstance(t, bool) for t in tails
        ):
            raise BasisSpecError("[basis] tails: expected a list of numbers (kappa^2 in Ry)")
        spec.tails = [float(t) for t in tails]
    types = table.get("types", {})
    if not isinstance(types, dict):
        raise BasisSpecError("[basis] types must be tables [basis.types.<type>]")
    for key, sub in types.items():
        spec.types[str(key)] = _type_spec(key, sub)
    return spec


def spec_from_config(cfg):
    """The BasisSpec of a loaded pyrspthon.toml (None without [basis])."""
    if "basis" not in cfg:
        return None
    return spec_from_table(cfg["basis"])


# --------------------------------------------------------------------------
# Spec -> data file
# --------------------------------------------------------------------------


def resolve_types(datafile, spec):
    """
    The merged TypeSpec of every type a spec mentions: {type index: TypeSpec}.
    Element settings < type label < type number.
    """
    matches = {}
    for key, ts in spec.types.items():
        if key.isdigit():
            hits = [t for t in datafile.types if t.index == int(key)]
            rank = 2
        else:
            hits = [t for t in datafile.types if t.label == key]
            rank = 1
            if not hits:
                hits = [t for t in datafile.types if t.element == key]
                rank = 0
        if not hits:
            known = ", ".join(
                sorted({t.element for t in datafile.types} | {t.label for t in datafile.types})
            )
            raise BasisSpecError(
                f"[basis.types.{key}] matches no type (types: {known}, or a type number "
                f"1-{len(datafile.types)})"
            )
        for t in hits:
            matches.setdefault(t.index, []).append((rank, key, ts))
    resolved = {}
    for index, entries in matches.items():
        entries.sort(key=lambda e: e[0])
        merged = TypeSpec()
        for _, _, ts in entries:
            merged = merged.merged(ts)
        resolved[index] = merged
    return resolved


def _orbital_sets(orbitals):
    """
    {(n, l): set}: per l, the highest n is in set 1, the next in set 2, ...
    """
    by_l = {}
    for n, l in orbitals:
        by_l.setdefault(l, []).append(n)
    sets = {}
    for l, ns in by_l.items():
        for k, n in enumerate(sorted(ns, reverse=True), start=1):
            sets[(n, l)] = k
    return sets


def _bases_from_orbitals(orbitals):
    sets = _orbital_sets(orbitals)
    ordered = sorted(orbitals, key=lambda nl: (sets[nl], nl[1]))
    return [(l, sets[(n, l)], tail) for n, l in ordered for tail in orbitals[(n, l)]]


def _filled_shells(core, l):
    """
    n of the completely filled l shells of a core: every kappa present
    and at least 2j+1 electrons each (open cores do not count).
    """
    from .notation import kappas

    occ = {(s.n, s.kappa): s.occ for s in core if s.l == l}
    ns = {n for n, _ in occ}
    return [
        n
        for n in ns
        if all(occ.get((n, k), 0) >= full_occupation(k) for k in kappas(l))
    ]


def _default_nqu(orbitals, core, lmax, nsets):
    sets = _orbital_sets(orbitals)
    in_set = {(k, l): n for (n, l), k in sets.items()}
    nqu = []
    for k in range(1, nsets + 1):
        row = []
        for l in range(lmax + 1):
            if (k, l) in in_set:
                row.append(in_set[(k, l)])
            elif (1, l) in in_set:
                row.append(in_set[(1, l)])
            else:
                filled = _filled_shells(core, l)
                row.append(max(filled) + 1 if filled else l + 1)
        nqu.append(row)
    return nqu


def _spin_expand(per_set, nspin, nsets, what, fill=None):
    """[set][1 or nspin][l] -> [nsets][nspin][l]."""
    out = []
    for k in range(nsets):
        if k < len(per_set):
            rows = per_set[k]
        elif fill is not None:
            rows = fill(k)
        else:
            raise BasisSpecError(f"{what}: {len(per_set)} energy set(s) given, {nsets} needed")
        if len(rows) == 1:
            rows = rows * nspin
        if len(rows) != nspin:
            raise BasisSpecError(f"{what}: expected 1 or {nspin} spin rows per set")
        out.append([list(r) for r in rows])
    return out


def build(datafile, spec):
    """
    Apply spec to datafile (in place): tails, core states, bases, nqu, iest,
    nsets and zval. Raises BasisSpecError; validate() is called at the end.
    """
    lmax, nspin = datafile.lmax, datafile.nspin
    resolved = resolve_types(datafile, spec)

    if spec.tails is not None:
        old = datafile.tails
        new = []
        for i, ksq in enumerate(spec.tails):
            template = old[i] if i < len(old) else old[-1]
            tail = copy.copy(template)
            tail.ksq = ksq
            new.append(tail)
        datafile.tails = new

    old_core_e = {t.index: t.core_electrons for t in datafile.types}

    # core states and bases first: they fix the number of energy sets
    generated = {}
    for t in datafile.types:
        ts = resolved.get(t.index)
        if ts is None:
            continue
        if ts.core is not None:
            t.core = [CoreState(*state) for state in ts.core]
        if ts.bases is not None:
            t.bases = [Basis(*b) for b in ts.bases]
        elif ts.orbitals is not None:
            t.bases = [Basis(*b) for b in _bases_from_orbitals(ts.orbitals)]
        generated[t.index] = ts

    nsets = 1
    for t in datafile.types:
        if t.bases:
            nsets = max(nsets, max(b.eset for b in t.bases))
        ts = generated.get(t.index)
        if ts is not None and isinstance(ts.nqu, list):
            nsets = max(nsets, len(ts.nqu))

    for t in datafile.types:
        ts = generated.get(t.index)
        where = f"type {t.index} ({t.label})"
        if ts is not None and ts.nqu is not None:
            t.nqu = _spin_expand(ts.nqu, nspin, nsets, f"{where} nqu")
        elif ts is not None and ts.orbitals is not None:
            t.nqu = [[row] * nspin for row in _default_nqu(ts.orbitals, t.core, lmax, nsets)]
            t.nqu = [[list(r) for r in rows] for rows in t.nqu]
        else:
            t.nqu = _spin_expand(
                t.nqu, nspin, nsets, f"{where} nqu", fill=lambda k, t=t: copy.deepcopy(t.nqu[0])
            )

        zeros = [[0] * (lmax + 1) for _ in range(nspin)]
        if ts is not None and isinstance(ts.iest, list):
            t.iest = _spin_expand(ts.iest, nspin, nsets, f"{where} iest")
        elif ts is not None and ts.orbitals is not None:
            sets = _orbital_sets(ts.orbitals)
            t.iest = [copy.deepcopy(zeros) for _ in range(nsets)]
            for (n, l), value in (ts.iest or {}).items():
                if (n, l) not in sets:
                    raise BasisSpecError(
                        f"{where}: iest for {nl_label(n, l)}, which is not in orbitals"
                    )
                for sp in range(nspin):
                    t.iest[sets[(n, l)] - 1][sp][l] = value
        else:
            t.iest = _spin_expand(
                t.iest, nspin, nsets, f"{where} iest", fill=lambda k: copy.deepcopy(zeros)
            )

    datafile.nsets = nsets
    delta = sum(
        t.natom * (old_core_e[t.index] - t.core_electrons) for t in datafile.types
    )
    if delta:
        datafile.zval = round(datafile.zval + delta, 10)
    datafile.warnings = validate(datafile)
    return datafile


def validate(datafile):
    """
    Consistency checks mirroring what RSPt does with the basis (readin,
    cored/valcore, seteparm/senenus; see pyRSPthon.basis.flags). Raises
    BasisSpecError listing every problem; returns a list of warnings about
    settings RSPt accepts but that probably do not do what was intended.
    """
    from .flags import check_flags

    flag_errors, warnings = check_flags(datafile)
    problems = []
    lmax, nsets, nspin = datafile.lmax, datafile.nsets, datafile.nspin
    ntls = len(datafile.tails)
    for t in datafile.types:
        where = f"type {t.index} ({t.label})"
        seen = set()
        for c in t.core:
            if (c.n, c.kappa) in seen:
                problems.append(f"{where}: core state n={c.n} kappa={c.kappa} listed twice")
            seen.add((c.n, c.kappa))
            if c.n < c.l + 1:
                problems.append(f"{where}: core state n={c.n} kappa={c.kappa} is impossible")
            if c.occ < 0:
                problems.append(f"{where}: negative core occupation {c.occ:g}")
        if t.core_electrons > t.z + 1e-9:
            problems.append(f"{where}: {t.core_electrons:g} core electrons for Z = {t.z:g}")
        if not t.bases:
            problems.append(f"{where}: no basis functions")
        for b in t.bases:
            if not 0 <= b.l <= lmax:
                problems.append(f"{where}: basis l = {b.l} outside 0..lmax = {lmax}")
            if not 1 <= b.eset <= nsets:
                problems.append(f"{where}: basis energy set {b.eset} outside 1..{nsets}")
            if not 1 <= b.tail <= ntls:
                problems.append(f"{where}: basis tail {b.tail} outside 1..{ntls} (the [basis] tails)")
        if len(t.nqu) != nsets or any(len(rows) != nspin for rows in t.nqu):
            problems.append(f"{where}: nqu must have {nsets} set(s) x {nspin} spin(s)")
            continue
        for k in range(nsets):
            for sp in range(nspin):
                if len(t.nqu[k][sp]) != lmax + 1 or len(t.iest[k][sp]) != lmax + 1:
                    problems.append(f"{where}: nqu/iest rows need lmax + 1 = {lmax + 1} values")
                    continue
                for l, n in enumerate(t.nqu[k][sp]):
                    if n < l + 1:
                        problems.append(f"{where}: nqu = {n} for l = {l} in set {k + 1}")
        occupied = {(c.n, c.l) for c in t.core if c.occ > 0}
        for b in t.bases:
            if 1 <= b.eset <= nsets and 0 <= b.l <= lmax:
                n = t.nqu[b.eset - 1][0][b.l]
                if (n, b.l) in occupied:
                    problems.append(
                        f"{where}: {nl_label(n, b.l)} is both an occupied core state and a "
                        "valence orbital (give it occupation 0 in core, or remove it)"
                    )
    if datafile.zval <= 0:
        problems.append(f"zval = {datafile.zval:g}: no valence electrons")
    problems += flag_errors
    if problems:
        # dedupe, keep order
        problems = list(dict.fromkeys(problems))
        raise BasisSpecError("invalid basis:\n  " + "\n  ".join(problems))
    return warnings


# --------------------------------------------------------------------------
# Data file -> spec (pyrspthon basis show)
# --------------------------------------------------------------------------


def type_spec_from_block(block, datafile):
    """
    A TypeSpec reproducing a type of datafile exactly: compact (core,
    orbitals, iest) where that regenerates the file, explicit arrays where
    it does not.
    """
    core = [(c.n, c.kappa, c.occ, c.flag) for c in block.core]
    ts = TypeSpec(core=core)

    # orbitals: (n, l) of every basis, n from nqu of its set (spin 1)
    orbitals = {}
    consistent = True
    for b in block.bases:
        try:
            n = block.nqu[b.eset - 1][0][b.l]
        except IndexError:
            consistent = False
            break
        orbitals.setdefault((n, b.l), []).append(b.tail)
    if consistent:
        sets = _orbital_sets(orbitals)
        consistent = all(sets[(block.nqu[b.eset - 1][0][b.l], b.l)] == b.eset for b in block.bases)
    if consistent and [(b.l, b.eset, b.tail) for b in block.bases] == _bases_from_orbitals(orbitals):
        ts.orbitals = orbitals
        nqu = _default_nqu(orbitals, block.core, datafile.lmax, datafile.nsets)
        if [[row] * datafile.nspin for row in nqu] != block.nqu:
            ts.nqu = _compact_spin(block.nqu)
        # iest by orbital?
        by_orbital = {}
        ok = all(rows == [rows[0]] * len(rows) for rows in block.iest)
        if ok:
            for k, rows in enumerate(block.iest, start=1):
                for l, value in enumerate(rows[0]):
                    if value == 0:
                        continue
                    nl = next((nl for nl, s in sets.items() if s == k and nl[1] == l), None)
                    if nl is None:
                        ok = False
                        break
                    by_orbital[nl] = value
        ts.iest = (by_orbital or None) if ok else _compact_spin(block.iest)
    else:
        ts.bases = [(b.l, b.eset, b.tail) for b in block.bases]
        ts.nqu = _compact_spin(block.nqu)
        if any(v for rows in block.iest for row in rows for v in row):
            ts.iest = _compact_spin(block.iest)
    return ts


def _compact_spin(per_set):
    """Drop the spin axis where all spins are equal."""
    if all(rows == [rows[0]] * len(rows) for rows in per_set):
        return [[rows[0]] for rows in per_set]
    return per_set


def spec_from_datafile(datafile):
    """
    The BasisSpec describing datafile; build(datafile, spec) reproduces it.
    Types of one element with identical settings share an element key;
    otherwise types are keyed by label (or number when labels repeat).
    """
    spec = BasisSpec(tails=[t.ksq for t in datafile.tails])
    per_type = {t.index: type_spec_from_block(t, datafile) for t in datafile.types}
    labels = [t.label for t in datafile.types]
    by_element = {}
    for t in datafile.types:
        by_element.setdefault(t.element, []).append(t)
    for element, types in by_element.items():
        specs = [per_type[t.index] for t in types]
        if all(s == specs[0] for s in specs):
            spec.types[element] = specs[0]
            continue
        for t in types:
            key = t.label if labels.count(t.label) == 1 and t.label != t.element else str(t.index)
            spec.types[key] = per_type[t.index]
    return spec


# --------------------------------------------------------------------------
# Spec -> TOML text
# --------------------------------------------------------------------------


def type_table(ts):
    """The TOML key/values of a TypeSpec (only the fields it sets)."""
    table = {}
    if ts.core is not None:
        tokens = compact_core(ts.core)
        table["core"] = (
            " ".join(tokens) if all(isinstance(tok, str) for tok in tokens) else tokens
        )
    if ts.orbitals is not None:
        table["orbitals"] = {nl_label(n, l): tails for (n, l), tails in ts.orbitals.items()}
    if ts.bases is not None:
        table["bases"] = [list(b) for b in ts.bases]
    if ts.nqu is not None:
        table["nqu"] = ts.nqu if any(len(r) > 1 for r in ts.nqu) else [r[0] for r in ts.nqu]
    if isinstance(ts.iest, dict):
        table["iest"] = {nl_label(n, l): v for (n, l), v in ts.iest.items()}
    elif ts.iest is not None:
        table["iest"] = ts.iest if any(len(r) > 1 for r in ts.iest) else [r[0] for r in ts.iest]
    return table


def spec_to_toml(spec, comments=None):
    """
    The [basis] section text for spec. comments: {type key: comment}.
    """
    comments = comments or {}
    lines = ["[basis]"]
    if spec.tails is not None:
        lines.append(
            f"tails = {_toml_value(spec.tails)}"
            "    # tail energies kappa^2 (Ry), referred to by number"
        )
    for key, ts in spec.types.items():
        lines.append("")
        header = f"[basis.types.{_toml_key(key)}]"
        if key in comments:
            header += f"    # {comments[key]}"
        lines.append(header)
        for name, value in type_table(ts).items():
            lines.append(f"{name} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"
