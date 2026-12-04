"""
The [basis] section of pyrspthon.toml: LMTO basis and core configuration
per atom type.

    [basis]
    tails = [-0.3, -1.5, -2.3]       # tail energies kappa^2 (Ry), the default;
                                     # a basis function names its tail by
                                     # number (1-based)

    [basis.types.Fe]                 # element, type label or type number
    orbitals = ["4s", "4p", "3d", "3s", "3p"]
    iest = { "4s" = 20, "4p" = 21 }  # energy-parameter flags (default 0)

Without tails, `pyrspthon init` uses DEFAULT_TAILS. They are all negative:
a positive kappa^2 puts a pole in the structure constants on the sphere
|k+G|^2 = kappa^2, and a k-point within ~1e-5 Ry of it wrecks the SCF.

Orbitals given as a list (or a string "4s 4p 3d") get the default tails:
every orbital in energy set 1 (valence s, p, d, f) gets tails 1-3,
semicore orbitals (set 2 and up) tails 1-2 (as many as there are). symt
gives set-1 d and f only two; with the default tails the third lowers the
total energy by 0.1-0.9 mRy/atom for d (Na, Si, Cu, Al, Fe) and 0.1-0.5
for f (Gd, Ce, U). A table gives the tails explicitly:

    orbitals = { "4s" = [1, 2, 3], "4p" = [1, 2, 3], "3d" = [1, 2],
                 "3s" = [1, 2], "3p" = [1, 2] }

core sets the core states; without it the type keeps its core:

    core = "[Ne] 3s=0 3p=0"          # occupation 0: reference level only,
                                     # as symt writes semicore states

An orbital in energy set 2 or higher (semicore) that the core lists as
occupied is moved out of the core (occupation 0, with a warning), so
`orbitals` alone is enough to add semicore states.

Energy sets follow from the orbitals: for each l the highest n is in set 1,
the next (semicore) in set 2, and so on. One set holds one principal
quantum number per l (nqu is per l and set), so two n of one l always
end up in different sets. `sets` groups them explicitly, set 1 first:

    sets = [["4s", "4p", "4d"], ["3d", "3s", "3p"]]

Every orbital is in exactly one set. A state listed in `sets` but not in
`orbitals` (3s and 3p above) gets no basis functions; it only sets the
principal quantum number of that l in that set, and iest may name it.
Without `sets`, l channels without an orbital in a set take the n of set
1, or else the lowest shell above the occupied core. Explicit low-level
arrays can be given instead:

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

TYPE_KEYS = {"core", "orbitals", "sets", "iest", "nqu", "bases"}

# The default tail energies (kappa^2, Ry), all negative: a positive one has
# a pole in the structure constants where |k+G|^2 = kappa^2, and a k-point
# within ~1e-5 Ry of that sphere gives ghost states (within ~3e-5, no
# convergence). symt writes [0.3, -2.3, -1.5].
DEFAULT_TAILS = (-0.3, -1.5, -2.3)

# The default tails of an orbital given in a list: every orbital of energy
# set 1 (valence s, p, d, f) gets all three, semicore (set 2 and up) the
# first two. symt (symt_etc.c v_tail/c_tail) gives only s and p three; the
# third lowers the total energy by 0.1-0.9 mRy/atom for d (Na, Si, Cu, Al,
# Fe) and 0.1-0.5 for f (Gd, Ce, U).
VALENCE_TAILS = (1, 2, 3)
OTHER_TAILS = (1, 2)


class BasisSpecError(ValueError):
    pass


@dataclass
class TypeSpec:
    core: list | None = None  # [(n, kappa, occ, flag)]
    orbitals: dict | None = None  # {(n, l): [tails] or None = symt's} (ordered)
    sets: list | None = None  # [[(n, l), ...] per energy set]
    iest: dict | list | None = None  # {(n, l): flag} or [set][spin][l]
    nqu: list | None = None  # [set][spin][l]
    bases: list | None = None  # [(l, set, tail)]
    # the [basis.types.<key>] tables merged into this one (for messages)
    sources: list | None = field(default=None, compare=False, repr=False)

    def merged(self, other):
        """self with the fields other sets."""
        out = copy.deepcopy(self)
        for name in TYPE_KEYS:
            value = getattr(other, name)
            if value is not None:
                setattr(out, name, copy.deepcopy(value))
        out.sources = (self.sources or []) + (other.sources or [])
        return out


@dataclass
class BasisSpec:
    tails: list | None = None
    types: dict = field(default_factory=dict)  # key -> TypeSpec
    # also give the basis channels of the types the spec leaves alone the
    # default flag (pyrspthon init does, for symt's files)
    pin_all: bool = False


# The default iest of a basis channel: the band centre, recomputed in every
# RSPt run. RSPt itself turns 0 into -1 on basis channels only in the first
# run (seteparm, without an eparm file). After that a 0 channel follows the
# Broyden mixing towards the occupied centre of gravity (conden's ebar),
# which can give its radial function a node too many ("Wrong node count").
# Channels without basis functions keep 0: following ebar is the better
# choice there (forcing -1 raised the total energy by 18-72 mRy for
# Cu, Fe and NiO).
BASIS_IEST = -1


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
            if isinstance(orbitals, (str, list)):
                ts.orbitals = {}
                for token in _tokens(orbitals, f"{where} orbitals"):
                    nl = parse_orbital(token)
                    if nl in ts.orbitals:
                        raise BasisSpecError(f"{where}: orbital {token!r} given twice")
                    ts.orbitals[nl] = None
                orbitals = {}
            elif not isinstance(orbitals, dict):
                raise BasisSpecError(
                    f'{where} orbitals must be a list ["4s", "3d"] or a table '
                    '{ "4s" = [1, 2], ... }'
                )
            else:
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
        if "sets" in table:
            sets = table["sets"]
            if not isinstance(sets, list) or not sets:
                raise BasisSpecError(f'{where} sets: expected [["4s", "4p", "3d"], ["3s", "3p"]]')
            ts.sets = []
            for k, group in enumerate(sets, start=1):
                if group in ([], ""):
                    raise BasisSpecError(f"{where} sets: energy set {k} is empty")
                ts.sets.append([parse_orbital(tok) for tok in _tokens(group, f"{where} sets")])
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
    if ts.sets is not None and ts.bases is not None:
        raise BasisSpecError(f"{where}: sets go with orbitals; bases give the set of each function")
    ts.sources = [str(key)]
    return ts


def _tokens(value, what):
    """A list of state tokens from a list of strings or one string."""
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        tokens = list(value)
    else:
        raise BasisSpecError(f"{what}: expected orbitals like \"4s\", got {value!r}")
    if not tokens:
        raise BasisSpecError(f"{what}: empty list of orbitals")
    return tokens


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


def _auto_sets(orbitals):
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


def check_sets(orbitals, sets, where="", sources=None):
    """
    Raise BasisSpecError unless sets ([[(n, l), ...] per set]) is a valid
    grouping of orbitals: each orbital in exactly one set, one n per l
    in a set, no empty set.
    """
    problems = []
    seen = {}
    for k, group in enumerate(sets, start=1):
        if not group:
            problems.append(f"energy set {k} is empty")
        by_l = {}
        for n, l in group:
            if (n, l) in seen:
                problems.append(
                    f"{nl_label(n, l)} is in energy sets {seen[(n, l)]} and {k}; give it once"
                )
            seen.setdefault((n, l), k)
            by_l.setdefault(l, []).append(n)
        for l, ns in by_l.items():
            if len(ns) > 1:
                labels = ", ".join(nl_label(n, l) for n in ns)
                problems.append(
                    f"energy set {k} holds {labels}: one set has a single principal "
                    f"quantum number per l (nqu); put them in different sets"
                )
    missing = [nl for nl in orbitals if nl not in seen]
    if missing:
        problems.append(
            "orbital(s) " + ", ".join(nl_label(*nl) for nl in missing) + " are in no energy set"
        )
    if problems:
        origin = ""
        if sources and len(sources) > 1:
            origin = (
                f" (orbitals and sets merged from [basis.types.{'], [basis.types.'.join(sources)}]: "
                "a table that changes orbitals may need its own sets)"
            )
        raise BasisSpecError(f"{where}: " + "; ".join(problems) + origin)


def _layout(ts):
    """
    {(n, l): set} of every orbital of ts, plus the states named only in
    sets (no basis functions, they fix nqu).
    """
    if ts.sets is None:
        return _auto_sets(ts.orbitals)
    return {nl: k for k, group in enumerate(ts.sets, start=1) for nl in group}


def default_tails(l, eset, ntls):
    """The default tails for an orbital of l in energy set eset."""
    tails = VALENCE_TAILS if eset == 1 else OTHER_TAILS
    return [t for t in tails if t <= ntls] or [1]


def _bases_from_orbitals(orbitals, layout, ntls):
    ordered = sorted(orbitals, key=lambda nl: (layout[nl], nl[1]))
    out = []
    for n, l in ordered:
        k = layout[(n, l)]
        tails = orbitals[(n, l)]
        if tails is None:
            tails = default_tails(l, k, ntls)
        out += [(l, k, tail) for tail in tails]
    return out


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


def _default_nqu(layout, core, lmax, nsets):
    in_set = {(k, l): n for (n, l), k in layout.items()}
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
    notes = []
    layouts = {}
    for t in datafile.types:
        ts = resolved.get(t.index)
        if ts is None:
            continue
        where = f"type {t.index} ({t.label})"
        if ts.sets is not None and ts.orbitals is None:
            raise BasisSpecError(f"{where}: sets need orbitals")
        if ts.core is not None:
            t.core = [CoreState(*state) for state in ts.core]
        if ts.bases is not None:
            t.bases = [Basis(*b) for b in ts.bases]
        elif ts.orbitals is not None:
            if ts.sets is not None:
                check_sets(ts.orbitals, ts.sets, where, ts.sources)
            layout = layouts[t.index] = _layout(ts)
            t.bases = [Basis(*b) for b in _bases_from_orbitals(ts.orbitals, layout, len(datafile.tails))]
            notes += _free_semicore(t, ts.orbitals, layout, where)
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
            t.nqu = [[row] * nspin for row in _default_nqu(layouts[t.index], t.core, lmax, nsets)]
            t.nqu = [[list(r) for r in rows] for rows in t.nqu]
        else:
            t.nqu = _spin_expand(
                t.nqu, nspin, nsets, f"{where} nqu", fill=lambda k, t=t: copy.deepcopy(t.nqu[0])
            )

        zeros = [[0] * (lmax + 1) for _ in range(nspin)]
        if ts is not None and isinstance(ts.iest, list):
            t.iest = _spin_expand(ts.iest, nspin, nsets, f"{where} iest")
        elif ts is not None and ts.orbitals is not None:
            sets = layouts[t.index]
            t.iest = [copy.deepcopy(zeros) for _ in range(nsets)]
            for b in t.bases:
                for sp in range(nspin):
                    t.iest[b.eset - 1][sp][b.l] = BASIS_IEST
            for (n, l), value in (ts.iest or {}).items():
                if (n, l) not in sets:
                    raise BasisSpecError(
                        f"{where}: iest for {nl_label(n, l)}, which is not in orbitals or sets"
                    )
                for sp in range(nspin):
                    t.iest[sets[(n, l)] - 1][sp][l] = value
        else:
            t.iest = _spin_expand(
                t.iest, nspin, nsets, f"{where} iest", fill=lambda k: copy.deepcopy(zeros)
            )

    if spec.pin_all:
        for t in datafile.types:
            if t.index not in generated:
                pin_basis_channels(t)

    datafile.nsets = nsets
    delta = sum(
        t.natom * (old_core_e[t.index] - t.core_electrons) for t in datafile.types
    )
    if delta:
        datafile.zval = round(datafile.zval + delta, 10)
    datafile.warnings = notes + validate(datafile)
    return datafile


def pin_basis_channels(t):
    """
    Give the basis channels of type block t with iest 0 or 9 (both mean
    -1 there in RSPt's first run only) the default BASIS_IEST. Returns
    the number of changed values.
    """
    changed = 0
    for b in t.bases:
        for row in t.iest[b.eset - 1]:
            if row[b.l] in (0, 9):
                row[b.l] = BASIS_IEST
                changed += 1
    return changed


def _free_semicore(t, orbitals, layout, where):
    """
    Give occupied core states that are semicore orbitals (energy set 2 or
    higher) occupation 0, as symt writes them. Returns the notes.
    """
    moved = []
    for (n, l) in orbitals:
        if layout[(n, l)] < 2:
            continue
        hits = [c for c in t.core if c.n == n and c.l == l and c.occ > 0]
        for c in hits:
            c.occ = 0.0
        if hits:
            moved.append(nl_label(n, l))
    if not moved:
        return []
    return [
        f"{where}: {', '.join(moved)} are semicore orbitals, so their core "
        "occupation is set to 0 (they are valence states now)"
    ]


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
    orbitals, sets, iest) where that regenerates the file, explicit arrays
    where it does not.
    """
    core = [(c.n, c.kappa, c.occ, c.flag) for c in block.core]
    ts = TypeSpec(core=core)
    lmax, nsets, nspin = datafile.lmax, datafile.nsets, datafile.nspin
    ntls = len(datafile.tails)

    # orbitals: (n, l) of every basis, n from nqu of its set (spin 1)
    orbitals, layout = {}, {}
    consistent = True
    for b in block.bases:
        try:
            n = block.nqu[b.eset - 1][0][b.l]
        except IndexError:
            consistent = False
            break
        if layout.setdefault((n, b.l), b.eset) != b.eset:
            consistent = False  # one orbital in two sets
            break
        orbitals.setdefault((n, b.l), []).append(b.tail)
    sets = None
    if consistent and _auto_sets(orbitals) != layout:
        sets = _sets_list(layout, nsets)
        consistent = sets is not None
    if consistent and [(b.l, b.eset, b.tail) for b in block.bases] == _bases_from_orbitals(
        orbitals, layout, ntls
    ):
        if all(orbitals[nl] == default_tails(nl[1], layout[nl], ntls) for nl in orbitals):
            orbitals = dict.fromkeys(orbitals)
        ts.orbitals = orbitals
        # states without basis functions that fix nqu: only with explicit sets
        nqu = _default_nqu(layout, block.core, lmax, nsets)
        target = _compact_spin(block.nqu)
        if [[row] for row in nqu] != target and all(len(r) == 1 for r in target):
            extra = dict(layout)
            for k in range(nsets):
                for l in range(lmax + 1):
                    n = target[k][0][l]
                    if nqu[k][l] != n and (n, l) not in extra and n >= l + 1:
                        extra[(n, l)] = k + 1
            trial = _sets_list(extra, nsets)
            try:
                check_sets(orbitals, trial)
                ok = [[row] for row in _default_nqu(extra, block.core, lmax, nsets)] == target
            except BasisSpecError:
                ok = False
            if ok:
                layout, sets = extra, trial
        if sets is not None:
            ts.sets = sets
        if [[row] * nspin for row in _default_nqu(layout, block.core, lmax, nsets)] != block.nqu:
            ts.nqu = _compact_spin(block.nqu)
        # iest by orbital?
        by_orbital = {}
        ok = all(rows == [rows[0]] * len(rows) for rows in block.iest)
        if ok:
            channels = {(b.eset, b.l) for b in block.bases}
            for k, rows in enumerate(block.iest, start=1):
                for l, value in enumerate(rows[0]):
                    if value == (BASIS_IEST if (k, l) in channels else 0):
                        continue
                    nl = next((nl for nl, s in layout.items() if s == k and nl[1] == l), None)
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


def _sets_list(layout, nsets):
    """{(n, l): set} -> [[(n, l), ...] per set] (sets 1..max), or None if a set is empty."""
    top = max(layout.values(), default=0)
    groups = [[nl for nl, k in layout.items() if k == s] for s in range(1, top + 1)]
    if any(not g for g in groups):
        return None
    return [sorted(g, key=lambda nl: (nl[1], -nl[0])) for g in groups]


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


def default_spec(datafile, indices=None):
    """
    pyrspthon's default basis for the types of a fresh symt datafile:
    symt's core and orbitals, DEFAULT_TAILS, the default tails per orbital
    (three for set 1, two for semicore, see default_tails) and iest BASIS_IEST on the
    basis channels. indices: only these type numbers (default all); an
    element whose types are all included gets one table keyed by element.
    Returns (spec, {key: comment}).
    """
    df = copy.deepcopy(datafile)
    for t in df.types:
        pin_basis_channels(t)
    wanted = {t.index for t in df.types} if indices is None else set(indices)
    labels = [t.label for t in df.types]
    by_element = {}
    for t in df.types:
        by_element.setdefault(t.element, []).append(t)
    spec = BasisSpec(tails=list(DEFAULT_TAILS))
    comments = {}

    def one(t):
        ts = type_spec_from_block(t, df)
        if ts.orbitals is not None:
            ts.orbitals = dict.fromkeys(ts.orbitals)  # the default tails
        return ts

    for element, types in by_element.items():
        chosen = [t for t in types if t.index in wanted]
        if not chosen:
            continue
        specs = [one(t) for t in chosen]
        if len(chosen) == len(types) and all(ts == specs[0] for ts in specs):
            spec.types[element] = specs[0]
            comments[element] = _type_comment(chosen)
            continue
        for t, ts in zip(chosen, specs):
            key = t.label if labels.count(t.label) == 1 and t.label != t.element else str(t.index)
            spec.types[key] = ts
            comments[key] = _type_comment([t])
    return spec, comments


def _type_comment(types):
    """'type 1 (26a), 1 atom(s), Z = 26; ...' as `pyrspthon basis show` writes it."""
    return "; ".join(f"type {t.index} ({t.label}), {t.natom} atom(s), Z = {t.z:g}" for t in types)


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
        if all(tails is None for tails in ts.orbitals.values()):
            table["orbitals"] = [nl_label(n, l) for (n, l) in ts.orbitals]
        else:
            table["orbitals"] = {
                nl_label(n, l): tails for (n, l), tails in ts.orbitals.items()
            }
    if ts.sets is not None:
        table["sets"] = [[nl_label(n, l) for (n, l) in group] for group in ts.sets]
    if ts.bases is not None:
        table["bases"] = [list(b) for b in ts.bases]
    if ts.nqu is not None:
        table["nqu"] = ts.nqu if any(len(r) > 1 for r in ts.nqu) else [r[0] for r in ts.nqu]
    if isinstance(ts.iest, dict):
        table["iest"] = {nl_label(n, l): v for (n, l), v in ts.iest.items()}
    elif ts.iest is not None:
        table["iest"] = ts.iest if any(len(r) > 1 for r in ts.iest) else [r[0] for r in ts.iest]
    return table


def spec_to_toml(spec, comments=None, header=True):
    """
    The [basis] section text for spec. comments: {type key: comment}.
    header=False: only the [basis.types.<key>] tables (to add to a [basis]
    that exists).
    """
    comments = comments or {}
    lines = []
    if header:
        lines.append("[basis]")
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
    return "\n".join(lines).lstrip("\n") + "\n"
