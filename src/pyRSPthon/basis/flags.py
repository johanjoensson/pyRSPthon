"""
Checks of the core flags and the energy-parameter (iest) "basis flags"
against what RSPt actually does with them.

Core flags (rspt/rsptDir/src/cored.F90:175-250, valcore.F, readin.F:1180-1220)
are dispatched on abs(flag):

    0      normal (Dirac) core state of this kappa: occupation <= 2j+1
    2      core SIC on this kappa state (siccore_c)
    1      "valcore": a scalar core state. Only l is taken from kappa; the
           line holds the whole l shell (occupation up to 2(2l+1)), filled by
           Hund's rule in spin-polarized runs: the majority channel gets
           min(occ, 2l+1). Sign: >= 1 fills the lower-energy spin first, -1
           the other one. With fullrel (dofulrel) valcore never looks at the
           sign, and readin stops on -1 (but not on -3).
    3      scalar (as 1); the SIC part is NOT applied (the scalar branch never
           looks at docoresic)
    4      as 1, but non-relativistic (dofulrel = .false.)
    5      as 4, and the spin axis is fixed instead of chosen by energy
           (axisflag): 5 puts the majority on spin 1, -5 on spin 2; not
           checked by readin ("unchecked core flag 5")
    other  no case matches: a plain Dirac core state

    -2 runs SIC through abs(), but cored only records SIC cores for flag == 2
    (exist_siccore, core_sic), so conpot's SIC handling is skipped.

    readin stops when, among the states with flag 1 (or -1), one has the same
    l as the previous one ("double counted spin polarized core states").

Energy-parameter flags iest (seteparm.F, senenus.F):

    seteparm runs only when there is no eparm file, i.e. in the first RSPt
    run of a calculation (drspt.F: setep = 1 without eparm; getep saves
    iest, resteset restores it after setene). In that run, going through
    the bases in order, the flag of each basis channel (l, set) becomes -1
    if it is 0 or 9 and -|flag| otherwise, so basis channels are enforced;
    that value is copied to *every* set whose nqu(l) is the same n (same
    spin), overwriting what those sets had. The first basis channel of an
    (l, n) therefore decides it. Channels without a basis keep their value,
    except that 0/9 become -1 when nqu(l) != l+1 (0 with nqu = l+1 sets
    eparm to 0 Ry).

    Every later run reads the energies from eparm and applies the flags of
    the data file as they are: senenus leaves a 0 channel alone (the
    "energy reset" column of out stays empty). Every channel, whatever its
    flag, is mixed at the end of each run (conpot: setev/broydn/unsetev)
    towards ebar, the centre of gravity of the occupied l character of its
    type and set (conden). With prnt(23) (symt's default) this happens in
    the potential's Broyden vector; with prnt(22), and always in the first
    run, separately ("ejac"). With neither, the energies are not mixed. The
    mixed values go to eparm. The next run starts from them, and senenus
    then overrides the channels with a nonzero flag. So a 0 channel follows
    the occupied centre of gravity. In the first run, with pmix = 0.5, the
    l = 3..8 channels of Cu go from 0 Ry to half their ebar, and the 3d goes
    from 0.559 to 0.571 Ry, which has a node too many in the second
    iteration's potential. The warnings below about what seteparm
    overrides describe the first run.

    senenus, per channel with iest != 0 (setene.F; the energies are those
    where the radial function of nqu in the current spherical potential
    has a given logarithmic derivative D at the sphere boundary):
      1  band centre (D = -1) 2  band bottom        3  3/4 to the band top
      4  placeholder (e4 + .01)
      (1-4 are applied when negative, or when they raise the energy)
      7  zero                 8  interstitial average kinetic energy
      9  the (2l+1)-weighted average of the set's other energies (all
         channels except 7/8/9); only reachable on a channel without basis
         functions and nqu = l+1, since seteparm turns it into -1 otherwise
      10+l'  copy the linearization energy of l' (same type/set/spin),
             applied when negative or when it raises the energy
      20+l'  ecco(j, l'): j is the slot of this channel's nqu in setene's
             list lnpr(:, l) of distinct principal numbers of l (built from
             set nsets down to 1). ecco(j, l) is the energy at which the
             radial function with principal number lnpr(j, l) has the same
             logarithmic derivative bcco(l) at the boundary as the function
             with the *lowest* principal number of l (setene.F:221-257).
             So it refers to principal numbers, not energy sets: the channel
             is matched against the deepest n of that l, wherever that n
             sits. Only l' = l is sensible (what symt writes); otherwise j
             indexes l''s list with l's slot.
    0  no change by senenus (the energy keeps the value mixed towards the
       occupied centre of gravity, see above); in the first run seteparm
       leaves 0 only on channels without a basis
    anything else (5, 6, 11+lmax..19, > 20+lmax) is silently ignored.
    With core SIC, an iest 0 channel matching the SIC state gets the SIC
    energy (in the first run seteparm leaves no 0 on a basis channel).
"""

from .notation import kappa_label, nl_label

CORE_FLAGS = {0, 1, -1, 2, 3, -3, 4, -4, 5, -5}
SCALAR = {1, 3, 4, 5}


def _iest_effect(value, l, lmax):
    """None if RSPt does something with an iest value, else why not."""
    a = abs(value)
    if a in (0, 1, 2, 3, 4, 7, 8, 9):
        return None
    if 10 <= a <= 10 + lmax:
        return "copies its own energy (no effect)" if a - 10 == l else None
    if 20 <= a <= 20 + lmax:
        return None
    return "is not a known flag and is ignored by RSPt (senenus)"


def check_core_flags(datafile, t):
    """
    (errors, warnings) for the core states of type block t.
    """
    errors, warnings = [], []
    where = f"type {t.index} ({t.label})"
    spinpol, fullrel = datafile.spinpol, datafile.fullrel

    def name(c):
        return kappa_label(c.n, c.kappa)

    for c in t.core:
        f = c.flag
        a = abs(f)
        if f not in CORE_FLAGS:
            warnings.append(
                f"{where}: core flag {f} of {name(c)} is not a flag RSPt knows; "
                "it is treated as a normal core state (flag 0)"
            )
            a = 0
        if a in SCALAR:
            cap = 2 * (2 * c.l + 1)
            if c.occ > cap:
                errors.append(
                    f"{where}: {name(c)} with flag {f} holds the whole {nl_label(c.n, c.l)} "
                    f"shell, at most {cap} electrons; got {c.occ:g}"
                )
        elif c.occ > 2 * abs(c.kappa):
            errors.append(
                f"{where}: {name(c)} (flag {f}) is one relativistic state with at most "
                f"{2 * abs(c.kappa)} electrons; got {c.occ:g}. For a whole-shell "
                "(scalar) occupation use flag 1, 4 or 5"
            )
        if f == -1 and fullrel:
            errors.append(
                f"{where}: core flag -1 on {name(c)} with fullrel stops RSPt "
                "(the fully relativistic core ignores the sign; use 4 or 5 for a scalar core)"
            )
        elif f in (-3,) and fullrel:
            warnings.append(
                f"{where}: core flag -3 on {name(c)}: with fullrel the sign is ignored"
            )
        if f == -2:
            errors.append(
                f"{where}: core flag -2 on {name(c)} runs SIC but RSPt only registers SIC "
                "cores with flag 2 (cored exist_siccore/core_sic), so the SIC potential is "
                "not handled; use 2"
            )
        if a == 3:
            warnings.append(
                f"{where}: core flag {f} on {name(c)} is a scalar core like {f // 3}; the "
                "SIC part is not applied by RSPt (cored ignores docoresic for scalar cores). "
                "Use 2 for a SIC core"
            )
        if not spinpol and (f < 0 and a in SCALAR or a == 5):
            warnings.append(
                f"{where}: core flag {f} on {name(c)}: the sign"
                + (" and axis choice" if a == 5 else "")
                + " only matter in spin-polarized runs"
            )

    # A scalar line describes the whole nl shell; another occupied line of
    # the same n and l is a second, independent set of the same orbitals.
    # RSPt accepts it, but the shell is then filled twice.
    for c in t.core:
        if abs(c.flag) in SCALAR and c.flag in CORE_FLAGS:
            others = [o for o in t.core if o is not c and o.n == c.n and o.l == c.l and o.occ > 0]
            if not others:
                continue
            total = c.occ + sum(o.occ for o in others)
            cap = 2 * (2 * c.l + 1)
            msg = (
                f"{where}: {name(c)} with flag {c.flag} is the whole {nl_label(c.n, c.l)} "
                f"shell, but " + ", ".join(f"{name(o)} (occupation {o.occ:g})" for o in others)
                + " also put electrons in it"
            )
            if total > cap:
                errors.append(f"{msg}: {total:g} electrons in a shell of {cap}")
            else:
                warnings.append(f"{msg}; give the other line occupation 0 unless intended")

    # readin.F:1194-1220: consecutive flag +-1 states with the same l stop RSPt
    for spin in (1, -1):
        flagged = [c for c in t.core if c.flag == spin]
        if len(flagged) < 2:
            continue
        for prev, cur in zip(flagged, flagged[1:]):
            if prev.l == cur.l:
                errors.append(
                    f"{where}: core states {name(prev)} and {name(cur)} both have flag {spin} "
                    f"and l = {cur.l}; RSPt stops (flag {spin} converts kappa to l before the "
                    "Hund's rule filling, so the shell would be counted twice). One line per "
                    "shell is enough; for intentionally separate shells RSPt suggests the "
                    "unchecked flag 5"
                )
    return list(dict.fromkeys(errors)), list(dict.fromkeys(warnings))


def check_iest(datafile, t):
    """
    (errors, warnings) for the energy-parameter flags of type block t.
    """
    errors, warnings = [], []
    where = f"type {t.index} ({t.label})"
    lmax = datafile.lmax
    nsets = len(t.iest)
    basis_channels = {}  # (l, set) -> first basis index
    for i, b in enumerate(t.bases):
        basis_channels.setdefault((b.l, b.eset), i)

    for sp in range(len(t.iest[0]) if t.iest else 0):
        spin = f" spin {sp + 1}" if len(t.iest[0]) > 1 else ""
        for k in range(nsets):
            for l, value in enumerate(t.iest[k][sp]):
                why = _iest_effect(value, l, lmax)
                if why and value:
                    warnings.append(f"{where}: iest {value} for l = {l} in set {k + 1}{spin} {why}")
                a = abs(value)
                if 20 <= a <= 20 + lmax and a - 20 != l:
                    warnings.append(
                        f"{where}: iest {value} for l = {l} in set {k + 1}{spin} takes the "
                        f"centre of l = {a - 20} at the slot of l = {l}'s principal numbers "
                        f"(senenus ecco(j, {a - 19})); symt only uses 20 + l"
                    )

        for (l, s) in basis_channels:
            if s <= nsets and l <= lmax and t.iest[s - 1][sp][l] == 9:
                warnings.append(
                    f"{where}: iest 9 for l = {l} in set {s}{spin} is a basis channel, where "
                    "RSPt's first run (seteparm) turns 9 into -1 (band centre), not the average energy"
                )

        # seteparm: going through the bases in order, a basis channel's flag
        # (0/9 -> -1, else -|flag|) is copied to every set with the same
        # (l, n). The first basis channel of an (l, n) therefore decides it
        # for all sets: later ones read the value already written.
        governing = {}  # (l, n) -> (set, raw value, effective value)
        for (l, s), _ in sorted(basis_channels.items(), key=lambda kv: kv[1]):
            if s > nsets or l > lmax:
                continue
            n = t.nqu[s - 1][sp][l]
            value = t.iest[s - 1][sp][l]
            effective = -1 if value in (0, 9) else -abs(value)
            if (l, n) not in governing:
                governing[(l, n)] = (s, value, effective)
            elif effective != governing[(l, n)][2]:
                s0, v0, _ = governing[(l, n)]
                warnings.append(
                    f"{where}: sets {s0} and {s}{spin} both have {nl_label(n, l)} basis "
                    f"functions with different iest ({v0} and {value}); RSPt (seteparm) "
                    f"uses {v0} for both"
                )
        for (l, n), (s, value, effective) in governing.items():
            for j in range(nsets):
                if j == s - 1 or t.nqu[j][sp][l] != n or (l, j + 1) in basis_channels:
                    continue
                other = t.iest[j][sp][l]
                if other not in (0, 9) and -abs(other) != effective:
                    warnings.append(
                        f"{where}: iest {other} for l = {l} in set {j + 1}{spin} is replaced "
                        f"by {effective} from the {nl_label(n, l)} basis of set {s} (seteparm "
                        "copies it to every set with the same n)"
                    )

    # iest 20+l: setene matches every principal number of l to the lowest
    # one, collected from nqu of all sets and spins (lnpr, bcco).
    nspin = len(t.iest[0]) if t.iest else 0
    for l in range(lmax + 1):
        users = [
            (k + 1, sp)
            for k in range(nsets)
            for sp in range(nspin)
            if abs(t.iest[k][sp][l]) == 20 + l
        ]
        if not users:
            continue
        all_n = {t.nqu[k][sp][l] for k in range(nsets) for sp in range(nspin)}
        sets = ", ".join(sorted({str(k) for k, _ in users}))
        if len(all_n) == 1:
            warnings.append(
                f"{where}: iest {20 + l} for l = {l} (set {sets}) has nothing to match: "
                f"every set has n = {all_n.pop()}, so setene matches the function to itself "
                "(the energy where it has its own boundary logarithmic derivative)"
            )
            continue
        basis_n = {
            t.nqu[s - 1][sp][l]
            for (bl, s) in basis_channels
            if bl == l and s <= nsets
            for sp in range(nspin)
        }
        lowest = min(all_n)
        if basis_n and lowest < min(basis_n):
            unused = sorted(
                {k + 1 for k in range(nsets) for sp in range(nspin) if t.nqu[k][sp][l] == lowest}
            )
            warnings.append(
                f"{where}: iest {20 + l} for l = {l} (set {sets}) is matched to n = {lowest}, "
                f"the lowest nqu of l = {l}. Only set(s) {', '.join(map(str, unused))} have "
                f"that n, with no l = {l} basis functions; the lowest n with a basis is "
                f"{min(basis_n)}. setene takes the reference from the nqu of all sets "
                "(lnpr/bcco)"
            )
    return list(dict.fromkeys(errors)), list(dict.fromkeys(warnings))


def check_flags(datafile):
    """(errors, warnings) for all types of datafile."""
    errors, warnings = [], []
    for t in datafile.types:
        for check in (check_core_flags, check_iest):
            e, w = check(datafile, t)
            errors += e
            warnings += w
    return errors, warnings
