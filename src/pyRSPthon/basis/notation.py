"""
Atomic-state notation for core states and basis orbitals.

    "3d"          n = 3, l = 2 (both j = l -/+ 1/2 for core states)
    "5f5/2"       one relativistic state, j = 5/2 (kappa = 3)
    "3p=0"        with an occupation (core states; default: full, 2j+1)
    "[Ar]"        noble-gas core: 1s 2s 2p 3s 3p

RSPt labels relativistic states by kappa: j = l + 1/2 is kappa = -(l+1),
j = l - 1/2 is kappa = l (s: -1; p: 1, -2; d: 2, -3; f: 3, -4).
"""

import re

L_LETTERS = "spdfghikl"

NOBLE_GASES = {
    "He": ["1s"],
    "Ne": ["1s", "2s", "2p"],
    "Ar": ["1s", "2s", "2p", "3s", "3p"],
    "Kr": ["1s", "2s", "2p", "3s", "3p", "3d", "4s", "4p"],
    "Xe": ["1s", "2s", "2p", "3s", "3p", "3d", "4s", "4p", "4d", "5s", "5p"],
    "Rn": [
        "1s", "2s", "2p", "3s", "3p", "3d", "4s", "4p", "4d", "4f",
        "5s", "5p", "5d", "6s", "6p",
    ],
}

_STATE = re.compile(
    r"^(?P<n>\d+)(?P<l>[a-z])(?:(?P<j>\d+)/2)?(?:=(?P<occ>[0-9]*\.?[0-9]*))?$"
)


class NotationError(ValueError):
    pass


def l_letter(l):
    return L_LETTERS[l]


def nl_label(n, l):
    return f"{n}{L_LETTERS[l]}"


def kappa_label(n, kappa):
    """'3p1/2' style label of one relativistic state."""
    l = kappa if kappa > 0 else -kappa - 1
    if l == 0:
        return nl_label(n, 0)
    twoj = 2 * l + (1 if kappa < 0 else -1)
    return f"{nl_label(n, l)}{twoj}/2"


def kappas(l, twoj=None):
    """
    The kappas of the l shell (j = l - 1/2 first, as symt writes them), or
    the one with the given 2j.
    """
    if twoj is None:
        return [-1] if l == 0 else [l, -(l + 1)]
    if twoj == 2 * l + 1:
        return [-(l + 1)]
    if l > 0 and twoj == 2 * l - 1:
        return [l]
    raise NotationError(f"j = {twoj}/2 is not possible for l = {l}")


def full_occupation(kappa):
    return 2 * abs(kappa)  # 2j + 1


def parse_state(token):
    """
    Parse '3d', '5f5/2', '3p=0' into (n, l, twoj or None, occ or None).
    """
    m = _STATE.match(token.strip().lower())
    if not m or m.group("l") not in L_LETTERS:
        raise NotationError(
            f"cannot read the state {token!r} (expected e.g. '3d', '5f5/2' or '3p=0')"
        )
    n = int(m.group("n"))
    l = L_LETTERS.index(m.group("l"))
    if n < l + 1:
        raise NotationError(f"{token!r}: n must be at least l + 1")
    twoj = int(m.group("j")) if m.group("j") else None
    if twoj is not None:
        kappas(l, twoj)  # validate
    occ = m.group("occ")
    if occ is not None:
        if occ in ("", "."):
            raise NotationError(f"{token!r}: missing occupation after '='")
        occ = float(occ)
    return n, l, twoj, occ


def parse_orbital(token):
    """
    A valence orbital: '4s', '3d' -> (n, l). No j or occupation.
    """
    n, l, twoj, occ = parse_state(token)
    if twoj is not None or occ is not None:
        raise NotationError(f"basis orbitals are given as nl (e.g. '3d'), got {token!r}")
    return n, l


def expand_core(entries):
    """
    Core states from a spec: a string ("[Ar] 3d 4s=0") or a list of strings
    and tables {state = "5f5/2", occ = 2, flag = 2}. Returns a list of
    (n, kappa, occ, flag) in the order given.
    """
    if isinstance(entries, str):
        entries = entries.replace(",", " ").split()
    states = []
    for entry in entries:
        flag = 0
        if isinstance(entry, dict):
            unknown = set(entry) - {"state", "occ", "flag"}
            if unknown or "state" not in entry:
                raise NotationError(
                    f"core table entries have keys state, occ and flag; got {entry!r}"
                )
            token = str(entry["state"])
            flag = int(entry.get("flag", 0))
            occ_override = entry.get("occ")
        else:
            token = str(entry)
            occ_override = None
        token = token.strip()
        if token.startswith("["):
            gas = token.strip("[]").capitalize()
            if gas not in NOBLE_GASES or isinstance(entry, dict):
                raise NotationError(f"unknown noble-gas core {token!r}")
            for nl in NOBLE_GASES[gas]:
                n, l, _, _ = parse_state(nl)
                states += [(n, k, float(full_occupation(k)), 0) for k in kappas(l)]
            continue
        n, l, twoj, occ = parse_state(token)
        if occ_override is not None:
            if occ is not None:
                raise NotationError(f"{entry!r}: occupation given twice")
            occ = float(occ_override)
        ks = kappas(l, twoj)
        if occ is None:
            states += [(n, k, float(full_occupation(k)), flag) for k in ks]
        elif occ == 0:
            states += [(n, k, 0.0, flag) for k in ks]
        elif len(ks) == 1:
            # Up to the whole shell: a scalar-relativistic open core (flag
            # +-1) puts a spin channel's 2l+1 electrons on one kappa line.
            if occ > 2 * (2 * l + 1):
                raise NotationError(
                    f"{token!r}: occupation {occ} exceeds the shell's {2 * (2 * l + 1)}"
                )
            states.append((n, ks[0], occ, flag))
        elif occ == sum(full_occupation(k) for k in ks):
            states += [(n, k, float(full_occupation(k)), flag) for k in ks]
        else:
            raise NotationError(
                f"{token!r}: give a partial occupation per j, e.g. "
                f"'{nl_label(n, l)}{2 * l - 1}/2={occ}'"
            )
    return states


def compact_core(states):
    """
    The inverse of expand_core: a short list of tokens/tables reproducing
    states (n, kappa, occ, flag) exactly, in order.
    """
    tokens = []
    i = 0
    while i < len(states):
        n, kappa, occ, flag = states[i]
        l = kappa if kappa > 0 else -kappa - 1
        shell = kappas(l)
        group = states[i : i + len(shell)]
        if [s[:2] for s in group] == [(n, k) for k in shell] and len({(s[2] == 0, s[3]) for s in group}) == 1:
            full = all(s[2] == full_occupation(s[1]) for s in group)
            empty = all(s[2] == 0 for s in group)
            if full or empty:
                token = nl_label(n, l) + ("" if full else "=0")
                tokens.append(token if flag == 0 else {"state": token, "flag": flag})
                i += len(shell)
                continue
        token = kappa_label(n, kappa)
        if occ != full_occupation(kappa):
            token += f"={occ:g}"
        tokens.append(token if flag == 0 else {"state": token, "flag": flag})
        i += 1

    # noble-gas prefix (largest first)
    for gas, shells in sorted(NOBLE_GASES.items(), key=lambda kv: -len(kv[1])):
        if tokens[: len(shells)] == shells:
            return [f"[{gas}]"] + tokens[len(shells) :]
    return tokens
