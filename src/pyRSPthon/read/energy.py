"""
Reader for the `e_entropy` file RSPt writes with a finite smearing
(conpot.F:981-1003): E(0), E(T) and the free energy F(T) in Ry.
"""

import os
from collections import namedtuple

EEntropy = namedtuple("EEntropy", ["e0", "et", "ft", "mtime"])


def read_e_entropy(fname="e_entropy", newer_than=None):
    """
    Returns EEntropy or None if the file is absent, unparsable or older
    than `newer_than` (a time.time() stamp, to ignore stale files).
    """
    try:
        mtime = os.path.getmtime(fname)
        if newer_than is not None and mtime < newer_than:
            return None
        values = {}
        with open(fname, "rt") as f:
            for line in f:
                if ":" not in line:
                    continue
                num, _, label = line.partition(":")
                try:
                    values[label.strip().split()[0]] = float(num.replace("D", "E"))
                except (ValueError, IndexError):
                    pass
    except OSError:
        return None
    if not {"E(0)", "E(T)", "F(T)"} <= values.keys():
        return None
    return EEntropy(values["E(0)"], values["E(T)"], values["F(T)"], mtime)
