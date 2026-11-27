"""
Reader for RSPt's per-type harmonic coefficient files: `deltatau` (input,
atom displacements) and `forces` (output of a force iteration).

Layout (runsf.c:write_deltatau, writeforce1.F), per type:
     (i6)
         n [// (harms for type k)]
     (f18.0)              <- only when n > 0
     value  (n lines)
"""

import numpy as np


def read_harmonic_file(fname):
    """
    Returns a list (one entry per type) of float arrays of coefficients.
    Tolerates a trailing `// (harms for type n)` comment and Fortran style
    numbers without leading zero (".5000").
    """
    with open(fname, "rt") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    out = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != "(i6)":
            raise ValueError(f"{fname}: expected '(i6)' line, got {lines[i]!r}")
        n = int(lines[i + 1].split("//")[0].split()[0])
        i += 2
        if n > 0:
            if lines[i].strip() != "(f18.0)" and lines[i].strip() != "(3f18.0)":
                raise ValueError(f"{fname}: expected a format line, got {lines[i]!r}")
            i += 1
            vals = []
            while len(vals) < n:
                vals += [float(x) for x in lines[i].split()]
                i += 1
            if len(vals) != n:
                raise ValueError(f"{fname}: expected {n} values, found {len(vals)}")
            out.append(np.array(vals))
        else:
            out.append(np.zeros(0))
    return out
