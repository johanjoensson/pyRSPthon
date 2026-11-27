"""
Writer for the RSPt `deltatau` file (atom displacements, read by readtau.F).
"""

from .fortran import fortran_float


def write_deltatau(per_type, fname="deltatau", expected=None):
    """
    Write one block per type in the layout of runsf.c:write_deltatau.

    Parameters:
    ===========
    per_type: list of sequences of floats - coefficients per type, in units
              of the length scale (one per symmetry-allowed l=1 harmonic)
    expected: optional list of per-type coefficient counts (e.g.
              DisplacementBasis.nharm_per_type); a mismatch raises, since
              RSPt would stop with "harmonic mismatch".
    """
    if expected is not None:
        counts = [len(v) for v in per_type]
        if counts != list(expected):
            raise ValueError(
                f"deltatau has {counts} coefficients per type, symcof requires "
                f"{list(expected)}"
            )
    with open(fname, "wt") as f:
        for values in per_type:
            f.write(f" (i6)\n {len(values):5d}\n")
            if len(values) > 0:
                f.write(" (f18.0)\n")
                for v in values:
                    f.write(f" {fortran_float(v, 17)}\n")
