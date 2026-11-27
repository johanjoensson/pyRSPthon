"""
In-place edits of RSPt's `data`, `length_scale`, `strain_matrix` and `pot`
files used when moving atoms or changing the cell.
"""

import os

import numpy as np

from .fortran import fortran_float


def set_prnt_flag(n, value, fname="data"):
    """
    Set prnt(n) (1-based, n in 1..72) to value (bool) in line 2 of `data`
    (port of mod_data_flag). Only that character changes.
    """
    if not 1 <= n <= 72:
        raise ValueError(f"prnt flag index {n} out of range")
    with open(fname, "rt") as f:
        lines = f.read().split("\n")
    flags = lines[1]
    if len(flags) < n or set(flags.strip()) - {"t", "f"}:
        raise ValueError(f"{fname}: line 2 is not the prnt flag string")
    lines[1] = flags[: n - 1] + ("t" if value else "f") + flags[n:]
    with open(fname, "wt") as f:
        f.write("\n".join(lines))


def write_length_scale(value, fname="length_scale"):
    """Write the `length_scale` file (runsl.c); `stick dataForm` applies it."""
    with open(fname, "wt") as f:
        f.write(f" (f12.0)\n {fortran_float(value, 11)} length scale\n")


def write_strain_matrix(matrix, fname="strain_matrix"):
    """
    Write the 3x3 `strain_matrix` file (runstrs.c). RSPt maps the lattice
    vectors (columns of the basis) as a_new = S a_old (readin.F:520-527)
    when prnt(19) is set.
    """
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3):
        raise ValueError("strain matrix must be 3x3")
    with open(fname, "wt") as f:
        f.write(" (/ (3f18.0))\n Strain matrix\n")  # layout written by symt
        for row in m:
            f.write("".join(f"{fortran_float(v, 17):>18}" for v in row) + "\n")


def ensure_strain_include(fname="dataForm"):
    """
    Make sure the stick input `dataForm` includes the strain matrix right
    after the Bravais lattice block (the block starting with the line
    " R transpose"), as required when prnt(19) is set. Returns True when the
    file was changed.
    """
    with open(fname, "rt") as f:
        lines = f.read().split("\n")
    if any(line.strip() == '#include "strain_matrix"' for line in lines):
        return False
    for i, line in enumerate(lines):
        if line.strip() == "R transpose":
            lines.insert(i + 4, '#include "strain_matrix"')
            with open(fname, "wt") as f:
                f.write("\n".join(lines))
            return True
    raise ValueError(f"{fname}: cannot find the Bravais lattice block")


def reset_pot_iteration(fname="pot"):
    """
    Reset the iteration counter in the header of `pot` to 0 (port of
    modpot.c) so that a restarted SCF starts as a new run on the old
    density. No-op if the file is absent.
    """
    if not os.path.exists(fname):
        return
    with open(fname, "rt") as f:
        lines = f.read().split("\n")
    fields = lines[1].split() if len(lines) > 1 else []
    if len(fields) < 2:
        raise ValueError(f"{fname}: cannot read header")
    lines[0] = " (2i6)"
    lines[1] = f" {0:5d} {int(fields[1]):5d}"
    with open(fname, "wt") as f:
        f.write("\n".join(lines))


def fix_mt_radii(radii, sws=None, fnames=("data", "dataForm"), backup=True):
    """
    Make the muffin-tin radii absolute. Every type has an "n S dx coord"
    table of two rows: the muffin-tin radius (usually of coord 'v', scaled
    with the volume) and the Wigner-Seitz-type radius. Table k gets
    S = radii[k] (row 1) and sws[k] (row 2, default radii[k]) in Bohr, both
    with coord 'a', so they no longer follow the volume when the cell
    changes. Files are backed up once as <name>.orig. Files that do not
    exist are skipped. Returns the total number of rows changed.
    """
    if sws is None:
        sws = radii
    total = 0
    for fname in fnames:
        if not os.path.exists(fname):
            continue
        with open(fname, "rt") as f:
            lines = f.read().split("\n")
        changed = 0
        ntab = 0
        i = 0
        while i < len(lines):
            if lines[i].split()[:4] == ["n", "S", "dx", "coord"]:
                if ntab >= len(radii):
                    raise ValueError(f"{fname}: more radius tables than types")
                for k, r in enumerate((radii[ntab], sws[ntab])):
                    j = i + 1 + k
                    row = lines[j]
                    if len(row) < 36 or not row[6:18].strip():
                        raise ValueError(
                            f"{fname}: expected radius rows after line {i + 1}"
                        )
                    if row[35] != "a" or abs(float(row[6:18]) - r) > 1e-8:
                        lines[j] = row[:6] + f"{fortran_float(r, 12):>12}" + row[18:35] + "a" + row[36:]
                        changed += 1
                ntab += 1
                i += 2
            i += 1
        if ntab != len(radii):
            raise ValueError(f"{fname}: found {ntab} radius tables for {len(radii)} types")
        if backup and changed and not os.path.exists(fname + ".orig"):
            with open(fname, "rt") as src, open(fname + ".orig", "wt") as dst:
                dst.write(src.read())
        if changed:
            with open(fname, "wt") as f:
                f.write("\n".join(lines))
        total += changed
    return total
