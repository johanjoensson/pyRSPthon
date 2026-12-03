"""
Checks of a calculation directory before RSPt starts, for setups RSPt
stops on (often with a terse message) or that would run on the wrong
input. Each check reads only small files.
"""

import os


def read_kmetho(data_path="data"):
    """
    The BZ integration method (kmetho) from the data file, or None when it
    cannot be found. The block is "(i6) / kmetho / (/ 2f12.0, i6) /
    W(Ry) dE/W . / values" (see setup.bz).
    """
    try:
        with open(data_path, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for i, line in enumerate(lines):
        if "W(Ry)" in line and "dE/W" in line and i >= 2:
            try:
                return int(lines[i - 2].split()[0])
            except (IndexError, ValueError):
                return None
    return None


def tetra_mismatch(spts_path, tetra_path):
    """
    Why tetra cannot belong to spts (a string), or None. Compares the grid
    and offset both files record (cub and pyrspthon write them) and checks
    that the tetrahedra only use k-points spts has.
    """
    from pyRSPthon.kpts.cub import read_tetra_header

    try:
        with open(spts_path) as f:
            lines = f.read().splitlines()
        fields = lines[3].split()
        nk = int(fields[0])
        trailer = [int(v) for v in fields[2:11]] if len(fields) >= 11 else None
        grid, num, den, _, kmax = read_tetra_header(tetra_path)
    except (OSError, IndexError, ValueError, StopIteration) as err:
        return f"could not compare them: {err}"
    if kmax > nk:
        return f"tetra uses k-point {kmax}, spts has {nk}"
    if trailer and grid is not None and trailer != [*grid, *num, *den]:
        return (f"spts is a {trailer[0]}x{trailer[1]}x{trailer[2]} grid, tetra "
                f"{grid[0]}x{grid[1]}x{grid[2]}, or their offsets differ")
    return None


def _nonempty(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def preflight(directory="."):
    """
    A list of problems (strings) that would stop RSPt or make it run on
    the wrong input; empty when none is found.
    """
    path = lambda name: os.path.join(directory, name)  # noqa: E731
    problems = []
    if not os.path.exists(path("data")):
        return []  # RSPt says so itself
    kmetho = read_kmetho(path("data"))
    if kmetho == 1 and not os.path.exists(path("tetra")):
        problems.append(
            "data selects the linear tetrahedron method (kmetho = 1) but there is no "
            "tetra file: RSPt stops with \"Cannot open file 'tetra'\". pyrspthon kpts "
            "grid -n N1 N2 N3 writes spts and tetra together (or switch to smearing: "
            "smearing = \"fermi\" in [structure])"
        )
    elif kmetho == 1 and os.path.exists(path("spts")):
        mismatch = tetra_mismatch(path("spts"), path("tetra"))
        if mismatch:
            problems.append(
                f"tetra does not belong to spts ({mismatch}): the tetrahedra would "
                "point at the wrong k-points. Write both again with pyrspthon kpts grid"
            )
    if os.path.exists(path("green.inp")) and kmetho not in (0, None):
        problems.append(
            f"green.inp is present (Green's function code) but data has kmetho = {kmetho}: "
            "RSPt stops ('DMFT requires kmetho = 0'). Use Fermi smearing (smearing = "
            "\"fermi\"), or move green.inp away for a plain DFT run"
        )
    if not os.path.exists(path("pot")) and not _nonempty(path("atomdens")):
        what = "is empty" if os.path.exists(path("atomdens")) else "is missing"
        problems.append(
            f"no pot and atomdens {what}: RSPt has no starting density. Build it with "
            "pyrspthon init --make-all, or (cd atom && make)"
        )
    return problems
