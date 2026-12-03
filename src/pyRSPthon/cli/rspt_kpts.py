"""
Generate RSPt k-point files: meshes (spts, with tetra as cub writes it) and band paths (spts.band).

Non-interactive replacement for the cub and kpath tools. Meshes are reduced
ONLY with the symmetry operations RSPt knows (parsed from symcof); see
pyRSPthon.kpts.grid for why this matters.
"""

from argparse import ArgumentDefaultsHelpFormatter
import os
import sys

import numpy as np

from pyRSPthon import config
from pyRSPthon.cli import _app


def add_cell_arguments(parser):
    parser.add_argument(
        "--symt",
        type=str,
        default=None,
        help="Read the cell from this symt.inp (default: try sym/symt.inp, symt.inp)",
    )


def load_atoms(args):
    from pyRSPthon.ase import read_symt

    candidates = (
        [args.symt] if args.symt else ["sym/symt.inp", "symt.inp", "sym/symt.inp.bak"]
    )
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return read_symt(candidate)
    raise FileNotFoundError(
        "Could not find a symt.inp to read the structure from; pass --symt"
    )


def load_cell(args):
    return load_atoms(args).cell[:]


def _cub_inp(args):
    """(R, M) from bz/cub.inp next to symcof, or (None, None)."""
    from pyRSPthon.kpts.cub import read_cub_inp

    path = os.path.join(os.path.dirname(args.symcof) or ".", "bz", "cub.inp")
    if not os.path.exists(path):
        return None, None, path
    return (*read_cub_inp(path), path)


def _replace_together(pairs):
    """Move (tmp, target) pairs into place only after all were written."""
    for tmp, target in pairs:
        os.replace(tmp, target)


def grid_command(args):
    from pyRSPthon.kpts.spts import write_spts

    if (args.min_distance is None) == (args.nk is None):
        raise ValueError("grid: give exactly one of -n/--nk or --min-distance")
    atoms = load_atoms(args)
    reduce = not args.unreduced and os.path.exists(args.symcof)
    if args.time_reversal and reduce:
        from pyRSPthon.kpts.grid import check_time_reversal
        from pyRSPthon.read.symcof import read_symcof

        check_time_reversal(
            read_symcof(args.symcof).rotations,
            spinpol=atoms.info.get("spinpol", False),
            fullrel=atoms.info.get("fullrel", False),
        )
    tetra_path = os.path.join(os.path.dirname(args.output), "tetra")
    if args.min_distance is not None:
        from pyRSPthon.kpts.grid import get_kpts_min_distance

        kpoints, weights = get_kpts_min_distance(
            atoms,
            args.min_distance,
            symcof_path=args.symcof,
            time_reversal=args.time_reversal,
        )
        write_spts(args.output, kpoints, weights)
        print(
            f"Wrote {args.output}: {len(kpoints)} irreducible k-points "
            f"(kpLib grid, symcof-reduced), total weight {int(np.sum(weights))}; "
            "no tetrahedra for a kpLib grid (smearing only)"
        )
        if os.path.exists(tetra_path):
            print(f"warning: {tetra_path} belongs to an earlier grid and does not match "
                  f"the new {args.output}; remove it (pyrspthon scf refuses the pair "
                  "with the tetrahedron method)", file=sys.stderr)
        return

    from pyRSPthon.kpts.cub import cub_lattice, cub_mesh, write_tetra

    cell = atoms.cell[:]
    cub_R, cub_M, cub_path = _cub_inp(args)
    if cub_R is not None and not np.allclose(cub_R, cub_lattice(cell), atol=1e-8):
        cub_R = None  # another cell (e.g. strained): fold with this one
    if args.cub_map:
        if args.map is not None:
            raise ValueError("give --map or --cub-map, not both")
        if cub_M is None:
            raise ValueError(f"--cub-map: {cub_path} not found (run symt -all)")
        map_matrix = cub_M
    else:
        map_matrix = None if args.map is None else np.array(args.map, dtype=int).reshape(3, 3)
    if reduce:
        from pyRSPthon.read.symcof import read_symcof

        rotations = read_symcof(args.symcof).rotations
    else:
        if not args.unreduced:
            print(
                f"No {args.symcof} found: writing the FULL (unreduced) grid. "
                "This is always correct, just larger; run 'symt -all' first "
                "to enable reduction.",
                file=sys.stderr,
            )
        rotations = [np.eye(3)]
    mesh = cub_mesh(
        cell,
        rotations,
        args.nk,
        shift_num=args.shift,
        shift_den=args.shift_den,
        map_matrix=map_matrix,
        time_reversal=args.time_reversal and reduce,
        tetrahedra=args.tetra,
        cub_R=cub_R,
    )
    pairs = [(args.output + ".pyrspthon-tmp", args.output)]
    write_spts(pairs[0][0], mesh.kpoints, mesh.weights, grid=args.nk,
               shift_num=args.shift, shift_den=args.shift_den)
    if args.tetra:
        pairs.append((tetra_path + ".pyrspthon-tmp", tetra_path))
        write_tetra(pairs[1][0], mesh)
    _replace_together(pairs)
    what = "irreducible k-points" if reduce else "k-points (full grid, not reduced)"
    print(f"Wrote {args.output}: {len(mesh.kpoints)} {what}, total weight {mesh.total_weight}")
    if args.tetra:
        print(f"Wrote {tetra_path}: {len(mesh.tetrahedra)} tetrahedra, total weight "
              f"{mesh.total_tet_weight} (as cub; for the tetrahedron method, kmetho = 1)")
    elif os.path.exists(tetra_path):
        print(f"warning: {tetra_path} belongs to an earlier grid and does not match "
              f"the new {args.output}", file=sys.stderr)


def path_command(args):
    from pyRSPthon.kpts.path import write_band_path, spectrum_block

    cell = load_cell(args)
    labels, nks = write_band_path(
        args.output,
        cell,
        args.path,
        args.points_per_segment,
        zero_weight_point=args.zero_weight_point,
    )
    total = sum(nk + 1 for nk in nks) + 1
    print(f"Wrote {args.output}: {total} k-points along {'-'.join(labels)}")
    print("green.inp spectrum block:")
    print(spectrum_block(labels, nks))


def add_arguments(parser):
    sub = parser.add_subparsers(dest="command", required=True)

    grid = sub.add_parser("grid", help="Generate a k-point mesh (spts) and its tetrahedra (tetra)", formatter_class=ArgumentDefaultsHelpFormatter)
    add_cell_arguments(grid)
    grid.add_argument(
        "-n", "--nk", nargs=3, type=int, default=None, metavar=("N1", "N2", "N3"),
        help="Generate a standard Monkhorst-Pack grid with N1 x N2 x N3 k-points.",
    )
    grid.add_argument(
        "--min-distance",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Generate grid using kpLib ensuring this minimum periodic distance (Å) "
        "between k-points (scales inversely with real-space lattice). "
        "Warning: kpLib search can stall for highly skewed/large primitive cells; prefer -n if it hangs.",
    )
    grid.add_argument(
        "--shift",
        nargs=3,
        type=int,
        default=[0, 0, 0],
        metavar=("O1", "O2", "O3"),
        help="Shift numerators (offset = shift/shift-den per axis)",
    )
    grid.add_argument(
        "--shift-den",
        nargs=3,
        type=int,
        default=[1, 1, 1],
        metavar=("D1", "D2", "D3"),
        help="Shift denominators",
    )
    grid.add_argument(
        "--map",
        nargs=9,
        type=int,
        default=None,
        metavar="INT",
        help="Supercell map matrix (9 ints, row-major; cub.inp M). Default: identity",
    )
    grid.add_argument(
        "--cub-map",
        action="store_true",
        help="Use the supercell map M of bz/cub.inp (what symt suggests for cub); "
        "N1 N2 N3 then divide that supercell, as in cub",
    )
    grid.add_argument(
        "--no-tetra",
        dest="tetra",
        action="store_false",
        help="Do not write the tetra file (linear tetrahedra, numbered like spts, "
        "as cub writes them; needed for the tetrahedron method, kmetho = 1)",
    )
    grid.add_argument(
        "--symcof",
        type=str,
        default="symcof",
        metavar="FILE",
        help="Symmetry file used for reduction to the Irreducible Brillouin Zone (IBZ). "
        "Crucial for SCF integrations to have correct weights. "
        "Do not use external symmetries not present in symcof.",
    )
    grid.add_argument(
        "--time-reversal",
        action="store_true",
        help="Also reduce with time reversal (k ~ -k). Exact without spin-orbit coupling "
        "(including collinear magnets) and for non-magnetic fully relativistic runs; refused "
        "for spin-polarized fully relativistic runs without inversion, where E(k) and E(-k) "
        "differ.",
    )
    grid.add_argument(
        "--unreduced", action="store_true", help="Write the full grid, no reduction"
    )
    grid.add_argument("-o", "--output", type=str, default="spts")
    grid.set_defaults(func=grid_command)

    path = sub.add_parser("path", help="Generate a band path (spts.band)", formatter_class=ArgumentDefaultsHelpFormatter)
    add_cell_arguments(path)
    path.add_argument(
        "path",
        type=str,
        help='High-symmetry path, e.g. "GXWLG" or "G,X,W,L,G"',
    )
    path.add_argument(
        "-p",
        "--points-per-segment",
        type=int,
        default=20,
        help="Interior k-points per path segment (gp_nkp)",
    )
    path.add_argument(
        "--zero-weight-point",
        action="store_true",
        help="Append a zero-weight point (disables RSPt's TR consistency check)",
    )
    path.add_argument("-o", "--output", type=str, default="spts.band")
    path.set_defaults(func=path_command)


SECTION = "kpoints"


def config_table(cfg):
    return config.section(cfg, "kpoints")


def run(args):
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError) as err:
        _app.error(err)
        return 1
    return 0


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv))


if __name__ == "__main__":
    main()
