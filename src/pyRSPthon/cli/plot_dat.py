"""
Plot RSPt data files (dos, pdos, real-/imag-<dataset>).
"""

import sys

from pyRSPthon.cli import _app
from pyRSPthon.cli._common import (
    add_orbital_arguments,
    add_plot_arguments,
    plot_config_table,
)
from pyRSPthon.plot import palette
import matplotlib.pyplot as plt
from itertools import product


def plot_dos(dos, e_unit):
    _ = plt.figure()
    plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
    if dos.up is not None:
        gs = palette.grouped_styles([[r"$\uparrow$", r"$\downarrow$"]])
        plt.plot(dos.w, dos.up, label=r"$\uparrow$", **gs.styles[0][0])
        plt.plot(dos.w, dos.down, label=r"$\downarrow$", **gs.styles[0][1])
    plt.title("Density of states")
    plt.xlabel(rf"E - E$_F$ ({e_unit})")
    plt.ylabel(rf"DOS ($({e_unit}^{{-1}})$)")
    plt.legend()
    if dos.s is not None:
        _ = plt.figure()
        plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
        gs_s = palette.grouped_styles([[r"S$_x$", r"S$_y$", r"S$_z$"]])
        plt.plot(dos.w, dos.s[:, 0], label=r"S$_x$", **gs_s.styles[0][0])
        plt.plot(dos.w, dos.s[:, 1], label=r"S$_y$", **gs_s.styles[0][1])
        plt.plot(dos.w, dos.s[:, 2], label=r"S$_z$", **gs_s.styles[0][2])
        plt.title("Density of states")
        plt.xlabel(rf"E - E$_F$ ({e_unit})")
        plt.ylabel(rf"DOS ($({e_unit}^{{-1}})$)")
        plt.legend()
    if dos.l is not None:
        _ = plt.figure()
        plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
        gs_l = palette.grouped_styles([[r"L$_x$", r"L$_y$", r"L$_z$"]])
        plt.plot(dos.w, dos.l[:, 0], label=r"L$_x$", **gs_l.styles[0][0])
        plt.plot(dos.w, dos.l[:, 1], label=r"L$_y$", **gs_l.styles[0][1])
        plt.plot(dos.w, dos.l[:, 2], label=r"L$_z$", **gs_l.styles[0][2])
        plt.title("Density of states")
        plt.xlabel(rf"E - E$_F$ ({e_unit})")
        plt.ylabel(rf"DOS ($({e_unit}^{{-1}})$)")
        plt.legend()
    if dos.j is not None:
        _ = plt.figure()
        plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
        gs_j = palette.grouped_styles([[r"J$_x$", r"J$_y$", r"J$_z$"]])
        plt.plot(dos.w, dos.j[:, 0], label=r"J$_x$", **gs_j.styles[0][0])
        plt.plot(dos.w, dos.j[:, 1], label=r"J$_y$", **gs_j.styles[0][1])
        plt.plot(dos.w, dos.j[:, 2], label=r"J$_z$", **gs_j.styles[0][2])
        plt.title("Density of states")
        plt.xlabel(rf"E - E$_F$ ({e_unit})")
        plt.ylabel(rf"DOS ($({e_unit}^{{-1}})$)")
        plt.legend()


def plot_dat(clusters, dataset, dat_list, e_unit, args, valid_orbitals):
    import numpy as np
    import sys
    from pyRSPthon.orbitals import OrbitalSelectionError, parse_orbital_selection, select_orbitals

    multi = len(clusters) > 1

    # 1. Real part total/spin plot
    fig_re = plt.figure()
    ax_re = fig_re.add_subplot(111)
    ax_re.set_title(f"{dataset}")
    ax_re.set_xlabel(rf"E - E$_F$ ({e_unit})")
    ax_re.set_ylabel(f"Re{{{dataset}}}")

    total_groups = []
    for dat in dat_list:
        if dat.up is not None:
            total_groups.append([r"$\uparrow$", r"$\downarrow$"])
        else:
            total_groups.append([dataset if not multi else "Total"])

    gs_re = palette.grouped_styles(total_groups)

    for i, (dat, cluster) in enumerate(zip(dat_list, clusters)):
        if dat.up is not None:
            lbl_up = f"{cluster}: " + r"$\uparrow$" if gs_re.mode == "flat" else r"$\uparrow$"
            lbl_dn = f"{cluster}: " + r"$\downarrow$" if gs_re.mode == "flat" else r"$\downarrow$"
            ax_re.plot(dat.w, dat.up.real, label=lbl_up, **gs_re.styles[i][0])
            ax_re.plot(dat.w, dat.down.real, label=lbl_dn, **gs_re.styles[i][1])
        else:
            if multi:
                lbl = cluster if gs_re.mode == "flat" else dataset
            else:
                lbl = "Total" if gs_re.mode == "flat" else dataset
            ax_re.plot(dat.w, dat.sum.real, label=lbl, **gs_re.styles[i][0])

    palette.add_legends(
        ax_re,
        gs_re,
        cluster_names=clusters,
        member_title="Spin",
    )
    fig_re.subplots_adjust(right=0.75)

    # 2. Imag part total/spin plot
    fig_im = plt.figure()
    ax_im = fig_im.add_subplot(111)
    ax_im.set_title(f"{dataset}")
    ax_im.set_xlabel(rf"E - E$_F$ ({e_unit})")
    ax_im.set_ylabel(f"Im{{{dataset}}}")

    gs_im = palette.grouped_styles(total_groups)

    for i, (dat, cluster) in enumerate(zip(dat_list, clusters)):
        if dat.up is not None:
            lbl_up = f"{cluster}: " + r"$\uparrow$" if gs_im.mode == "flat" else r"$\uparrow$"
            lbl_dn = f"{cluster}: " + r"$\downarrow$" if gs_im.mode == "flat" else r"$\downarrow$"
            ax_im.plot(dat.w, dat.up.imag, label=lbl_up, **gs_im.styles[i][0])
            ax_im.plot(dat.w, dat.down.imag, label=lbl_dn, **gs_im.styles[i][1])
        else:
            if multi:
                lbl = cluster if gs_im.mode == "flat" else dataset
            else:
                lbl = "Total" if gs_im.mode == "flat" else dataset
            ax_im.plot(dat.w, dat.sum.imag, label=lbl, **gs_im.styles[i][0])

    palette.add_legends(
        ax_im,
        gs_im,
        cluster_names=clusters,
        member_title="Spin",
    )
    fig_im.subplots_adjust(right=0.75)

    # 3. 2D diagonal orbital plots
    orbitals_dat_2d = []
    orbitals_dat_3d = []

    for i, (d, c, o) in enumerate(zip(dat_list, clusters, valid_orbitals)):
        if d.orbitals is not None:
            if d.orbitals.ndim == 2:
                orbitals_dat_2d.append((d, c, o, i))
            else:
                orbitals_dat_3d.append((d, c, o, i))

    if orbitals_dat_2d:
        resolved_2d = []
        for dat, cluster, orb_sel, cluster_idx in orbitals_dat_2d:
            norb = dat.orbitals.shape[1]
            try:
                sel_data, sel_labels = select_orbitals(
                    dat.orbitals, [str(k) for k in range(norb)], orb_sel, args.orbital_labels
                )
            except OrbitalSelectionError as e:
                print(
                    f"Warning: --orbitals selection invalid for {cluster} (norb={norb}): {e}. Skipping.",
                    file=sys.stderr,
                )
                continue
            resolved_2d.append((dat, cluster, sel_data, sel_labels))

        if resolved_2d:
            groups_2d = [sel_labels for _, _, _, sel_labels in resolved_2d]
            clusters_2d = [cluster for _, cluster, _, _ in resolved_2d]
            gs_2d = palette.grouped_styles(groups_2d)

            for part_name, part_func in (("Re", np.real), ("Im", np.imag)):
                fig_part = plt.figure()
                ax_part = fig_part.add_subplot(111)

                for i, (dat, cluster, sel_data, sel_labels) in enumerate(resolved_2d):
                    for j, lab in enumerate(sel_labels):
                        lbl = f"{cluster}: {lab}" if gs_2d.mode == "flat" else lab
                        ax_part.plot(
                            dat.w,
                            part_func(sel_data[:, j]),
                            label=lbl,
                            **gs_2d.styles[i][j],
                        )

                ax_part.set_title(f"Orbital projected {dataset} (2D Diagonal)")
                ax_part.set_xlabel(rf"E - E$_F$ ({e_unit})")
                ax_part.set_ylabel(f"{part_name}{{{dataset}}}")
                palette.add_legends(
                    ax_part,
                    gs_2d,
                    cluster_names=clusters_2d,
                    member_title="Orbital",
                )
                fig_part.subplots_adjust(right=0.75)

    # 4. 3D matrix blocks
    if orbitals_dat_3d:
        from collections import defaultdict
        from types import SimpleNamespace

        grouped_by_blocks = defaultdict(list)

        # Apply transformation if --orbitals is provided
        transformed_dats = []
        for dat, cluster, orb_sel, cluster_idx in orbitals_dat_3d:
            selection_signature = None
            if orb_sel is not None:
                norb = dat.orbitals.shape[1]
                try:
                    selection = parse_orbital_selection(orb_sel, norb)
                    selection_signature = tuple(tuple(g) for g in selection)

                    # Create transformation matrix T
                    n_new = len(selection)
                    T = np.zeros((n_new, norb), dtype=float)
                    for i_new, group in enumerate(selection):
                        for idx in group:
                            T[i_new, idx] = 1.0

                    # Apply transformation G_new = T @ G @ T.T
                    new_orbitals = np.einsum("ai, wij, bj -> wab", T, dat.orbitals, T)
                    # Create a single block for the new orbitals
                    new_blocks = [list(range(n_new))]
                    new_auto_labels = ["+".join(str(idx) for idx in group) for group in selection]

                except OrbitalSelectionError as e:
                    print(
                        f"Warning: --orbitals selection invalid for {cluster} (norb={norb}): {e}. Skipping.",
                        file=sys.stderr,
                    )
                    continue
            else:
                new_orbitals = dat.orbitals
                new_blocks = dat.blocks
                new_auto_labels = [str(k) for k in range(dat.orbitals.shape[1])]

            dat_plot = SimpleNamespace(
                w=dat.w, orbitals=new_orbitals, blocks=new_blocks, auto_labels=new_auto_labels
            )
            transformed_dats.append((dat_plot, cluster, cluster_idx, selection_signature))

        labels = getattr(args, "orbital_labels", None)

        for dat, cluster, cluster_idx, sig in transformed_dats:
            block_repr = tuple(tuple(b) for b in dat.blocks)
            grouped_by_blocks[(block_repr, sig)].append((dat, cluster, cluster_idx))

        for (block_repr, sig), group_dats in grouped_by_blocks.items():
            max_blocks = len(block_repr)
            for block_idx in range(max_blocks):
                n_max = len(block_repr[block_idx])
                if n_max == 0:
                    continue

                fig_re, ax_re = plt.subplots(
                    nrows=n_max, ncols=n_max, squeeze=False, sharex="all", sharey="all"
                )
                fig_im, ax_im = plt.subplots(
                    nrows=n_max, ncols=n_max, squeeze=False, sharex="all", sharey="all"
                )

                if len(group_dats) > 1:
                    fig_re.subplots_adjust(right=0.75)
                    fig_im.subplots_adjust(right=0.75)

                for loop_idx, (dat, cluster, cluster_idx) in enumerate(group_dats):
                    block = dat.blocks[block_idx]
                    st = palette.line_style(loop_idx)

                    if labels and loop_idx == 0 and len(labels) != len(dat.auto_labels):
                        print(
                            f"Warning: --orbital-labels length ({len(labels)}) does not match number of plotted orbitals ({len(dat.auto_labels)}). Falling back to default labels for missing ones.",
                            file=sys.stderr,
                        )

                    for (i, orb_i), (j, orb_j) in product(enumerate(block), repeat=2):
                        lbl = f"{cluster}" if i == 0 and j == 0 else "_nolegend_"
                        ax_re[i, j].plot(
                            dat.w, dat.orbitals[:, orb_i, orb_j].real, label=lbl, **st
                        )
                        ax_im[i, j].plot(
                            dat.w, dat.orbitals[:, orb_i, orb_j].imag, label=lbl, **st
                        )

                        if loop_idx == 0:
                            label_i = (
                                labels[orb_i]
                                if labels and orb_i < len(labels)
                                else dat.auto_labels[orb_i]
                            )
                            label_j = (
                                labels[orb_j]
                                if labels and orb_j < len(labels)
                                else dat.auto_labels[orb_j]
                            )

                            if i == 0:  # Top row -> Column titles
                                ax_re[i, j].set_title(label_j)
                                ax_im[i, j].set_title(label_j)
                            if j == 0:  # Leftmost column -> Row labels
                                ax_re[i, j].set_ylabel(label_i)
                                ax_im[i, j].set_ylabel(label_i)

                fig_re.suptitle(f"Orbital projected {dataset} (Re) - Block {block_idx}")
                fig_re.supxlabel(rf"E - E$_F$ ({e_unit})")
                if len(group_dats) > 1:
                    fig_re.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

                fig_im.suptitle(f"Orbital projected {dataset} (Im) - Block {block_idx}")
                fig_im.supxlabel(rf"E - E$_F$ ({e_unit})")
                if len(group_dats) > 1:
                    fig_im.legend(bbox_to_anchor=(1.05, 1), loc="upper left")


def run(args):
    from pyRSPthon.cli._common import (
        finish_plots,
        resolve_energy_unit,
        apply_unit_conversion,
        prepare_plot_data,
    )

    e_unit, conversion_factor = resolve_energy_unit(args.directory, getattr(args, "eV", False))

    if args.data.lower() == "dos":
        # dos doesn't have clusters, but we use the helper to load it
        from pyRSPthon.read import read as read_dat

        dat = read_dat(f"{args.directory}/dos.dat")
        dat = apply_unit_conversion(dat, conversion_factor, is_dos=True, data_type="dos")
        plot_dos(dat, e_unit)
    elif args.data.lower() == "pdos":
        from pyRSPthon.cli import plot_pdos

        plot_pdos.run(args)
        return
    else:
        dat_list, valid_clusters, valid_orbitals = prepare_plot_data(
            args.cluster, args.directory, getattr(args, "orbitals", None), data_type=args.data
        )
        dat_list = [
            apply_unit_conversion(d, conversion_factor, is_dos=False, data_type=args.data)
            for d in dat_list
        ]

        if dat_list:
            plot_dat(valid_clusters, args.data, dat_list, e_unit, args, valid_orbitals)

    finish_plots(args)


def add_arguments(parser):
    add_plot_arguments(parser, cluster=True, multiple_clusters=True)
    parser.add_argument("data", type=str, help="Dataset to plot (dos, pdos, hyb, ...)")
    parser.add_argument("--eV", action="store_true", help="Unit of energy is eV.")
    add_orbital_arguments(parser, multiple=True)


SECTION = "plot"


def config_table(cfg):
    return plot_config_table("dat")(cfg)


# The framework applies the plot style and error handling around run().
PLOT = True


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv, prog="plot_dat"))


if __name__ == "__main__":
    main()
