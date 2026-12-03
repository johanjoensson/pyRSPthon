"""
Plot pdos-<cluster>.dat file(s).
"""

import sys
import matplotlib.pyplot as plt

from pyRSPthon.cli._common import (
    add_orbital_arguments,
    add_plot_arguments,
    plot_config_table,
    finish_plots,
    resolve_energy_unit,
    apply_unit_conversion,
    prepare_plot_data,
    extract_true_total_dos,
)
from pyRSPthon.orbitals import (
    OrbitalSelectionError,
    find_cluster_shells,
    select_orbitals,
    shell_labels,
)
from pyRSPthon.cli import _app
from pyRSPthon.plot import palette


def run(args):
    multi = len(args.cluster) > 1

    e_unit, conversion_factor = resolve_energy_unit(args.directory, getattr(args, "eV", False))

    dos_list, valid_clusters, valid_orbitals = prepare_plot_data(
        args.cluster, args.directory, getattr(args, "orbitals", None), data_type="pdos"
    )

    if not dos_list:
        return

    dos_list = [
        apply_unit_conversion(d, conversion_factor, is_dos=True, data_type="pdos")
        for d in dos_list
    ]

    true_total_dos = extract_true_total_dos(args.directory, conversion_factor)

    # 1. Total projected density of states (spin up / spin down or sum)
    fig_total = plt.figure()
    ax_total = fig_total.add_subplot(111)

    extra_handles_total = []
    if true_total_dos is not None:
        poly = ax_total.fill_between(
            true_total_dos.w, true_total_dos.sum, alpha=0.2, color="tab:gray", label="Total System"
        )
        extra_handles_total.append(poly)

    ax_total.set_title("Projected density of states")
    ax_total.set_xlabel(rf"E - E$_F$ ({e_unit})")
    ax_total.set_ylabel(rf"pDOS ({e_unit}$^{{-1}}$)")

    total_groups = []
    for dos in dos_list:
        if dos.up is not None:
            total_groups.append([r"$\uparrow$", r"$\downarrow$"])
        else:
            total_groups.append(["Total" if not multi else "pDOS"])

    gs_total = palette.grouped_styles(total_groups)

    for i, (dos, cluster) in enumerate(zip(dos_list, valid_clusters)):
        if dos.up is not None:
            lbl_up = f"{cluster}: " + r"$\uparrow$" if gs_total.mode == "flat" else r"$\uparrow$"
            lbl_dn = f"{cluster}: " + r"$\downarrow$" if gs_total.mode == "flat" else r"$\downarrow$"
            ax_total.plot(dos.w, dos.up, label=lbl_up, **gs_total.styles[i][0])
            ax_total.plot(dos.w, dos.down, label=lbl_dn, **gs_total.styles[i][1])
        else:
            if multi or gs_total.mode != "flat":
                lbl = cluster if gs_total.mode == "flat" else "pDOS"
                ax_total.plot(dos.w, dos.sum, label=lbl, **gs_total.styles[i][0])

    palette.add_legends(
        ax_total,
        gs_total,
        cluster_names=valid_clusters,
        member_title="Spin",
        extra_handles=extra_handles_total,
    )
    fig_total.subplots_adjust(right=0.75)

    # 2. S, L, J projections
    figs_slj = {}
    for attr, name in [("s", "S"), ("l", "L"), ("j", "J")]:
        matching = [
            (dos, cluster)
            for dos, cluster in zip(dos_list, valid_clusters)
            if getattr(dos, attr) is not None
        ]
        if not matching:
            continue

        fig = plt.figure()
        ax = fig.add_subplot(111)
        extra_handles_slj = []
        if true_total_dos is not None:
            poly = ax.fill_between(
                true_total_dos.w, true_total_dos.sum, alpha=0.2, color="tab:gray", label="Total System"
            )
            extra_handles_slj.append(poly)

        ax.set_title("Projected density of states")
        ax.set_xlabel(rf"E - E$_F$ ({e_unit})")
        ax.set_ylabel(rf"pDOS ({e_unit}$^{{-1}}$)")
        figs_slj[name] = (fig, ax)

        slj_groups = [[rf"{name}$_{sub}$" for sub in "xyz"] for _ in matching]
        gs_slj = palette.grouped_styles(slj_groups)
        slj_clusters = [cluster for _, cluster in matching]

        for i, (dos, cluster) in enumerate(matching):
            data = getattr(dos, attr)
            for j, sub in enumerate("xyz"):
                lbl = (
                    rf"{cluster}: {name}$_{sub}$"
                    if gs_slj.mode == "flat"
                    else rf"{name}$_{sub}$"
                )
                ax.plot(
                    dos.w,
                    data[:, j],
                    label=lbl,
                    **gs_slj.styles[i][j],
                )

        palette.add_legends(
            ax,
            gs_slj,
            cluster_names=slj_clusters,
            member_title="Component",
            extra_handles=extra_handles_slj,
        )
        fig.subplots_adjust(right=0.75)

    # 3. Orbital projected DOS
    orbitals_dos = [
        (d, c, o, i)
        for i, (d, c, o) in enumerate(zip(dos_list, valid_clusters, valid_orbitals))
        if d.orbitals is not None
    ]
    if orbitals_dos:
        resolved_orbital_data = []
        for dos, cluster, orb_sel, cluster_idx in orbitals_dos:
            norb = dos.orbitals.shape[1]
            labels = [f"Orbital {idx}" for idx in range(norb)]
            shells, cfflag = find_cluster_shells(cluster, args.directory)
            if shells:
                spin_guess = dos.up is not None
                for spin_split in (spin_guess, not spin_guess):
                    candidate = shell_labels(shells, norb, spin_split=spin_split, cfflag=cfflag)
                    if len(candidate) == norb:
                        labels = candidate
                        break
            try:
                sel_data, sel_labels = select_orbitals(
                    dos.orbitals, labels, orb_sel, args.orbital_labels
                )
            except OrbitalSelectionError as e:
                print(
                    f"Warning: --orbitals selection invalid for {cluster} (norb={norb}): {e}. Skipping.",
                    file=sys.stderr,
                )
                continue
            resolved_orbital_data.append((dos, cluster, sel_data, sel_labels))

        if resolved_orbital_data:
            fig_orb = plt.figure()
            ax_orb = fig_orb.add_subplot(111)
            extra_handles_orb = []
            if true_total_dos is not None:
                poly = ax_orb.fill_between(
                    true_total_dos.w, true_total_dos.sum, alpha=0.2, color="tab:gray", label="Total System"
                )
                extra_handles_orb.append(poly)

            ax_orb.set_title("Orbital projected density of states")
            ax_orb.set_xlabel(rf"E - E$_F$ ({e_unit})")
            ax_orb.set_ylabel(rf"pDOS ({e_unit}$^{{-1}}$)")

            orb_groups = [sel_labels for _, _, _, sel_labels in resolved_orbital_data]
            gs_orb = palette.grouped_styles(orb_groups)
            orb_clusters = [cluster for _, cluster, _, _ in resolved_orbital_data]

            for i, (dos, cluster, sel_data, sel_labels) in enumerate(resolved_orbital_data):
                for j, lab in enumerate(sel_labels):
                    lbl = f"{cluster}: {lab}" if gs_orb.mode == "flat" else lab
                    ax_orb.plot(
                        dos.w,
                        sel_data[:, j],
                        label=lbl,
                        **gs_orb.styles[i][j],
                    )

            palette.add_legends(
                ax_orb,
                gs_orb,
                cluster_names=orb_clusters,
                member_title="Orbital",
                extra_handles=extra_handles_orb,
            )
            fig_orb.subplots_adjust(right=0.75)

    finish_plots(args)


def add_arguments(parser):
    add_plot_arguments(parser, cluster=True, multiple_clusters=True)
    add_orbital_arguments(parser, multiple=True)


SECTION = "plot"


def config_table(cfg):
    return plot_config_table("pdos")(cfg)


# The framework applies the plot style and error handling around run().
PLOT = True


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv, prog="plot_pdos"))


if __name__ == "__main__":
    main()
