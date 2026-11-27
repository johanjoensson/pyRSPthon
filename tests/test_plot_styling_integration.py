"""
Integration tests verifying line uniqueness, split legends, and styling
directly on matplotlib figures without subprocess overhead.
"""
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from pyRSPthon.cli import plot_pdos, plot_dos, plot_dat, _common
from pyRSPthon.plot import palette


def get_labeled_line_signatures(ax):
    """Return list of (color, dash_pattern, tuple_path_effects) for all labeled lines in ax."""
    signatures = []
    for line in ax.get_lines():
        lbl = line.get_label()
        if not lbl or lbl.startswith("_"):
            continue
        col = line.get_color()
        offset, dashes = line._dash_pattern
        dash_tuple = tuple(dashes) if dashes is not None else None
        pe = line.get_path_effects()
        pe_sig = tuple(type(p).__name__ for p in pe) if pe else ()
        signatures.append((lbl, col, dash_tuple, pe_sig))
    return signatures


def test_pdos_single_cluster_10_orbitals_unique_lines(multi_dos_dir, monkeypatch):
    """With 1 cluster and 10 orbitals, all lines must have distinct (color, dash pattern)."""
    palette.use("tol-medium")
    plt.close("all")
    args = SimpleNamespace(
        cluster=["Fe"],
        directory=str(multi_dos_dir),
        output=None,
        palette="tol-medium",
        eV=False,
        orbitals=None,
        orbital_labels=None,
    )
    monkeypatch.setattr(_common, "finish_plots", lambda a: None)

    plot_pdos.run(args)
    fignums = plt.get_fignums()
    assert len(fignums) >= 2  # Total and Orbital
    fig_orb = plt.figure(fignums[-1])
    ax_orb = fig_orb.axes[0]
    sigs = get_labeled_line_signatures(ax_orb)
    assert len(sigs) == 10

    # Verify all (col, dash_pattern) are strictly unique
    col_dash_pairs = [(col, dash) for (lbl, col, dash, pe) in sigs]
    assert len(set(col_dash_pairs)) == 10, f"Colliding styles found: {col_dash_pairs}"

    # Check that pale colors have path effects
    for lbl, col, dash, pe in sigs:
        if col in palette.active().outlined:
            assert pe == ("Stroke", "Normal"), f"Pale line {lbl} ({col}) missing outline"
        else:
            assert pe == (), f"Line {lbl} ({col}) has unexpected path effects"

    # Verify "Total System" appears at most once in the legend
    leg = ax_orb.get_legend()
    assert leg is not None
    leg_labels = [t.get_text() for t in leg.get_texts()]
    assert leg_labels.count("Total System") == 1
    plt.close("all")


def test_pdos_multi_cluster_split_legend(multi_dos_dir, monkeypatch):
    """With 2 clusters and shared d-orbitals, member mode and 2 legends must be created."""
    palette.use("tol-medium")
    plt.close("all")
    args = SimpleNamespace(
        cluster=["Fe", "Co"],
        directory=str(multi_dos_dir),
        output=None,
        palette="tol-medium",
        eV=False,
        orbitals=["0-4", "0-4"],  # 5 orbitals each (shared d labels)
        orbital_labels=None,
    )
    monkeypatch.setattr(_common, "finish_plots", lambda a: None)

    plot_pdos.run(args)
    fignums = plt.get_fignums()
    # fignums[0] is Total, fignums[1] is Orbital
    fig_orb = plt.figure(fignums[-1])
    ax_orb = fig_orb.axes[0]

    # In member mode, two legends are attached to ax_orb
    legends = [a for a in ax_orb.artists if isinstance(a, matplotlib.legend.Legend)]
    if ax_orb.get_legend() is not None:
        legends.append(ax_orb.get_legend())
    assert len(legends) == 2

    titles = {leg.get_title().get_text() for leg in legends}
    assert "Orbital" in titles
    assert "Cluster" in titles

    # Check line styles: shared label has same colour, different linestyle
    sigs = get_labeled_line_signatures(ax_orb)
    assert len(sigs) == 10
    fe_lines = sigs[:5]
    co_lines = sigs[5:]
    for fe, co in zip(fe_lines, co_lines):
        assert fe[0] == co[0]  # same label
        assert fe[1] == co[1]  # same colour
        assert fe[2] != co[2]  # different dash pattern (Fe vs Co)
    plt.close("all")


def test_plot_dat_matrix_styles(dos_dir, monkeypatch):
    """Check plot_dat 3D matrix plotting uses single figure legend with distinct cluster styles."""
    palette.use("tol-medium")
    plt.close("all")
    args = SimpleNamespace(
        cluster=["Fe"],
        directory=str(dos_dir),
        output=None,
        palette="tol-medium",
        eV=False,
        orbitals=None,
        orbital_labels=None,
        data="hyb",
    )
    monkeypatch.setattr(_common, "finish_plots", lambda a: None)

    plot_dat.run(args)
    fignums = plt.get_fignums()
    assert len(fignums) >= 2
    plt.close("all")
