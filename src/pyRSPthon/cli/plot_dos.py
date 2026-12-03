"""
Generate a Density of States (DOS) plot from RSPt output (dos.dat).

Physics Conventions:
- Energy reference: E - E_F = 0 (Fermi energy is shifted to 0).
- Spin: Up (solid) is positive, Down (dashed) is plotted on the same positive scale.
- Smearing: Uses the numerical smearing already applied by RSPt in dos.dat.
"""

import sys

from pyRSPthon.cli import _app
from pyRSPthon.cli._common import add_plot_arguments, finish_plots, plot_config_table
from pyRSPthon.plot import palette
from pyRSPthon.read import extract_dos


def run(args):
    import matplotlib.pyplot as plt

    dos = extract_dos(prefix=args.directory)
    _ = plt.figure()
    plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
    if dos.up is not None:
        gs = palette.grouped_styles([[r"$\uparrow$", r"$\downarrow$"]])
        plt.plot(dos.w, dos.up, label=r"$\uparrow$", **gs.styles[0][0])
        plt.plot(dos.w, dos.down, label=r"$\downarrow$", **gs.styles[0][1])
    plt.title("Density of states")
    plt.xlabel(r"E - E$_F$")
    plt.ylabel(r"DOS")
    plt.legend()
    for name, data in (("S", dos.s), ("L", dos.l), ("J", dos.j)):
        if data is None:
            continue
        _ = plt.figure()
        plt.fill_between(dos.w, dos.sum, alpha=0.2, color="tab:gray", label="Total")
        st = palette.line_style(0)
        plt.plot(dos.w, data[:, 2], label=rf"{name}$_z$", **st)
        plt.title("Density of states")
        plt.xlabel(r"E - E$_F$")
        plt.ylabel(r"DOS")
        plt.legend()
    finish_plots(args)


def add_arguments(parser):
    add_plot_arguments(parser)


SECTION = "plot"


def config_table(cfg):
    return plot_config_table("dos")(cfg)


# The framework applies the plot style and error handling around run().
PLOT = True


def main(argv=None):
    sys.exit(_app.main(sys.modules[__name__], argv, prog="plot_dos"))


if __name__ == "__main__":
    main()
