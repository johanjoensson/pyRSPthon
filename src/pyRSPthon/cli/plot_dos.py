from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from pyRSPthon.cli._common import add_plot_arguments, cli_main, finish_plots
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


def main():
    parser = ArgumentParser(
        description="Generate a Density of States (DOS) plot from RSPt output (dos.dat).\n\n"
                    "Physics Conventions:\n"
                    "- Energy reference: E - E_F = 0 (Fermi energy is shifted to 0).\n"
                    "- Spin: Up (solid) is positive, Down (dashed) is plotted on the same positive scale.\n"
                    "- Smearing: Uses the numerical smearing already applied by RSPt in dos.dat.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    add_plot_arguments(parser)
    cli_main(parser, run)


if __name__ == "__main__":
    main()
