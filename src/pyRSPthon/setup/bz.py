"""
Brillouin-zone integration method of an RSPt calculation:
dta/brillouin_zone_integration, stuck into dataForm and data by `make data`.

As RSPt reads it (readin.F):

     (i6)
         0                      kmetho
     (/ 2f12.0, i6)
           W(Ry)        dE/W     .
          0.0025         64.     0   smwde, smwrec, nsmw

kmetho 0: k-points with Fermi smearing, smwde = kT (Ry)
kmetho 1: linear tetrahedron method (needs a `tetra` file, from cub)
kmetho 2: Gaussian smearing, smwde = width (Ry); nsmw > 0 makes it
          Methfessel-Paxton of that order
smwrec is the cutoff in units of smwde (RSPt raises it to 24 for green.inp).
"""

import math
import os
import re

from pyRSPthon.write.fortran import fortran_float

FILENAME = "brillouin_zone_integration"

# method name -> kmetho
METHODS = {"fermi": 0, "tetrahedron": 1, "gaussian": 2, "methfessel-paxton": 2}
DEFAULT_CUTOFF = 64.0
DEFAULT_WIDTH = 0.0025  # Ry: kT ~ 395 K, the RSPt tutorial value

_K_PER_RY = 157887.512  # Ry / k_B in kelvin
_UNITS = {"ry": 1.0, "mry": 1e-3, "ev": 1 / 13.605693122994, "mev": 1e-3 / 13.605693122994,
          "k": 1 / _K_PER_RY}


def parse_width(value):
    """
    A smearing width in Ry from a number (Ry) or a string with a unit:
    "0.0025", "2.5mRy", "0.034 eV", "400K" (kT for that temperature).
    """
    if isinstance(value, (int, float)):
        width = float(value)
    else:
        m = re.fullmatch(
            r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*", str(value)
        )
        if not m:
            raise ValueError(f"smearing width {value!r}: expected a number with an "
                             "optional unit (Ry, mRy, eV, meV, K)")
        try:
            number = float(m.group(1))
        except ValueError:
            raise ValueError(f"smearing width {value!r} is not a number") from None
        unit = m.group(2).lower() or "ry"
        if unit not in _UNITS:
            raise ValueError(f"smearing width {value!r}: unknown unit {m.group(2)!r} "
                             "(Ry, mRy, eV, meV, K)")
        width = number * _UNITS[unit]
    if not (width > 0 and math.isfinite(width)):
        raise ValueError(f"smearing width {value!r} must be positive")
    return width


def width_type(value):
    """argparse type for a smearing width (see parse_width)."""
    import argparse

    try:
        return parse_width(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def read_bz_integration(path):
    """(kmetho, width_Ry, cutoff, mp_order) from a brillouin_zone_integration file."""
    with open(path) as f:
        lines = f.read().splitlines()
    try:
        kmetho = int(lines[1].split()[0])
        fields = lines[4].split()
        return kmetho, float(fields[0]), float(fields[1]), int(fields[2]) if len(fields) > 2 else 0
    except (IndexError, ValueError):
        raise ValueError(f"{path}: not an RSPt brillouin_zone_integration block") from None


def write_bz_integration(path, method, width=None, mp_order=None, cutoff=None):
    """
    Write a brillouin_zone_integration block. method is a key of METHODS;
    width is in Ry, or a string parse_width takes. A width not given is
    kept from an existing smearing block at `path`, never from a tetrahedron
    block (symt writes 0.025-0.035 Ry there, far too wide for a kT), and is
    DEFAULT_WIDTH otherwise; the
    cutoff (in widths) is DEFAULT_CUTOFF unless given.
    Returns (kmetho, width, cutoff, nsmw) as written.
    """
    if method not in METHODS:
        raise ValueError(f"unknown BZ integration method {method!r}; "
                         f"choose from {', '.join(METHODS)}")
    old = None
    if os.path.exists(path):
        try:
            old = read_bz_integration(path)
        except ValueError:
            old = None
    kmetho = METHODS[method]
    if width is not None:
        width = parse_width(width)
    elif old is not None and old[0] != 1 and old[1] > 0:
        width = old[1]
    else:
        width = DEFAULT_WIDTH
    if cutoff is None:
        # not kept from the file: symt writes 4 with its tetrahedron default
        # (and keeps an existing dta/ file), which would cut a Fermi
        # function at 4 kT
        cutoff = DEFAULT_CUTOFF
    if method == "methfessel-paxton":
        nsmw = 1 if mp_order is None else int(mp_order)
        if nsmw < 1:
            raise ValueError("methfessel-paxton needs an order >= 1 (0 is gaussian)")
    elif mp_order:
        raise ValueError(f"an order (mp_order) only applies to methfessel-paxton, not {method}")
    else:
        nsmw = 0
    text = (
        " (i6)\n"
        f"{kmetho:6d}\n"
        " (/ 2f12.0, i6)\n"
        "       W(Ry)        dE/W     .\n"
        f"{fortran_float(width, 11):>12s}{fortran_float(cutoff, 11):>12s}{nsmw:6d}\n"
    )
    with open(path, "w") as f:
        f.write(text)
    return kmetho, width, cutoff, nsmw


def describe(kmetho, width, nsmw):
    if kmetho == 1:
        return "linear tetrahedron method (spts + tetra: pyrspthon kpts grid)"
    if kmetho == 0:
        return f"Fermi smearing, kT = {width:g} Ry ({width * _K_PER_RY:.0f} K)"
    if nsmw:
        return f"Methfessel-Paxton smearing of order {nsmw}, width {width:g} Ry"
    return f"Gaussian smearing, width {width:g} Ry"
