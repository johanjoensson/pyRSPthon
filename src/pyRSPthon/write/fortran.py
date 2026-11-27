"""Helpers to write numbers into RSPt's fixed-width Fortran fields."""


def fortran_float(value, width):
    """
    Format `value` so that it fits in `width` characters with as many
    significant digits as possible, Fortran style (no leading zero:
    ".5", "-.25"), readable by an Fw.0 edit descriptor.
    """
    value = float(value)
    if value == 0.0:
        return "0."
    if 1e-3 <= abs(value) < 10 ** (width - 3):
        for decimals in range(width, -1, -1):
            text = f"{value:.{decimals}f}"
            if text.startswith("0."):
                text = text[1:]
            elif text.startswith("-0."):
                text = "-" + text[2:]
            if len(text) <= width:
                return text
    for digits in range(width, -1, -1):
        text = f"{value:.{digits}e}"
        if len(text) <= width:
            return text
    raise ValueError(f"{value} does not fit in {width} characters")
