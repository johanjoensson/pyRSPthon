"""
Column layout of Fortran format strings as used in RSPt's data file, e.g.
"(/ i6, 3x, 3i1, i6, 2f6.0, f12.0 /)".

records(fmt) splits a format into its records (separated by '/') and gives
the character span of every field in each, so values can be read from and
written to fixed columns exactly where RSPt expects them.
"""

import re
from dataclasses import dataclass

_TOKEN = re.compile(
    r"\s*(?:(?P<slash>/)|(?P<comma>,)|(?P<open>(?P<rep>\d*)\()|(?P<close>\))"
    r"|(?P<item>(?P<count>\d*)(?P<code>[a-zA-Z])(?P<w>\d*)(?:\.(?P<d>\d+))?))"
)


@dataclass(frozen=True)
class Field:
    kind: str  # 'i', 'f', 'l', 'a', 'e', 'g', 'd'
    start: int
    end: int


def _tokenize(fmt):
    pos = 0
    text = fmt.strip()
    out = []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse Fortran format {fmt!r} at {text[pos:]!r}")
        pos = m.end()
        if m.group("slash"):
            out.append(("/",))
        elif m.group("open"):
            out.append(("(", int(m.group("rep") or 1)))
        elif m.group("close"):
            out.append((")",))
        elif m.group("item"):
            code = m.group("code").lower()
            count = int(m.group("count") or 1)
            width = int(m.group("w") or 0)
            if code == "x":
                # nX: the count is the width
                out.append(("x", int(m.group("count") or 1)))
            else:
                out.append(("f", code, width, count))
    return out


def _expand(tokens, i=0):
    """
    Expand groups (once per repeat) into a flat list of ('x', w),
    ('f', code, w) and ('/',). Returns (items, index after the group).
    """
    items = []
    while i < len(tokens):
        tok = tokens[i]
        if tok[0] == "(":
            inner, i = _expand(tokens, i + 1)
            items.extend(inner * tok[1])
            continue
        if tok[0] == ")":
            return items, i + 1
        if tok[0] == "f":
            items.extend([("f", tok[1], tok[2])] * tok[3])
        else:
            items.append(tok)
        i += 1
    return items, i


def records(fmt):
    """
    The fields of every record of a format, as a list (one entry per
    record) of lists of Field. Leading '/' give empty records, as in
    Fortran.
    """
    items, _ = _expand(_tokenize(fmt))
    result = [[]]
    col = 0
    for item in items:
        if item[0] == "/":
            result.append([])
            col = 0
        elif item[0] == "x":
            col += item[1]
        else:
            _, code, width = item
            result[-1].append(Field(code, col, col + width))
            col += width
    return result


def first_record(fmt):
    """
    The fields of the first non-empty record.
    """
    for rec in records(fmt):
        if rec:
            return rec
    return []


def read_field(line, field):
    return line[field.start : field.end]


def replace_field(line, field, text):
    """
    line with text right-aligned in field (padding line with blanks).
    """
    width = field.end - field.start
    if len(text) > width:
        raise ValueError(f"{text!r} does not fit in a field of width {width}")
    line = line.ljust(field.end)
    return line[: field.start] + text.rjust(width) + line[field.end :]
