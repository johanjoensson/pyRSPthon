"""
Lossless model of the LMTO basis and core parts of RSPt's `data` and
`dataForm` files.

DataFile.parse(text).render() == text, byte for byte. Only the parts whose
model changed are rewritten (in symt's layout); everything else, including
`#include` lines of dataForm, is passed through unchanged.

Layout (rspt/rsptDir/src/readin.F, written by sym/symt_etc.c):

- header record "lmax ntype zval ... f-rel sp-po": zval is the number of
  valence electrons in the cell (sum over types of natom * (Z - core
  electrons)).
- "panel data": ntls (number of tail energies), nsets (number of energy
  sets), an ignored real (symt writes zval there when nsets > 1), then one
  fixed-column line per tail: kappa^2 (Ry, f12.0 in columns 1-12), eta,
  tail options, ...
- per type (after "TYPE n: species: label"):
    Z, nc (number of core states), ...
    nc lines "n kappa occupation flag" (fixed columns 2i6, f12.0, i12)
    "nb Bases", then nb lines "l energy-set tail" (list-directed)
    for each energy set, for each spin: a line of nqu(l) (principal
    quantum numbers of the linearization energies, l = 0..lmax) and a line
    of iest(l) (energy-parameter flags), list-directed.
"""

import copy
from dataclasses import dataclass, field

from . import fortran_format as ff


class DataFileError(ValueError):
    """The file does not have the expected data/dataForm layout."""


@dataclass
class CoreState:
    n: int
    kappa: int
    occ: float
    flag: int = 0

    @property
    def l(self):
        return self.kappa if self.kappa > 0 else -self.kappa - 1

    @property
    def twoj(self):
        """2j: kappa < 0 is j = l + 1/2, kappa > 0 is j = l - 1/2."""
        return 2 * self.l + (1 if self.kappa < 0 else -1)


@dataclass
class Basis:
    l: int
    eset: int  # energy set, 1-based
    tail: int  # tail index, 1-based


@dataclass
class TypeBlock:
    index: int  # 1-based type number
    label: str
    z: float
    natom: int
    core: list
    bases: list
    nqu: list  # [set][spin][l]
    iest: list  # [set][spin][l]
    # line numbers (0-based) in the parsed file
    _zline: int = field(default=-1, repr=False)
    _zfield_nc: object = field(default=None, repr=False)
    _core_start: int = field(default=-1, repr=False)
    _end: int = field(default=-1, repr=False)

    @property
    def core_electrons(self):
        return sum(state.occ for state in self.core)

    @property
    def element(self):
        from ase.data import chemical_symbols

        z = int(round(self.z))
        return chemical_symbols[z] if 0 < z < len(chemical_symbols) else str(z)


@dataclass
class Tail:
    ksq: float  # kappa^2 (Ry)
    line: str  # the full line, kept to reproduce the remaining fields


def format_occ(value):
    """Occupations as symt writes them: 2. 4. .0 (and .5, 1.5)."""
    value = float(value)
    if value == 0:
        return ".0"
    if value == int(value):
        return f"{int(value)}."
    text = f"{value:.6f}".rstrip("0")
    if text.startswith("0."):
        text = text[1:]
    return text


def format_sig3(value, width=6):
    """Three significant digits, Fortran style (symt's decwrn3): 8.00, 32.0, .0"""
    value = float(value)
    if value == 0:
        return ".0"
    for decimals in (2, 1, 0):
        if abs(value) < 10 ** (3 - decimals):
            text = f"{value:.{decimals}f}"
            break
    else:
        text = f"{value:.0f}."
    if text.startswith("0."):
        text = text[1:]
    if len(text) > width:
        raise ValueError(f"{value} does not fit in {width} characters")
    return text


def format_ksq(value):
    """Tail energies as symt writes them: .300000000, -.900000000"""
    from pyRSPthon.write.fortran import fortran_float

    text = f"{float(value):.9f}"
    text = text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text
    if len(text) > 12:
        text = fortran_float(value, 12)
    return text


def _ints(line):
    try:
        return [int(tok) for tok in line.split()]
    except ValueError:
        raise DataFileError(f"expected integers, got {line!r}") from None


class DataFile:
    """
    The basis/core content of a data or dataForm file. Edit .zval, .nsets,
    .tails and .types[i] (core, bases, nqu, iest), then render().
    """

    def __init__(self, lines):
        self.lines = lines
        self.warnings = []  # filled by pyRSPthon.basis.build
        self._parse()
        self._original = self._snapshot()

    @classmethod
    def parse(cls, text):
        return cls(text.split("\n"))

    @classmethod
    def read(cls, fname):
        with open(fname, "rt") as f:
            return cls.parse(f.read())

    # ------------------------------------------------------------------
    def _find(self, predicate, start=0, what="line"):
        for i in range(start, len(self.lines)):
            if predicate(self.lines[i]):
                return i
        raise DataFileError(f"could not find the {what}")

    def _parse(self):
        L = self.lines
        # header
        i = self._find(lambda s: "lmax" in s and "ntype" in s and "zval" in s, what="'lmax ntype zval' header")
        self._hfmt = ff.first_record(L[i - 1])
        self._hline = i + 1
        values = L[self._hline]
        try:
            self.lmax = int(ff.read_field(values, self._hfmt[0]))
            self.ntype = int(ff.read_field(values, self._hfmt[1]))
            self.zval = float(ff.read_field(values, self._hfmt[2]))
            logicals = [
                ff.read_field(values, f).strip().lower() for f in self._hfmt if f.kind == "l"
            ]
        except (IndexError, ValueError):
            raise DataFileError(f"cannot read the header {values!r}") from None
        self.fullrel = len(logicals) >= 3 and logicals[2] == "t"
        self.spinpol = len(logicals) >= 4 and logicals[3] == "t"
        self.nspin = 2 if self.spinpol else 1

        # panel data: tails and energy sets
        i = self._find(lambda s: "ntls" in s and "nsets" in s, i, what="'ntls nsets' panel header")
        self._pfmt = ff.first_record(L[i - 1])
        self._pline = i + 1
        values = L[self._pline]
        try:
            ntls = int(ff.read_field(values, self._pfmt[0]))
            self.nsets = int(ff.read_field(values, self._pfmt[4]))
        except (IndexError, ValueError):
            raise DataFileError(f"cannot read ntls/nsets from {values!r}") from None
        self._tfmt = ff.first_record(L[i + 3])
        self._tstart = i + 4
        self.tails = []
        for j in range(self._tstart, self._tstart + ntls):
            try:
                ksq = float(ff.read_field(L[j], self._tfmt[0]))
            except (IndexError, ValueError):
                raise DataFileError(f"cannot read a tail energy from {L[j]!r}") from None
            self.tails.append(Tail(ksq, L[j]))

        # types
        self.types = []
        i = self._tstart + ntls
        for index in range(1, self.ntype + 1):
            i = self._find(lambda s: s.strip().startswith("TYPE") and "species:" in s, i, what=f"TYPE {index}")
            label = L[i].split("species:")[-1].strip()
            try:
                natom = int(L[i + 2].split()[0])
            except (IndexError, ValueError):
                raise DataFileError(f"cannot read natom of type {index}") from None
            j = self._find(lambda s: s.split()[:2] == ["Z", "nc"], i, what=f"'Z nc' line of type {index}")
            recs = [r for r in ff.records(L[j - 1])]
            zrec = next(r for r in recs if r)
            crec = recs[-1]
            zline = j + 1
            try:
                z = float(ff.read_field(L[zline], zrec[0]))
                nc = int(ff.read_field(L[zline], zrec[1]))
            except (IndexError, ValueError):
                raise DataFileError(f"cannot read Z/nc of type {index}") from None
            core_start = j + 3
            core = []
            for k in range(core_start, core_start + nc):
                line = L[k]
                try:
                    core.append(
                        CoreState(
                            int(ff.read_field(line, crec[0])),
                            int(ff.read_field(line, crec[1])),
                            float(ff.read_field(line, crec[2])),
                            int(ff.read_field(line, crec[3]) or 0),
                        )
                    )
                except (IndexError, ValueError):
                    raise DataFileError(f"cannot read a core state of type {index}: {line!r}") from None
            k = core_start + nc
            tokens = L[k].split()
            if len(tokens) != 2 or tokens[1] != "Bases":
                raise DataFileError(f"expected 'N Bases' for type {index}, got {L[k]!r}")
            nb = int(tokens[0])
            bases = []
            for m in range(k + 1, k + 1 + nb):
                v = _ints(L[m])
                if len(v) != 3:
                    raise DataFileError(f"expected 'l set tail', got {L[m]!r}")
                bases.append(Basis(*v))
            m = k + 1 + nb
            nqu, iest = [], []
            for _ in range(self.nsets):
                nqu.append([])
                iest.append([])
                for _ in range(self.nspin):
                    nqu[-1].append(_ints(L[m]))
                    iest[-1].append(_ints(L[m + 1]))
                    if len(nqu[-1][-1]) != self.lmax + 1 or len(iest[-1][-1]) != self.lmax + 1:
                        raise DataFileError(
                            f"type {index}: expected {self.lmax + 1} values per nqu/iest line, "
                            f"got {L[m]!r} / {L[m + 1]!r}"
                        )
                    m += 2
            # the block must end here
            if m < len(L) and L[m].strip() and not (
                L[m].lstrip().startswith("(") or L[m].startswith("#")
            ):
                raise DataFileError(
                    f"type {index}: unexpected line after the energy sets: {L[m]!r} "
                    f"(expected {self.nsets} set(s) x {self.nspin} spin(s))"
                )
            block = TypeBlock(index, label, z, natom, core, bases, nqu, iest)
            block._zline = zline
            block._zfield_nc = zrec[1]
            block._core_start = core_start
            block._end = m
            self.types.append(block)
            i = m

    # ------------------------------------------------------------------
    def _snapshot(self):
        return copy.deepcopy(
            (
                self.zval,
                self.nsets,
                [(t.ksq, t.line) for t in self.tails],
                [(t.core, t.bases, t.nqu, t.iest) for t in self.types],
            )
        )

    def type_by_label(self, label):
        for t in self.types:
            if t.label == label:
                return t
        return None

    def render(self):
        """
        The file text with the current model. Unchanged parts are
        reproduced exactly.
        """
        zval0, nsets0, tails0, types0 = self._original
        L = self.lines
        out = list(L)
        replace = {}  # start -> (end, new lines)

        header = L[self._hline]
        if self.zval != zval0:
            header = ff.replace_field(header, self._hfmt[2], format_sig3(self.zval, self._hfmt[2].end - self._hfmt[2].start))
        out[self._hline] = header

        tails = [(t.ksq, t.line) for t in self.tails]
        panel = L[self._pline]
        if len(self.tails) != len(tails0) or self.nsets != nsets0 or self.zval != zval0:
            panel = ff.replace_field(panel, self._pfmt[0], str(len(self.tails)))
            panel = ff.replace_field(panel, self._pfmt[4], str(self.nsets))
            if len(self._pfmt) > 5:
                f = self._pfmt[5]
                ignored = format_sig3(self.zval, f.end - f.start) if self.nsets > 1 else ".0"
                panel = ff.replace_field(panel, f, ignored)
        out[self._pline] = panel
        if tails != tails0:
            new = []
            for t in self.tails:
                line = t.line
                if float(ff.read_field(line, self._tfmt[0])) != t.ksq:
                    line = ff.replace_field(line, self._tfmt[0], format_ksq(t.ksq))
                new.append(line)
            replace[self._tstart] = (self._tstart + len(tails0), new)

        for block, (core0, bases0, nqu0, iest0) in zip(self.types, types0):
            if block.core != core0:
                out[block._zline] = ff.replace_field(
                    L[block._zline], block._zfield_nc, str(len(block.core))
                )
                new = [
                    f"{c.n:6d}{c.kappa:6d}{format_occ(c.occ):>12}{c.flag:12d}" for c in block.core
                ]
                replace[block._core_start] = (block._core_start + len(core0), new)
            if (block.bases, block.nqu, block.iest) != (bases0, nqu0, iest0):
                start = block._core_start + len(core0)
                new = [f"{len(block.bases):6d} Bases"]
                new += [f"{b.l:6d}{b.eset:6d}{b.tail:6d}" for b in block.bases]
                for s in range(len(block.nqu)):
                    for sp in range(len(block.nqu[s])):
                        new.append("".join(f"{v:6d}" for v in block.nqu[s][sp]))
                        new.append("".join(f"{v:6d}" for v in block.iest[s][sp]))
                replace[start] = (block._end, new)

        result = []
        i = 0
        while i < len(out):
            if i in replace:
                end, new = replace[i]
                result.extend(new)
                i = end
            else:
                result.append(out[i])
                i += 1
        return "\n".join(result)

    def write(self, fname):
        with open(fname, "wt") as f:
            f.write(self.render())
