# DOS and l-projected DOS in the LMTO basis

RSPt can print the DOS directly from the LMTO eigenvalues. Two flags of the
prnt array in `data` control it (RSPt manual, "DOS and Partial DOS"):

- `prnt(65) = t`: total DOS and integrated DOS (`Dos.*` files, `Dos.*.hea`).
- `prnt(64) = t` together with 65: l-projected DOS per type and spin
  (`PDos.*.N.M`), interstitial (`PDos.*.int.M`), summary (`PDos.*.hea`).
  Columns: E, s, p, d, f, sum of higher l (states/Ry).

The l-projected DOS needs the **linear tetrahedron method** (`kmetho = 1`,
symt's default and what examples 01-04 use): `spts` and `tetra` from
`pyrspthon kpts grid` (the same files cub writes for that mesh). The
directory must not contain a `green.inp`: its mere presence switches on the
Green's function code, and RSPt then stops unless `kmetho = 0`.

Converge the SCF (`pyrspthon scf`), then switch the flags on in `data` and
run once:

```bash
python -c "from pyRSPthon.write.data import set_prnt_flag as s; s(65, True); s(64, True)"
cp ../08-dos-pdos-lmto/dos.inp .       # optional: energy window and step
pyrspthon run                          # one run; pot/eparm restored after
```

To make the flags permanent, edit `dta/prnt_array` instead (position 64 and
65 of the `t`/`f` string) and `make data`, then `pyrspthon basis apply` if
the toml has a `[basis]`. Switch the flags off again before continuing an
SCF.

`dos.inp` (optional, `keyword=value`): `emin`, `emax` (Ry; default
lowest/highest eigenvalue), `de` (default 5 mRy) or `meshsize`, `lmax`,
`type`, `renormalize`, `spinpro`, `quit=1` (stop after the PDOS).

pyrspthon does not plot the `Dos.*`/`PDos.*` files; they are plain columns
for gnuplot or numpy. The Green's-function DOS of
[07-dos-pdos-green](../07-dos-pdos-green) works with smearing and is plotted
by `pyrspthon plot dos` / `plot pdos`.
