# Using pyrspthon in an existing calculation directory

Nothing has to be regenerated: pyrspthon works on the files RSPt uses
(`data`, `spts`, `symcof`, `pot`, `eparm`, `green.inp`, ...). Put a
`pyrspthon.toml` in the directory (this one, or
`pyrspthon config template` for a commented one) and run from there, or
point at the directory with `-d`:

```bash
pyrspthon config show                  # what each command will use
pyrspthon verify                       # check green.inp against data/symcof
pyrspthon scf                          # continue the SCF (pot/eparm present)
pyrspthon scf -d /path/to/calc         # same, from elsewhere
pyrspthon scf -f 1e-10 -i 20           # flags override the toml
pyrspthon run                          # exactly one RSPt run (post-processing)
```

`pyrspthon scf` replaces `runs "rspt" 1e-12 100`, and checks the output of
every iteration (energy parameters, boundary densities, core leakage).

- **Continue or restart.** With `pot` and `eparm` present, RSPt continues
  from them. Without them, it starts from the atomic densities in
  `atomdens`. To restart from scratch, remove `pot`, `eparm`, `jacob1` and
  `jacob2`.
- **New k-mesh.** `pyrspthon kpts grid -n 12 12 12` overwrites `spts`; the
  cell is read from `sym/symt.inp`, and reduction uses `symcof`.
- **Basis.** `pyrspthon basis show` prints the current basis as a `[basis]`
  section; add it to the toml, edit, and `pyrspthon basis apply`.
