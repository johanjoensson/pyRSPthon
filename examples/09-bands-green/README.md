# Band structure with the Green's function method

The Green's-function band structure is a spectral function along a k-path:
`band.data` (and `pband-<id>.data` per cluster with `Pband`). It needs Fermi
smearing, like the other `green.inp` methods (see [../README.md](../README.md)).

1. Converge the SCF on a mesh (`spts`) with Fermi smearing, and note the
   Fermi energy (Ry, `fermi energy` in `out`; `chemical potential` for
   DFT+U/DMFT). From a converged tetrahedron run (examples 01-04):

   ```bash
   pyrspthon init --smearing fermi    # symt, data, [basis] again; pot and spts stay
   pyrspthon scf                      # a few iterations from the converged pot
   ```
2. Make the path and the matching `spectrum` block:

   ```bash
   pyrspthon kpts path        # spts.band; prints the green.inp spectrum block
   ```

   It prints, for fcc Cu with 20 points per segment:

   ```
    spectrum
    Band Pband eV
       20    20    20    20    20    20    20    20    20
    G     X     W     K     G     L     U     W     L     K
   ```

3. Write `green.inp` (this directory's, with the spectrum block above) and
   put your Fermi energy in the `mixing` block. For a band structure only
   the Fermi energy matters there; no self-energy is updated.
4. RSPt reads its k-points from `spts`, so swap the path in for the run and
   the mesh back afterwards:

   ```bash
   mv spts spts.scf && cp spts.band spts
   pyrspthon verify
   pyrspthon run              # one run; pot/eparm/sig restored after
   mv spts.scf spts && mv green.inp green.inp.band
   pyrspthon plot band        # band.data (+ pband-Cu_d.data)
   ```

RSPt builds from before about mid-2025 stop right after echoing this block
("Fortran runtime error: Missing comma between descriptors" in
`green_init.F90`); rebuild RSPt if you see that.

`spectrum` options: `Band` (band.data), `Pband` (projected, implies Band),
`eV` (energies in eV), `Eps` (eps instead of pdf from RSPt's gnuplot
scripts). `energymesh` sets the energy window and broadening as for the DOS.
Points per segment: `points_per_segment` (or `kpts path -p`); the numbers
in the spectrum block must match `spts.band`, which they do when both come
from the same `kpts path` run.
