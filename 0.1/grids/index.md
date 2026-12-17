# Choosing an integration grid

linus picks the DFT integration grid itself (`grid: "auto"`, the default; CLI `--grid auto`), from its own grid family, and the same for every calculation, so a molecule's energy is the same whether you ask for an energy, a gradient or a Hessian:

| Calculation | Default grid | Why |
| --- | --- | --- |
| Energies, gradients, Hessians, frequencies, IR | **linus level 3** (`linus:3`) | linus's own grid (SSF partitioning without atomic size adjustment, except Treutler's for the pairs of H with an atom beyond neon; Treutler-Ahlrichs radial grids; 434-point valence shells). Built for second derivatives: frequencies within 0.15 cm⁻¹ of the converged grid on the lactide benchmarks, where PySCF level 3 is off by up to 1.7 cm⁻¹. For energies and gradients it is as accurate as PySCF level 3 or better, with fewer points and a slightly faster XC (below) |
| CPKS kernel inside Hessians | `linus:1` (meta-GGAs: `linus:2`) | The response kernel of GGAs and hybrids tolerates coarse grids (\< 0.005 cm⁻¹ change); a meta-GGA's does not (r2SCAN on linus:1: frequencies up to 14 cm⁻¹ from linus:4, on linus:2 up to 9); with PySCF, ORCA and Psi4 XC grids the kernel uses the XC grid, as those programs do (`grid.kernel: auto` follows the XC grid's family); set with `grid.kernel` |
| VV10 of wB97M-V, wB97X-V, B97M-V | `linus:1` | Sub-µEh VV10 errors at the point count of ORCA 6.0.0's DefGrid3 NL grid; see [VV10 grids](<#vv10-nonlocal-correlation-grids>); set with `grid.nlc` |

The auxiliary basis of RI-JK is one for every calculation too (`jk.aux: "auto"`: def2-universal-jkfit). The SCF thresholds stay each calculation's own (`scf.convergence: "auto"`: an energy stops at e\_tol 1e-8 Eh and max |F\_ai| \< 5e-7, a gradient at 1e-9 and 1e-7, a Hessian at 1e-9 and 1e-9): an energy's error is quadratic in the orbital gradient, so the three energies agree to about 1e-11 Eh while an energy does not pay for the iterations a Hessian needs. To compare with another program, set its grid (`pyscf:3` for PySCF's default level, `orca:2`, `psi4`): linus never uses another program's grid unless it is set.

## Why one default

Until numerics epoch 18, energies and gradients ran on PySCF's level 3 grid with def2-universal-jkfit, and Hessians on `linus:3` with `cc-pvtz-jkfit|def2-universal-jkfit`. The energy/gradient grid had been reviewed on 2026-11-07 and kept at PySCF level 3 because it is more accurate than the faster `linus:2` and point for point PySCF's default, on which the PySCF comparisons in `tests/` relied; the Hessian's settings came from the Hessian accuracy studies (`linus:3` for frequencies; cc-pVTZ-jkfit for its RI error in frequencies, 0.18-0.26 cm⁻¹ against 0.61-0.78 with def2-universal-jkfit). A user who ran an energy and a Hessian of the same molecule got two energies: caffeine (`tests/molecules/caffeine.xyz`), B3LYP-D3BJ/def2-SVP, -679.9236469 Eh from the energy and -679.9237420 Eh from the Hessian (9.5e-5 Eh apart). Now the energy, gradient and Hessian runs give -679.9236501073462, -679.9236501073556 and -679.9236501073553 Eh (9.4e-12 Eh apart, the SCF thresholds' difference). The comparisons with PySCF set `grid: "pyscf:3"`.

Making the SCF thresholds one set too (the Hessian's) was measured and rejected: a default energy took 31-45 % longer (12-14 SCF iterations became 18-19) for an energy that moved by at most 1.4e-11 Eh. cc-pVTZ-jkfit for every calculation was rejected too: its RI error in energies is 3 to 6 times def2-universal-jkfit's and in gradients 1.6 to 2 times (below), and it costs 3-15 % more; for the smallest RI error in frequencies set `jk.aux: "cc-pvtz-jkfit|def2-universal-jkfit"`.

**What it costs.** Wall time of whole CLI jobs with the defaults (B3LYP, nothing else set), main before the change against this version, 8 threads on the 8 physical cores of one CCD (Zen 5, `taskset`), median of three runs, the two interleaved; other jobs ran on other cores of the machine meanwhile:

| Case | Job | before (s) | after (s) | change | energy moved by |
| --- | --- | --- | --- | --- | --- |
| L-lactide (18 atoms) SVP | energy | 0.90 | 0.83 | −8 % | −15 µEh |
| L-lactide TZVP | energy | 2.69 | 2.54 | −6 % | −18 µEh |
| 39-atom anion SVP | energy | 8.91 | 8.69 | −2 % | −6 µEh |
| 113-atom TS SVP | energy | 115.6 | 111.5 | −4 % | −52 µEh |
| L-lactide SVP | energy + gradient | 1.22 | 1.27 | \+4 % |  |
| L-lactide TZVP | energy + gradient | 3.72 | 3.56 | −4 % |  |
| 39-atom anion SVP | energy + gradient | 12.04 | 12.09 | \+0 % |  |
| 113-atom TS SVP | energy + gradient | 141.4 | 142.6 | \+1 % |  |
| L-lactide SVP | Hessian (frequencies) | 7.94 | 7.60 | −4 % | \+101 µEh; frequencies up to 0.56 cm⁻¹ |
| 39-atom anion SVP | Hessian (frequencies) | 206.9 | 196.3 | −5 % | \+442 µEh; frequencies up to 0.28 cm⁻¹ |
| Energies and gradients take the same SCF iterations as before and move by the grid only; |  |  |  |  |  |
| `linus:3` has fewer points than PySCF level 3 (186k against 220k on L-lactide). Hessians move by |  |  |  |  |  |
| the auxiliary basis (def2-universal-jkfit is smaller than cc-pVTZ-jkfit for these elements). |  |  |  |  |  |

**Accuracy.** Grid error against PySCF level 7 (the same auxiliary basis and thresholds), B3LYP, gradient runs; and the RI error of the two auxiliary basis sets against exact J/K (`linus:3`):

| Case | `pyscf:3` energy / max gradient | `linus:2` | `linus:3` (default) |
| --- | --- | --- | --- |
| L-lactide SVP | \+6.2 µEh / 3.7e-5 Eh/bohr | \+4.0 / 7.7e-5 | −9.1 / 2.9e-5 |
| L-lactide TZVP | \+5.8 / 4.7e-5 | \+9.8 / 7.2e-5 | −11.8 / 3.2e-5 |
| 39-atom anion SVP | \+15.8 / 1.1e-4 | \+44.4 / 2.1e-4 | \+10.3 / 3.1e-5 |
| 113-atom TS SVP | \+80.8 / 3.2e-4 | −67.7 / 1.1e-3 | \+28.6 / 1.0e-4 |

| RI error against exact J/K (`linus:3`, SVP) | energy (µEh) | max gradient (Eh/bohr) |
| --- | --- | --- |
| L-lactide, def2-universal-jkfit (default) | −46.9 | 1.4e-5 |
| L-lactide, cc-pVTZ-jkfit\|def2-universal-jkfit | −147.8 | 2.9e-5 |
| 39-atom anion, def2-universal-jkfit (default) | −92.9 | 1.6e-5 |
| 39-atom anion, cc-pVTZ-jkfit\|def2-universal-jkfit | −534.6 | 2.6e-5 |

`linus:3` is more accurate than PySCF level 3 in gradients on every molecule (up to 3.6 times on the 39-atom anion and 3.1 times on the 113-atom TS) and in energies on the two larger ones (the 113-atom TS: 29 µEh against 81 µEh). The auxiliary basis is a trade: cc-pVTZ-jkfit, chosen for Hessians until epoch 18 (frequencies), has a larger RI error in energies (3 to 6 times) and gradients (1.6 to 2 times) than def2-universal-jkfit, most for the fluorinated anion, so the one default is def2-universal-jkfit.

## When to switch to `linus:2` for speed

`linus:2` has about half the points of `linus:3`, which halves the XC time; how much of a whole job that saves depends on how much of it is XC (most on small molecules and def2-SVP, least on large def2-TZVP RI-JK jobs, where exchange dominates). The price is a larger grid error, above all in gradients (113-atom TS: 1.1e-3 Eh/bohr against 1.0e-4 for `linus:3`). Use it when throughput matters more than the last few hundredths of a kcal/mol: screening many conformers, single points that only feed relative energies, or loose optimizations; for tight geometry optimizations use `linus:4` or `linus:5` ([below](<#when-to-switch-to-linus4-or-linus5-for-accuracy>)).

```
linus mol.xyz --method wb97x-d3bj --basis def2-tzvp --grid linus:2          # CLI
ProgramInput(..., model={"method": "wb97x-d3bj", "basis": "def2-tzvp"}, keywords={"grid": "linus:2"})   # Python
```

**Earlier measurements** (2026-11-07), L-lactide (18 atoms), error against PySCF level 7, B3LYP:

| Grid | Points | Energy error SVP / TZVP (µEh) | max abs gradient error SVP / TZVP (Eh/bohr) |
| --- | --- | --- | --- |
| `linus:3` (default) | 186k | −9.1 / −11.8 | 2.9e-5 / 3.2e-5 |
| `pyscf:3` | 220k | \+6.2 / +5.8 | 3.7e-5 / 4.7e-5 |
| `linus:2` | 101k | \+4.0 / +9.8 | 7.7e-5 / 7.2e-5 |
| `linus:4` | 362k | \+0.5 / +0.1 | 6.3e-6 / 1.1e-5 |
| Psi4 default (`psi4`) | — | −5.4 / +2.9 | 4.1e-5 / 4.6e-5 |
| `orca:2` (ORCA 6.0.0 DefGrid2) | 86k | \+3.9 / +10.9 | — |

## When to switch to `linus:4` or `linus:5` for accuracy

A geometry optimization stops when the largest gradient component falls below its threshold, so the grid's gradient error has to stay well below that threshold. The errors of the default `linus:3`, about 1e-4 Eh/bohr (table below), suit the usual default thresholds (4.5e-4 Eh/bohr in Gaussian and geomeTRIC, 3e-4 in ORCA). Tighter work needs more points:

- **`linus:5` for tight geometry optimizations whose gradient threshold is below about 2e-5 Eh/bohr** (for example 1.5e-5, the tight criteria of Gaussian and geomeTRIC). Its worst error in the table is 4.7e-6 Eh/bohr with B3LYP and 2.0e-5 with r2SCAN, where `linus:4` reaches 2.5e-5 and 4.0e-5. It costs about 2.8 times `linus:3`'s time with B3LYP and 3.4 times with r2SCAN.
- **`linus:4` or finer for meta-GGAs on transition-metal complexes.** r2SCAN's errors are larger than B3LYP's on every grid of the table, and most on the Fe complex: 2.7e-4 Eh/bohr on `linus:3` against B3LYP's 3.7e-5. `linus:4` brings it to 1.8e-5; it costs about 1.7 times `linus:3`'s time with r2SCAN.
- **The default stays `linus:3`.** Hessians and frequencies were tuned on it (above), it serves the usual optimization thresholds, and `linus:5` costs about three times as much.

```
linus mol.xyz --method r2scan-d4 --basis def2-svp --grid linus:5 --grad    # CLI
ProgramInput(..., calctype="gradient", model={"method": "r2scan-d4", "basis": "def2-svp"}, keywords={"grid": "linus:5"})   # Python
```

**Accuracy.** The largest per-atom gradient error of each molecule (the norm of g − g\_ref on its worst atom), median and worst over 8 molecules of 11 to 27 atoms: four transition states of organic reactions, an Fe complex, a Pd complex (an anion), an organoiodine thioether and a drug-like molecule; def2-SVP, `scf.convergence: "extreme"`. Time is the gradient job's wall time relative to `linus:3` (8 threads on one 8-core CCD of a Zen 5 workstation, median over the molecules; the `linus:3` jobs took 1.1 to 26 s). The references are gradients on unpruned 250 × 2702 Becke grids (250 radial shells and 2702 Lebedev points on every atom, Becke partitioning), checked against unpruned 200 × 2030 grids, with which they agree within 4e-7 Eh/bohr with B3LYP and 6.3e-6 with r2SCAN.

| Grid | B3LYP-D3BJ median / worst (Eh/bohr) | time | r2SCAN-D4 median / worst (Eh/bohr) | time |
| --- | --- | --- | --- | --- |
| `linus:3` (default) | 8.1e-05 / 1.1e-04 | 1.0× | 1.1e-04 / 2.7e-04 | 1.0× |
| `linus:4` | 1.3e-05 / 2.5e-05 | 1.5× | 2.7e-05 / 4.0e-05 | 1.7× |
| `linus:5` | 2.9e-06 / 4.7e-06 | 2.8× | 8.3e-06 / 2.0e-05 | 3.4× |
| `pyscf:6` | 3.2e-06 / 1.7e-05 | 2.5× | 1.1e-05 / 1.3e-04 | 3.3× |
| `pyscf:7` | 1.5e-06 / 1.9e-05 | 3.2× | 6.1e-06 / 1.3e-04 | 4.4× |

PySCF's levels 6 and 7 match `linus:5` on most molecules, and level 6 costs a little less (2.5 against 2.8 times `linus:3` with B3LYP), but not on the Fe complex: there their errors (1.7e-5 to 1.9e-5 with B3LYP, 1.3e-4 with r2SCAN) are those of level 5 (1.7e-5 and 1.5e-4), an error of their NWChem pruning that higher levels do not remove. `linus:5` is therefore `linus:4`'s scheme with more points, whose worst case shrinks with its median. With r2SCAN its worst error is still 2.0e-5 (on the drug-like molecule), so for meta-GGAs a threshold much below that is within the grid's noise even on `linus:5`.

**The linus presets.** All five share one scheme: Treutler–Ahlrichs radial grids, five pruning regions bounded at NWChem's fractions of the Bragg radius, SSF partitioning with Treutler's size adjustment (at `linus:3` only for the pairs of H with an atom beyond neon), and weights below 1e-15 dropped. They differ in their sizes: the radial shells per row of the periodic table, the Lebedev set of the valence region (H–He / the other elements), the Lebedev sets of the five regions from the nucleus outward (capped at the element's valence set), and so the points on L-lactide (18 atoms):

| Preset | radial shells H–He / Li–Ne / Na–Ar / K–Kr / Rb–Xe / Cs– | valence Lebedev set | regions | L-lactide points |
| --- | --- | --- | --- | --- |
| `linus:1` | 35 / 40 / 45 / 55 / 60 / 65 | 110 / 194 | 14, 50, 110, 194, 110 | 49,650 |
| `linus:2` | 40 / 50 / 55 / 65 / 70 / 75 | 194 / 302 | 26, 86, 194, 302, 194 | 101,234 |
| `linus:3` | 50 / 65 / 70 / 80 / 85 / 90 | 302 / 434 | 26, 110, 302, 434, 302 | 186,367 |
| `linus:4` | 60 / 80 / 90 / 100 / 105 / 110 | 434 / 590 | 86, 302, 434, 590, 434 | 361,643 |
| `linus:5` | 80 / 110 / 120 / 130 / 135 / 140 | 770 / 974 | 146, 590, 770, 974, 770 | 858,345 |

## VV10 (nonlocal correlation) grids

The -V functionals (wB97M-V, wB97X-V, B97M-V) add VV10 nonlocal correlation, a double sum over grid points that costs the square of the point count. Like PySCF, ORCA and Psi4, linus evaluates it on its own, coarser grid, chosen by `grid.nlc` (CLI `--set grid.nlc=...`, Python `grid={"nlc": ...}`). The default (`auto`) follows the XC grid, so that a reference program's grid comes with that program's VV10 grid:

| XC grid | NLC grid (`auto`) | Note |
| --- | --- | --- |
| `auto` (default), `linus:N`, others | **`linus:1`** | production default (below) |
| `pyscf:N` | `pyscf:3` | PySCF 2.15's default `nlcgrids` (level 3 whatever the XC level); PySCF energies reproduced to 1e-12 Eh |
| `orca:3` | ORCA's NL grid of DefGrid3 (`GridSpec::orca_nl`), the `orca:1` XC grid | ORCA 6.0.0's NL grid for DefGrid3 is its DefGrid1 XC grid (same point count); OMol25's level |
| `orca:1`, `orca:2` | ORCA's NL grid of DefGrid1/2, approximated (`GridSpec::orca_nl`) | AngularGrid 1/2 at IntAcc 4.004; point counts fitted, not measured |
| `psi4` | Psi4's VV10 grid | 50 radial x 146 Lebedev points (`DFT_VV10_RADIAL_POINTS`, `DFT_VV10_SPHERICAL_POINTS`) |

**Accuracy** of the VV10 energy and the VV10 part of the gradient at a fixed wB97M-V/def2-TZVPD density, against PySCF level 6 (L-lactide) or 4 (39-atom anion):

| NLC grid | points L-lactide / anion | dE\_vv10 L-lactide / anion (µEh) | max abs dG\_vv10 (Eh/bohr) |
| --- | --- | --- | --- |
| `linus:1` (default) | 49650 / 119348 | −0.8 / +0.5 | 7.3e-6 / 1.0e-5 |
| `orca:1` (ORCA 6.0.0 DefGrid3 NL) | 43962 / 114574 | \+1.6 / +7.7 | 6.1e-6 / 1.1e-5 |
| `pyscf:1` | 71576 / 184384 | −0.6 / +1.3 | 7.6e-6 / 1.1e-5 |
| `pyscf:3` (PySCF 2.15 default) | 219500 / 521692 | −0.1 / −0.4 | 7.7e-7 / 3.3e-6 |
| `pyscf:0` | 15820 / 39044 | \+129 / −311 | 5.1e-5 / 8.8e-5 |
| ORCA 6.0.0 DefGrid2 NL (approx.) | 27943 / 74010 | \+17 / −19 | 1.5e-5 / 4.2e-5 |
| Psi4 default | 124399 / 266107 | −0.6 / −17 | 2.1e-5 / 4.2e-5 |
| `linus:2` | 101234 / 244663 | \+0.3 / +0.6 | 1.3e-6 / 3.3e-6 |

`linus:1` is the default: errors below 1 µEh on both molecules, smaller than those of the XC grid (PySCF level 3: 2–16 µEh, 3e-5–1e-4 Eh/bohr), at the point count of ORCA's DefGrid3 NL grid and 0.65x PySCF's level 1 (the pair sums cost 0.42x; PySCF 2.15's default, level 3, has 4.4x the points). ORCA's own DefGrid3 NL grid (`orca:1`) is nearly as cheap but 8 µEh off on the fluorinated anion; ORCA's DefGrid2 NL grid and Psi4's are 17–19 µEh off there. `linus:2` costs four times as much and gains little.

**Meta-GGAs (wB97M-V/-D3BJ, B97M-V) on XC grids.** From ORCA's DefGrid2 (`orca:2`) up, wB97M's grid errors are those of wB97X on the same grid (def2-TZVP, L-lactide and the 39-atom anion: 1–42 µEh, gradients 1e-5–9e-5 Eh/bohr for both); only DefGrid1 (`orca:1`) breaks for the meta-GGA (−172 µEh on the anion, wB97X +22). The meta-GGA costs more per point (tau), not more points.

## Other presets

- `pyscf:N` (N = 0–9): PySCF 2.15's `dft.Grids` levels, reproduced point for point.
- `psi4`: Psi4's default grid.
- `linus:N` (N = 1–5): linus's own grids (SSF partitioning, Treutler–Ahlrichs radial grids; sizes in [the linus presets](<#when-to-switch-to-linus4-or-linus5-for-accuracy>)).
- `orca:N`: ORCA 6.0.0's DefGrid1–3, reproduced from ORCA's printed output (same points; B3LYP energies within 2e-7 Eh of ORCA 6.0.0's B3LYP/G single points with def2-SVP and def2-TZVP, VeryTightSCF, on the same bohr geometries), apart from ORCA's basis-set-adaptive changes. Use it for comparisons with ORCA on the same grid. Until 2026-11-07 `orca:N` was a guessed ORCA-like grid (old L-lactide row: 90k points, +8.8 / −206.5 µEh, gradients 1.8e-4 / 1.7e-4 Eh/bohr; up to 1.9e-3 Eh off on molecules with K, P or Cl). The DefGrid tables and the ORCA comparisons here are included with permission of FAccTs GmbH ([THIRD\_PARTY\_NOTICES.md](<https://github.com/atomsforhumanity/linus/blob/main/THIRD_PARTY_NOTICES.md#orca-faccts-gmbh>)).
- COSX grids (`cosx:N`, `gridx:A,B,C`) apply to seminumerical exchange (`jk.k_grid`), not to XC.

See `crates/linus-grid/README.md` for how each preset is built and validated.
