# Settings

Every setting of linus, generated from the installed package's schema (`linus.settings_schema()`), so this page always matches the version it documents. The same schema is published as [`schemas/Settings.json`](<https://linus.docs.afh.org/0.1/schemas/Settings.json>).

The method and basis set go in a qcdata `ProgramInput`'s `model`, every other setting in its `keywords` (nested groups as nested dicts: `{"scf": {"convergence": "tight"}}`). In a JSON request or with `--set` on the command line, nested settings are dotted (`scf.convergence`). A setting given must take effect: one that does not apply to the calculation is an input error.

**Tier**: *common* settings are the ones most calculations need; *expert* settings tune algorithms and rarely need changing. **Applies to**: the calculation types (`calctype`) the setting affects.

## Top-level settings

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `basis` | `"def2-svp"` | common | energy, gradient, hessian | The orbital basis set (`linus.available_basis_sets()`, `linus --list-basis`); the def2 sets carry ECPs for Rb-Rn. |
| `basis_dir` | `[]` | expert | energy, gradient, hessian | Directories of BSE JSON basis set files searched first (a string or a list), then `$LINUS_BASIS_DIR`, a development build's source tree and the installation's sets. |
| `cartesian` | `false` | expert | energy, gradient, hessian | Cartesian d and higher functions (false: spherical). |
| `device_memory_gib` | `"auto"` | expert | energy, gradient, hessian | The device memory a GPU backend may use; every device budget derives from it. `auto`: `$LINUS_GPU_MEMORY_GIB`, else 95% of the memory free when the device opens (at most that either way). |
| `dispersion` | `"auto"` | common | energy, gradient, hessian | Empirical dispersion: `d3bj`, `d3bj-atm`, `d4` or `none`. `auto`: implied by the method's name, else none. Bare `d3` is ambiguous (zero damping in Psi4 and qcdata, Becke-Johnson in ORCA) and rejected. |
| `memory_gib` | `"auto"` | common | energy, gradient, hessian | The memory the calculation may use; every host budget derives from it. `auto`: the total RAM, or the cgroup limit if lower. |
| `method` | `"hf"` | common | energy, gradient, hessian | `hf` or a functional (`linus.available_functionals()`, `linus --list-functionals`; libxc names, mixtures such as `"0.5*b3lyp + 0.5*hf"`). A dispersion suffix (`b3lyp-d3bj`, `-d3(bj)`, `-d3bj-atm`, `-d4`) sets `dispersion`, unless linus knows the whole name (`wb97x-d3bj`). |
| `reference` | `"auto"` | common | energy, gradient, hessian | The determinant: `restricted` (synonyms `rhf`, `rks`) or `unrestricted` (`uhf`, `uks`). `auto`: restricted for closed shells, unrestricted for open shells (ROHF is not implemented). |
| `threads` | `"auto"` | common | energy, gradient, hessian | Threads of the calculation's own pool. `auto`: the physical cores this process may use (its CPU affinity mask and cgroup CPU quota; SMT siblings count once; on Apple silicon the performance cores), at most 8. Results are bitwise the same at any count. Under a runner (qccompute) an unset `threads` takes the runner's grant instead. |

## `accuracy`

Accuracy targets.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `accuracy.energy` | `null` | common | energy, gradient, hessian | The energy's (Eh). |
| `accuracy.gradient` | `null` | common | gradient, hessian | The largest gradient component's. |
| `accuracy.hessian` | `null` | common | hessian | The largest Hessian element's. |

## `backend`

The hardware.

In place of the group, a shorthand: `backend: <cpu | gpu | auto>`.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `backend.devices` | `[0]` | expert | energy, gradient, hessian | The GPU to use: a device id (or a list of one). |
| `backend.df_j` | `"auto"` | expert | energy, gradient, hessian | The engine of the SCF's density-fitted J on a GPU: `stored` (the DF engine's three-index tensor, on the device or streamed from host memory) or `direct` (no stored tensor: the integrals recomputed in every build; where J needs no tensor for anything else: jk df with a pure functional, or the J of jk rij\_cgk, without an implicit solvent). `auto`: direct where the tensor would not stay on the device beside the other engines, else stored. |
| `backend.kernel_cache` | `"auto"` | expert | energy, gradient, hessian | Where a GPU backend keeps its compiled kernels between runs: a directory or `off` (memory only). `auto`: `$LINUS_GPU_CACHE`, else `$XDG_CACHE_HOME/linus/gpu-kernels`, else `~/.cache/linus/gpu-kernels`. |
| `backend.kind` | `"cpu"` | common | energy, gradient, hessian | `cpu`, `gpu` (every kernel family that has device kernels on an NVIDIA GPU, the others on the CPU, each with its reason; a build with the `gpu` feature) or `auto` (the GPU when the build has it and a device opens, else the CPU). |
| `backend.nuclear_attraction` | `"auto"` | expert | energy, gradient, hessian | Where the SCF's nuclear attraction V is computed beside a GPU's J/K setup, and a gradient's nuclear-attraction term with a GPU open: `gpu` (the device PCM engine's pair x point integrals, their derivatives for the gradient) or `cpu`. `auto`: the GPU when the kept shell pairs times the point charges reach 2e8 (about a second of the host's: large molecules), else the CPU. The overlap, kinetic energy and ECPs and their derivatives stay on the CPU. |
| `backend.scf_loop` | `"auto"` | expert | energy, gradient, hessian | Where the SCF loop's own work runs with a GPU: `host` (the CPU drives the device's Fock builds) or `device` (the whole loop on the GPU). `auto`: device, closed and open shells. |

## `freq`

The analysis and thermochemistry a Hessian carries.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `freq.analysis` | `"harmonic"` | common | hessian | The harmonic analysis: `harmonic` or `off` (the Hessian alone). |
| `freq.codata` | `"codata2022"` | expert | hessian | The physical constants: `codata2022` or `codata2014` (as Psi4 1.11 and PySCF 2.15). |
| `freq.concentration` | `null` | expert | hessian | A concentration standard state instead of the pressure's (1 for 1 M). |
| `freq.electronic_degeneracy` | `"auto"` | expert | hessian | The electronic degeneracy. `auto`: the spin multiplicity. |
| `freq.imaginary_as_real` | `0.0` | expert | hessian | Imaginary modes smaller than this are treated as real modes of \|nu\| in the thermochemistry (0: none). |
| `freq.ir` | `false` | common | hessian | Dipole derivatives and IR intensities (from the Hessian's CPHF solutions) and the static polarizability (an electric-field CPHF). |
| `freq.isotopes` | `[]` | expert | hessian | Single atoms' masses, applied last: \[\[atom index, mass\], ...\] (deuterium 2.01410177812). |
| `freq.mass_table` | `"isotope"` | expert | hessian | The table of the default masses: `isotope` (the most abundant isotope) or `average` (standard atomic weights). |
| `freq.masses` | `null` | expert | hessian | The masses of all atoms, replacing the table's. |
| `freq.pressure` | `101325.0` | common | hessian | The pressure of the ideal-gas standard state. |
| `freq.projection` | `"translations_rotations"` | expert | hessian | What is projected out of the mass-weighted Hessian: `translations_rotations`, `translations` or `none` (the translation- and rotation-like modes then flagged `external`). |
| `freq.qrrho_alpha` | `4.0` | expert | hessian | The exponent of Grimme's interpolation weight (quasi-RRHO models). |
| `freq.qrrho_bav` | `1e-44` | expert | hessian | Grimme's average moment of inertia B\_av (quasi-RRHO models). |
| `freq.raise_below` | `100.0` | expert | hessian | Quasiharmonic: real frequencies below this are raised to it. |
| `freq.rotor_cutoff` | `100.0` | expert | hessian | The free-rotor interpolation's crossover of the quasi-RRHO models (`qrrho`, `qrrho-hg`). |
| `freq.scale` | `1.0` | common | hessian | The factor the frequencies are scaled by in the thermochemistry. |
| `freq.symmetry_number` | `"auto"` | expert | hessian | The rotational symmetry number. `auto`: from the detected point group. |
| `freq.symmetry_tol` | `0.01` | expert | hessian | The tolerance of the point-group detection and of the test for linear molecules. |
| `freq.temperature` | `298.15` | common | hessian | The temperature of the thermochemistry, or a list of them (one thermochemistry each, in order). |
| `freq.thermo` | `"rrho"` | common | hessian | The thermochemistry: `rrho` (harmonic), `qrrho` (Grimme 2012's quasi-RRHO entropy), `qrrho-hg` (that and Li and Head-Gordon 2015's quasi-RRHO enthalpy), `quasiharmonic` (Truhlar 2011: real frequencies below `raise_below` raised to it) or `off`. |

## `grid`

The grids of DFT.

In place of the group, a shorthand: `grid: <grid>`.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `grid.kernel` | `"auto"` | expert | hessian | The grid of the XC kernel in the CPKS equations of Hessians. `auto`: by the XC grid's family: linus:1 (meta-GGAs linus:2) with the default and linus grids, the XC grid with PySCF, ORCA and Psi4 grids. |
| `grid.nlc` | `"auto"` | expert | energy, gradient, hessian | The grid of VV10 nonlocal correlation (-V functionals). `auto`: by the XC grid's family: linus:1 with the default and linus grids, pyscf:3 with PySCF grids, ORCA's NL grid with `orca:N`, Psi4's VV10 grid with `psi4`. |
| `grid.response` | `true` | expert | gradient, hessian | The grids move with the atoms in gradients, Hessians and dipole derivatives (the XC, VV10 and seminumerical-exchange grids' weight derivatives and point motion, as ORCA); false: fixed grids, PySCF's and Psi4's convention, for comparisons with them. |
| `grid.xc` | `"auto"` | common | energy, gradient, hessian | The XC quadrature of the SCF, gradients and Hessians: `linus:N` (1-5), a PySCF level `N`/`pyscf:N` (0-9), `orca:N` (ORCA 6.0.0's DefGrid 1-3), `psi4`, or a grid's full specification `{"kind": "spec", ...}`. `auto`: linus:3, for every calctype. |

## `jk`

The J/K approximation.

In place of the group, a shorthand: `jk: <exact | incore | df | rij_snk | rij_cgk>`.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `jk.aux` | `"auto"` | common | energy, gradient, hessian | The auxiliary basis of `df` and of the J of `rij_snk` and `rij_cgk`. `auto`: def2-universal-jkfit for every calctype (df, rij\_cgk); def2-universal-jfit (rij\_snk). `"a\\|b"` is a composite: each element from the first set that has it (`cc-pvtz-jkfit\\|def2-universal-jkfit`: cc-pVTZ-jkfit's smaller RI error in frequencies, def2-universal-jkfit for the elements cc-pVTZ-jkfit lacks). |
| `jk.df_long_range` | `"auto"` | expert | energy, gradient, hessian | Long-range exchange of range-separated hybrids with `df`: `stored` (B and the long-range tensor in memory) or `one_sided` (the exchange operator's fitted coefficients, raw Coulomb integrals of the other side per build, J integral-direct). `auto`: stored when both fit the budget. |
| `jk.df_storage` | `"auto"` | expert | energy, gradient, hessian | Storage format of `df`'s three-index exchange tensor: `f64`, or the compressed `f48` (relative error at most 9e-13), `f40` (2e-10), `f32` (6e-8). `auto`: f64; a memory budget too small for it is a `host_memory` error that names the `memory_gib` needed (the compressed formats only when set, so memory never changes the arithmetic). |
| `jk.exact_storage` | `"auto"` | expert | energy, gradient, hessian | Where `exact` keeps its integrals: `direct` (recomputed in every Fock build) or `incore` (all held in memory: tiny systems and tests; on the CPU, also with a GPU). `auto`: direct. |
| `jk.grid_switch` | `0.001` | expert | energy, gradient, hessian | The seminumerical exchange moves to its next (finer) grid once max\|F\_ai\| is below this. |
| `jk.grid_switch_shift` | `true` | dev | energy, gradient, hessian | At a grid switch, shift the DIIS subspace's Fock matrices by the change of the exchange matrix. |
| `jk.incremental` | `true` | expert | energy, gradient, hessian | Incremental Fock builds (from the change of the density) for integral-direct exact J/K and the seminumerical exchange. |
| `jk.incremental_reset` | `20` | expert | energy, gradient, hessian | A full rebuild after this many incremental builds. |
| `jk.k_grid` | `"auto"` | expert | energy, gradient, hessian | The grid of `rij_snk`'s seminumerical exchange: `cosx:N` (ORCA-like COSX grids of DefGrid N), `gridx:A,B,C` (COSX grid levels of the first and last SCF iterations and the final energy) or any grid. `auto`: `cosx:2`. For `rij_cgk` one grid: `gridx:N` (one COSX grid level) or any single grid; `auto`: `gridx:2`. |
| `jk.kind` | `"df"` | common | energy, gradient, hessian | The approximation: `df` (density fitting of J and K with the calculation's auxiliary basis, `aux`; synonyms `ri`, `rijk`), `exact` four-center integrals, `rij_snk` (density-fitted J with seminumerical K, ORCA's RIJCOSX; synonym `rijcosx`) or `rij_cgk` (density-fitted J with compensated grid-based K: exact exchange of the SAD densities, the rest on the grid `k_grid` with a symmetric overlap fit; energies and gradients). Unset on a GPU (no `jk` setting given), a hybrid or Hartree-Fock whose DF tensors fit neither the card (`device_memory_gib`, else 95 % of its memory) nor host memory (`memory_gib`, else the machine's) runs the device's integral-direct `exact` instead of being refused, where it fits the card and every given setting takes effect with it ([gpu.md](<https://linus.docs.afh.org/0.1/gpu/index.md>); `resolved.reasons["jk.kind"]`). |
| `jk.screening` | `1e-12` | expert | energy, gradient, hessian | Screening threshold of the exact four-center integrals (derivatives use at most 1e-12). |

## `output`

Optional outputs.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `output.core_hamiltonian` | `false` | expert | energy, gradient, hessian | The core Hamiltonian in the result (`core_hamiltonian`, nbf x nbf): the kinetic energy, the nuclei's attraction with their effective charges and the ECPs, whose trace with the total density is the energy's `one_electron` component. |
| `output.hamiltonian` | `false` | expert | energy, gradient, hessian | The Fock (Kohn-Sham) matrices of the SCF's last build in the result (`hamiltonian_alpha`/`_beta`, nbf x nbf), with the overlap: the operator of one full build at the last density, whose generalized eigenvectors are the returned orbitals (H C = S C diag(eps)). |
| `output.molden` | `"off"` | common | energy, gradient, hessian | A Molden file of the orbitals in the result (`files["orbitals.molden"]`; the CLI's `--molden FILE` writes it): `spherical` or `cartesian` functions, or `off`. |
| `output.orbitals` | `false` | common | energy, gradient, hessian | The MO coefficients in the result (`mo_coefficients_alpha`/`_beta`, nbf x nmo). |
| `output.overlap` | `false` | expert | energy, gradient, hessian | The overlap matrix S of the basis functions in the result (`overlap`, nbf x nbf). |
| `output.verbose` | `false` | common | energy, gradient, hessian | The progress lines of the SCF and of a Hessian's steps: on stderr from the command line, in the output's `logs` in process (Python), which never prints. |

## `precision`

The arithmetic.

In place of the group, a shorthand: `precision: <auto | fp64 | native | double | emulated | mixed>`.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `precision.fp32` | `"auto"` | expert | energy, gradient, hessian | Where FP32 arithmetic may run outside the SCF loop: `off` (nowhere: FP64 throughout, VV10's pair sums too) or `on` (also the GPU's XC gradient, CPKS kernel, Hessian XC and VV10 gradient products; an input error where no family on the device has an FP32 path, such as a Hartree-Fock gradient). `auto`: linus's validated uses (the single-precision exchange of large RI responses, the GPU's CPKS and VV10 kernels with it, VV10's pair sums in double-float). `off` is valid wherever a device runs. |
| `precision.fp64` | `"auto"` | expert | energy, gradient, hessian | How the GPU reaches FP64 accuracy in the density-fitted exchange GEMMs and fit: `native` (the FP64 units) or `emulated` (FP64 emulation on INT8 tensor cores; an input error where no family on the device can emulate, as with `jk: "exact"`, whose J/K is native FP64). `auto`: native on FP64-rich cards (A100, H100/H200) and the CPU, emulated on the others where an emulation runs on the device, else native (`resolved.settings` says which ran). `native` is valid wherever a device runs. |
| `precision.response` | `"auto"` | expert | hessian | The arithmetic of the RI response exchange (CPHF/CPKS): `fp32` or `fp64` (synonyms `single`, `double`). `auto`: as `fp32` says (with `off`, fp64; else single precision in large RI Hessians unless `response.tol` is below 1e-6; on the GPU, the card's rule, docs/gpu.md). |

## `response`

The response equations of Hessians.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `response.field_tol` | `1e-06` | expert | hessian | The max-abs residual of the electric-field CPHF/CPKS of IR intensities and the polarizability. |
| `response.iteration_aux` | `"auto"` | expert | hessian | The auxiliary basis of a cheaper J/K for the CPKS iterations of large RI Hessians: `none`, `main` (the main auxiliary basis) or a basis set. `auto`: two levels for a large single-precision response. |
| `response.tol` | `"auto"` | common | hessian | The max-abs residual of the Hessian's nuclear CPHF/CPKS (the Hessian's error is quadratic in it). `auto`: 1e-6, 1e-5 in two-level responses. |

## `scf`

The SCF.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `scf.adiis` | `false` | expert | energy, gradient, hessian | ADIIS while max\|\[F, D\]\| is above `adiis_until`, then DIIS. |
| `scf.adiis_until` | `0.01` | expert | energy, gradient, hessian | The orbital gradient below which ADIIS hands over to DIIS. |
| `scf.blowup_window` | `4` | expert | energy, gradient, hessian | Iterations in a row of a DIIS blow-up (the energy more than 1 Eh above the lowest visited, max\|F\_ai\| more than 10 times the smallest) after which the escalation starts (0: off). |
| `scf.convergence` | `"auto"` | common | energy, gradient, hessian | A preset of `e_tol` and `g_tol`: `loose` (1e-5, 1e-4), `normal` (1e-6, 1e-5), `tight` (1e-8, 5e-7), `verytight` (1e-9, 1e-8), `extreme` (1e-12, 1e-10) or `pyscf` (PySCF's defaults, on PySCF's gradient norm). `auto`: tight for energies, 1e-9 and 1e-7 for gradients, 1e-9 and 1e-9 for Hessians. The presets are absolute: one looser than the calculation's default in a threshold warns (`convergence_looser_than_default`; `tight` loosens a gradient, only `extreme` tightens a Hessian). |
| `scf.damping` | `0.0` | expert | energy, gradient, hessian | Fock damping F = (1 - d) F + d F\_previous while max\|F\_ai\| is above `damping_until` (in \[0, 1)). |
| `scf.damping_until` | `0.0` | expert | energy, gradient, hessian | The orbital gradient below which damping stops. |
| `scf.diis_drop` | `"largest_error"` | expert | energy, gradient, hessian | Which entry leaves a full DIIS subspace: `largest_error` or `oldest`. |
| `scf.diis_space` | `10` | expert | energy, gradient, hessian | The size of the DIIS subspace. |
| `scf.diis_start` | `1` | expert | energy, gradient, hessian | The first iteration whose Fock matrix enters DIIS. |
| `scf.diis_unpin` | `10.0` | dev | energy, gradient, hessian | With `largest_error`: once a new entry's error exceeds this times the smallest, the subspace drops its oldest entries from then on (0: never). |
| `scf.e_tol` | `"auto"` | common | energy, gradient, hessian | The energy change between iterations below which the SCF may stop (overrides the preset's). `auto`: the preset's. |
| `scf.escalate` | `true` | expert | energy, gradient, hessian | An SCF whose DIIS stagnates (`stagnation_window`) or blows up (`blowup_window`), or that has spent 2/3 of `max_iter`, restarts once from the lowest-energy orbitals it visited, with quasi-Newton steps, for the rest of `max_iter`. |
| `scf.g_tol` | `"auto"` | common | energy, gradient, hessian | The orbital gradient max\|F\_ai\| below which the SCF may stop (PySCF's norm with the `pyscf` preset; overrides the preset's). `auto`: the preset's. |
| `scf.guess` | `"sad"` | common | energy, gradient, hessian | The initial guess: `sad` (superposition of atomic densities) or `core`. |
| `scf.level_shift` | `0.25` | expert | energy, gradient, hessian | The level shift of the virtual orbitals while max\|F\_ai\| is above `level_shift_until`. |
| `scf.level_shift_until` | `0.01` | expert | energy, gradient, hessian | The orbital gradient below which the level shift stops. |
| `scf.lindep` | `1e-08` | expert | energy, gradient, hessian | Canonical orthogonalization: overlap eigenvalues at or below this (absolute) drop their functions; fewer orbitals left than occupied ones is an input error (in (0, 1)). |
| `scf.max_iter` | `288` | common | energy, gradient, hessian | Iterations at most: the SCF's whole budget, the escalation's included. One Fock build each; an escalation's Newton step (`newton_window`) is one iteration with up to 20 more builds for its Hessian-vector products. |
| `scf.newton_window` | `60` | expert | energy, gradient, hessian | Iterations of the escalation without a lower max\|F\_ai\| after which its steps are trust-region Newton steps on the exact orbital Hessian, for the rest of `max_iter` (0: off). Each such step is one iteration and takes up to 20 more Fock builds for its Hessian-vector products (counted in `scf.fock_builds`). |
| `scf.plateau_window` | `50` | expert | energy, gradient, hessian | An SCF that stayed on a plateau over this many iterations when its escalation comes due, or at `max_iter`, is accepted with the warning `loosely_converged` (`scf.outcome` `plateau`): over the window the energy's spread stays below 100 `e_tol` and the orbital gradient (max\|F\_ai\|, PySCF's norm with the `pyscf` preset) below min(1000 `g_tol`, 1e-6); under accuracy targets only when the estimates of its final orbital gradient meet them (0: off). |
| `scf.soscf` | `false` | expert | energy, gradient, hessian | Quasi-Newton orbital rotations (SOSCF) instead of DIIS once max\|F\_ai\| is below `soscf_from`. |
| `scf.soscf_from` | `0.0033` | expert | energy, gradient, hessian | The orbital gradient from which SOSCF takes over. |
| `scf.stability` | `"auto"` | common | energy, gradient, hessian | The stability of UHF/UKS determinants: `auto` (the probes below, and a full analysis with descent when one fires or the SCF looks like a saddle point), `off` (no probe or analysis) or `always` (a full analysis of every converged determinant). |
| `scf.stability_closed_gap` | `0.15` | expert | energy, gradient, hessian | The HOMO-LUMO gap below which the closed-shell probe runs. |
| `scf.stability_closed_probe` | `"auto"` | expert | energy, gradient, hessian | Davidson products of the closed-shell probe of a converged RHF/RKS point whose HOMO-LUMO gap is below `stability_closed_gap` (towards a broken-symmetry UHF/UKS solution; a warning only, the result is unchanged; 0: off, else at least 2) per irrep searched, and one more for each vector of a degenerate start beyond the first (the pairs between degenerate orbitals). `auto`: 2 for Kohn-Sham DFT at a session's first geometry, none for Hartree-Fock. |
| `scf.stability_hessian_check` | `6` | expert | hessian | Davidson products per irrep of the check of the lowest orbital-Hessian eigenvalue before an open-shell Hessian: the stability probe of every converged point of its SCF runs with at least these (a negative mode is followed, as the probe's is; a degenerate solution, or a negative mode no step lowers, is flagged with a warning; 0: off, else at least 2), and one more for each vector of its start beyond the first (from 6 products on, the start is wide: the irrep's lowest pairs, the pairs between degenerate orbitals as vectors of their own). |
| `scf.stability_max` | `2` | expert | energy, gradient, hessian | Full stability analyses per SCF at most. |
| `scf.stability_probe` | `"auto"` | expert | energy, gradient, hessian | Davidson products of the open-shell probe of a converged UHF/UKS determinant per irrep searched (0: off, else at least 2; a negative mode starts the full analysis), and one more for each vector of a degenerate start beyond the first (the pairs between degenerate orbitals). `auto`: 2 at a session's first geometry, none at later ones unless the gap trigger fires. |
| `scf.stability_saddle_check` | `1e-09` | expert | energy, gradient, hessian | A converged UHF/UKS energy this far above the lowest one the SCF visited triggers a stability analysis (0: off). |
| `scf.stagnation_window` | `64` | expert | energy, gradient, hessian | Iterations without a new lowest energy after which the escalation starts (0: only at 2/3 of `max_iter`). |
| `scf.two_cycle` | `true` | expert | energy, gradient, hessian | When the energy cycles between two determinants, quasi-Newton steps replace DIIS (once per SCF). |

## `solvent`

The implicit solvent (absent: gas phase).

In place of the group, a shorthand: `solvent: <solvent name | permittivity>`.

| Setting | Default | Tier | Applies to | Meaning |
| --- | --- | --- | --- | --- |
| `solvent.cds_contact_smoothing` | `"auto"` | expert | energy, gradient, hessian | SMD: the window over which new sphere contacts of the CDS surface area are smoothed. `auto`: 0 (the exact area) for single points, 0.1 for gradients and Hessians. |
| `solvent.cosmo_x` | `0.5` | expert | energy, gradient, hessian | COSMO's x in f = (eps - 1) / (eps + x). |
| `solvent.df` | `false` | expert | energy, gradient, hessian | The density-fitted PCM: the surface terms through the auxiliary basis of the density-fitted J (about up to 4% of the electrostatic solvation energy; no Hessians or response properties). |
| `solvent.discretization` | `"auto"` | expert | energy, gradient, hessian | The switching of the surface: `swig` or `iswig`. `auto`: by the preset (pyscf swig, orca iswig). |
| `solvent.eps` | `null` | common | energy, gradient, hessian | The static permittivity (overrides the named solvent's; at least 1). |
| `solvent.incremental` | `true` | expert | energy, gradient, hessian | The predicted mode's passes on the changes of the density and the charges. |
| `solvent.lebedev` | `"auto"` | expert | energy, gradient, hessian | Lebedev points per sphere. `auto`: 302 (SMD 590) with the pyscf preset, by point density with orca. |
| `solvent.model` | `"cpcm"` | common | energy, gradient, hessian | The continuum model: `cpcm`, `cosmo`, `iefpcm`, `ssvpe` or `smd` (needs a solvent name with SMD descriptors). |
| `solvent.name` | `null` | common | energy, gradient, hessian | The solvent, by name (`linus.available_solvents()`, `linus --list-solvents`; the rest of the CRC table through `LINUS_SOLVENT_TABLE`): its permittivity and, for SMD, its descriptors. |
| `solvent.preset` | `"pyscf"` | expert | energy, gradient, hessian | The cavity and discretization defaults: `pyscf` (PySCF 2.15's pyscf.solvent.pcm) or `orca` (ORCA 6.0.0's C-PCM). |
| `solvent.r_probe` | `0.0` | expert | energy, gradient, hessian | A probe radius added to the scaled radii. |
| `solvent.radii` | `{}` | expert | energy, gradient, hessian | Per-element radii before scaling, by symbol or atomic number (`{"H": 1.2}`); they override the preset's table. |
| `solvent.radii_scale` | `"auto"` | expert | energy, gradient, hessian | The scale of the radii. `auto`: 1.2 (SMD 1.0). |
| `solvent.rys_gradient` | `"auto"` | dev | energy, gradient, hessian | Gradients: the surface-integral derivatives on the batched Rys kernels rather than the McMurchie-Davidson reference. `auto`: Rys in every SCF mode. |
| `solvent.scf_terms` | `"auto"` | expert | energy, gradient, hessian | How the SCF evaluates the surface terms: `exact` (two passes of exact integrals per iteration) or `predicted` (one fused pass with predicted charges; the same converged result). `auto`: predicted with density-fitted J, else exact. |
| `solvent.screening` | `1e-14` | expert | energy, gradient, hessian | The screening threshold of the surface-charge integrals. |
