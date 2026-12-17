# Timings

Every result carries the wall-clock seconds of the phases of the calculation: `timings` in the command line's JSON, `out.execution.timings` in Python (a dict), `Report::timings` in Rust. This page lists every key, the stage that emits it, which key contains it, and how the two-electron keys split into J (Coulomb) and K (exchange).

- **Unit**: wall-clock seconds, summed over every time a phase ran in the call (an SCF's `jk` is the sum over its iterations). Only seconds are here: sizes, counts and memory marks are in `resources` (Python: `out.record["sizes"]`; [cli.md](<https://linus.docs.afh.org/0.1/cli/index.md#result>) gives their units).
- **Stages**: `total` is the whole call. Its stages are `checks` (what the request needs, checked before any work), `energy` (the SCF: setup, iterations and final energy), `gradient`, `hessian` (the Hessian's own terms, after its gradient), `polarizability` (with `freq.ir`: the electric-field response) and `dipole`; the rest of `total` is the result's assembly, the harmonic analysis and the thermochemistry. A gradient run has `checks`, `energy` and `gradient`; a Hessian run `checks`, `energy`, `gradient` and `hessian`.
- **Keys present** depend on what ran: a key is absent when its phase did not run (no `xc` for Hartree-Fock, no `pcm_*` in the gas phase, no `grad_*` in an energy run). Tools reading the timings should treat a missing key as zero.

## How the keys nest

A key's name says where its time goes:

1. **A key that extends another by `_part` is a part of it.** `hess_cphf_jk` is inside `hess_cphf`, `grad_2e_shared_mo_ints` inside `grad_2e_shared_mo`. The parts of a key never overlap, so they sum to at most the key; the rest of the key is work between its timed parts.
2. **The stage prefixes**: `grad_*` keys are parts of `gradient`, `hess_*` of `hessian`, `pol_*` of `polarizability`; keys without these prefixes are parts of `energy` (the column *part of* below names the key for those whose name does not extend another).
3. **J/K keys** (`jk`, `grad_2e`, `hess_2e`, `hess_cphf_jk`, `pol_cphf_jk`) have exactly three parts that sum to them: `<key>_j`, the seconds of J alone, `<key>_k`, of K alone, and `<key>_shared`, the rest (one pass that makes both, and the setup, transfers and sums the two share). A phase of such a key is placed under the part it belongs to (`grad_2e_j_gamma`, `hess_cphf_jk_k_ints`, `hess_2e_shared_mo`).

On the CPU both rules hold to the clock's resolution (the test `crates/linus/tests/timings_doc.rs` checks them and that this page lists every key). On the GPU backend some work runs side by side, so the parts of these keys can sum to more than the key: `energy` (the host's setup, `one_electron`, `grid`, runs beside the device's `setup_jk`), `setup_jk` of `rij_cgk` (its `setup_jk_k0` on the host beside the device's setup), `gradient` (the device's terms beside the host's one-electron pass) and `hessian` (the same for its explicit terms). Device phases (the keys marked *device* below, and the device engines' setup phases such as `grad_2e_shared_setup_*`) are the engines' own records, from events on the device's stream, which can overlap each other and the host's work around them. The J/K parts (`_j`, `_k`, `_shared`) sum to their key on every backend.

## J and K per J/K kind and stage

J and K are timed apart where they are separate code paths, around whole J or K builds (no timer inside a loop over integrals or grid points); where one pass makes both, its time is `_shared` and never split by guess. A pass that computes only J (pure functionals) counts as J, one that computes only K as K.

| stage, key | `df` | `exact` | `rij_snk` | `rij_cgk` |
| --- | --- | --- | --- | --- |
| SCF, `jk` (CPU) | separate: J from the fitted densities, K from the occupied orbitals' factors (range-separated hybrids: a K and b K\_LR in one pass, K) | shared: one integral-direct pass digests each quartet into J and K (`jk.exact_storage: incore`: separate contractions, J and K) | separate builders: RI-J (J), COSX (K) | separate builders: RI-J (J), compensated grid-K (K) |
| SCF, `jk` (GPU) | one device pass over the tensor's blocks: J's kernels (J), K's unpacking and products (K); uploads, streaming of a host tensor and downloads shared | separate device passes: J-engine (J), exchange (K) | (no device engine) | separate: device DF or memory-lean J (J), device grid-K (K) |
| gradient, `grad_2e` | shared with exchange (J's terms ride on the exchange's MO integrals and one derivative contraction); J without | HF and global hybrids: shared (one pass); range-separated hybrids: a J pass and an exchange pass | separate: RI-J gradient (J), COSX gradient with its grid (K) | separate: RI-J gradient (J), grid-K gradient with its setup (K) |
| gradient, `grad_2e` (GPU) | one fused device pass: shared (J without exchange); its setup likewise | the J-engine's and the exchange's derivative passes (device times): J, K; the setup shared | (CPU) | (CPU) |
| Hessian, `hess_2e` | HF and global hybrids: one call of both, its `j1` (M^x) J, its `k1`, `cross` and H-bar (`hbar_ints`, `hbar_solve`) K, the rest shared; range-separated hybrids: a Coulomb call (J) and two exchange calls (K); pure functionals: J | HF and global hybrids: shared (one pass for the second derivatives, one for J^x/K^x); range-separated hybrids: separate J and exchange passes | (no Hessians) | (no Hessians) |
| Hessian, `hess_2e` (GPU) | per call as the CPU's, a call of both all shared | (CPU) |  |  |
| CPHF/CPKS, `hess_cphf_jk`, `pol_cphf_jk` | J from the fitted densities (J); exchange term 1, integral-direct (K: `k_ints`, `k_gemm`, `k_acc`); the occupied-space check and exchange term 2, which also makes J's fitted densities, shared | shared: the products through the integral-direct J/K (one pass) |  |  |
| CPHF/CPKS (GPU) | J's kernels (J: `j_device`); K's unpacking, products, contraction and stored operator (K); transfers shared | (CPU) |  |  |

An `rij_snk` energy's exchange has one more part outside `jk`: `k_final`, the exchange energy on the final COSX grid. The SCF's K time of such a run is `jk_k` plus `k_final`.

## Keys

### The whole call

| key | part of | when | what |
| --- | --- | --- | --- |
| `total` |  | always | the whole call |
| `checks` | `total` | always | the request's checks before any work: what the method can do, and the memory the calculation needs (the memory plan of its phases) against its limit; with a device, the kernel compiles that fit beside those needs. The memory plan builds the geometry's shell pairs and their Schwarz factors, which the SCF then takes (its `pairs` is then near zero) |
| `energy` | `total` | always | the SCF stage: setup, iterations, final energy |
| `gradient` | `total` | gradients, Hessians | the gradient stage |
| `hessian` | `total` | Hessians | the Hessian's own terms after its gradient: explicit second derivatives, CPHF/CPKS, assembly |
| `polarizability` | `total` | `freq.ir` | the electric-field CPHF/CPKS and the dipole derivatives' correction |
| `dipole` | `total` | always | the dipole moment of the result |

### Energy (the SCF stage)

| key | part of | when | what |
| --- | --- | --- | --- |
| `pairs` | `energy` | always | the basis set's shell pairs |
| `guess` | `energy` | SAD guess | the starting densities |
| `one_electron` | `energy` | always | S, T and V |
| `one_electron_v_pack`, `one_electron_v_device` |  | GPU, large molecules | V on the device: packing its job, the device pass |
| `ecp` | `energy` | always (zero without ECPs) | the ECP matrix |
| `grid` | `energy` | DFT | the XC grid's build |
| `grid_partition`, `grid_batches` |  | grids partitioned on the device | of `grid`: the partition weights, the cutoff and batching |
| `nlc_grid` | `energy` | VV10 functionals | the NLC grid's build |
| `setup_jk` | `energy` | always | the setup of the SCF's J/K builders: DF metric and tensors, the exact J/K's plan, RI-J and grid-K |
| `setup_jk_direct_pack`, `setup_jk_direct_device` |  | GPU, `exact` | packing the integral-direct J/K's data, its device setup |
| `setup_jk_gridk`, `setup_jk_j`, `setup_jk_k0`, `setup_jk_k0_wait` |  | GPU, `rij_cgk` | the device grid-K engine, J's engine, K\[D0\] on the host beside them, the wait for it |
| `setup_jk_df_layout`, `setup_jk_df_pack`, `setup_jk_j_df_layout`, `setup_jk_j_df_pack` |  | GPU, memory-lean J | the DF layout and its packing |
| `setup_jk_jdirect_*`, `setup_jk_j_jdirect_*` |  | GPU, memory-lean J | its engine's setup phases (`records`, `records_upload`, `records_kernels`, `metric`, `metric_potrf`, `hermite`) |
| `setup_kernels` | `energy` | GPU | the device kernels the J/K setup queued, compiled after the setups |
| `setup_xc`, `setup_xc_functional` | `energy` | GPU, DFT | the device XC engine's setup; of it, the functional compiled and checked |
| `setup_vv10` | `energy` | GPU, VV10 functionals | the device VV10 engine's setup |
| `pcm_setup` | `energy` | solvent | the cavity surface and the PCM operator |
| `scf_total` | `energy` | always | the SCF iterations, with the stability analyses and probes |
| `scf_setup` | `scf_total` | GPU device loop | the device loop's setup |
| `orthogonalizer` | `scf_total` | always | X from S (on the device loop: part of `scf_setup`) |
| `jk` | `scf_total` | always | the SCF's J/K builds: full and incremental, and COSX's rebuild of K on its next grid |
| `jk_j`, `jk_k`, `jk_shared` |  | always | of `jk`: J alone, K alone, shared (the table above) |
| `jk_k_gridk_*` |  | GPU, `rij_cgk` | *device*: the grid-K engine's phases (`gemm_y`, `ymax`, `ints`, `gemm_k`), every build of the SCF |
| `jk_j_jdirect_*` |  | GPU, memory-lean J | *device*: the memory-lean J's phases (`gamma`, `fit`, `rows`), every build of the SCF |
| `xc` | `scf_total` | DFT | the XC potential and energy |
| `xc_vv10` |  | VV10 functionals | of `xc`: VV10's nonlocal term |
| `xc_vv10_pairs`, `xc_vv10_density`, `xc_vv10_vmat` |  | VV10 functionals | of `xc_vv10`: its pair sums, densities and potential matrices |
| `solvent` | `scf_total` | solvent | the reaction field's Fock term |
| `pcm_potential`, `pcm_solve`, `pcm_fock`, `pcm_predict`, `pcm_predicted_fock` | `solvent` | solvent | the PCM's electrostatic potential, its charges, its Fock matrix; the `predicted` mode's charge prediction and its potential and Fock matrix in one pass |
| `pcm_step`, `pcm_transfer` | `solvent` | GPU solvent | the device PCM's step and its host transfers |
| `fock` | `scf_total` | always | the Fock matrices from the terms, the energy and the orbital gradient |
| `diis` | `scf_total` | DIIS steps | the DIIS extrapolation (and its stored matrices' shift when COSX moves to its next grid) |
| `diag` | `scf_total` | always | diagonalization and new densities |
| `soscf`, `newton` | `scf_total` | `scf.soscf`, the escalation's Newton stage | second-order steps |
| `stability`, `closed_shell_probe`, `mode_check` | `scf_total` | open shells, probes, open-shell Hessians | the stability analyses, the closed-shell probe, the Hessian's zero-mode check |
| `k_final` | `energy` | `rij_snk` with a COSX grid scheme | the exchange energy on the final COSX grid |

### Gradient

| key | part of | when | what |
| --- | --- | --- | --- |
| `grad_pairs` | `gradient` | always | the derivative shell pairs |
| `grad_1e` | `gradient` | always | the one-electron terms (S, T, V, -W S^x) |
| `grad_1e_v_pack`, `grad_1e_v_device` |  | GPU, large molecules | V's term on the device |
| `grad_ecp` | `gradient` | always | the ECP terms |
| `grad_grid`, `grad_grid_partition`, `grad_grid_batches`, `grad_nlc_grid` | `gradient` | a grid built for the gradient | as `grid` |
| `grad_xc` | `gradient` | DFT | the XC gradient (with grid response) |
| `grad_xc_vv10` |  | VV10 functionals | of `grad_xc`: VV10's |
| `grad_xc_setup`, `grad_xc_setup_{functional,blocks,layout}`, `grad_xc_setup_layout_{blocks,screen,lists,plans}` |  | GPU, DFT | the device XC gradient's setup |
| `grad_xc_{colloc,density,functional,gemm,contract,grid_response}` |  | GPU, DFT | *device*: its phases |
| `grad_2e` | `gradient` | always | the two-electron gradient of the J/K kind |
| `grad_2e_j`, `grad_2e_k`, `grad_2e_shared` |  | always | of `grad_2e`: J alone, K alone, shared |
| `grad_2e_shared_mo`, `grad_2e_shared_mo_{metric,pairs,ints,half}` |  | `df` with exchange | the MO 3-center integrals (pass 1): the metric's factor and the plan, the pair layout, the integrals, the half-transformation |
| `grad_2e_shared_fit`, `grad_2e_shared_fit_2c` |  | `df` with exchange | the fit and the metric term; of it the 2-center derivatives |
| `grad_2e_shared_3c`, `grad_2e_shared_3c_{pairs,build_g,kernel,erf}` |  | `df` with exchange | the 3-center derivative contraction (pass 2) |
| `grad_2e_j_{gamma,fit,3c,2c}` |  | RI-J: `df` without exchange, `rij_snk`, `rij_cgk` | the RI-J gradient's phases |
| `grad_2e_k_grid`, `grad_2e_k_cosx`, `grad_2e_k_cosx_{setup,fit,fit_snum,fit_sgrad,main,pass2,dfit}` |  | `rij_snk` | the COSX gradient's grid and its phases |
| `grad_2e_k_setup` |  | `rij_cgk` with exchange | the grid-K builder's setup |
| `grad_2e_{shared,j}_setup`, `grad_2e_{shared,j}_setup_{wait,plan,builders,pack_ints,pack_derivs,metric,metric_host,metric_aux_pairs,upload,kernels,hermite}` |  | GPU, `df` | the device gradient's setup (shared, J's without exchange) and its phases |
| `grad_2e_{shared,j}_setup_{pack,device}` |  | GPU, `exact` | the device exact gradient's setup: packing, device |
| `grad_solvent` | `gradient` | solvent | the solvent's gradient |
| `grad_solvent_{ints,potential,surface,setup}`, `grad_solvent_ri_{setup,metric,gamma,3c,2c_points}` |  | solvent | its phases |

### Hessian

| key | part of | when | what |
| --- | --- | --- | --- |
| `hess_grid`, `hess_grid_partition`, `hess_grid_batches`, `hess_nlc_grid` | `hessian` | DFT | the grids the Hessian builds (the CPKS kernel's, `grid.kernel`) |
| `hess_pairs` | `hessian` | always | the second-derivative shell pairs |
| `hess_1e` | `hessian` | always | the one-electron second derivatives |
| `hess_fock_deriv` | `hessian` | always | the one-electron first-derivative matrices S^x, h^x |
| `hess_ecp` | `hessian` | always | the ECP terms |
| `hess_2e` | `hessian` | always | the explicit two-electron terms: second derivatives and F^x C of J and K |
| `hess_2e_j`, `hess_2e_k`, `hess_2e_shared` |  | always | of `hess_2e`: J alone, K alone, shared |
| `hess_2e_{j,k,shared}_{setup,mo,fit,metric,ints,rz,fock,cross,hbar_ints,hbar_solve,2nd_deriv,j1,k1}`, `hess_2e_{j,k,shared}_rz_{r,e,z,gram,t2}` |  | `df` | the density-fitted terms' phases, by the part of their call (the table above) |
| `hess_2e_{j,k,shared}_{deriv,pass1,solve,t2,2nd,2nd_2c,host}` |  | GPU, `df` | *device*: the device terms' phases (`2nd_2c`, `host`: the host's; where their stored intermediates do not all fit the device, `mo` and `fit` also form two of them again, and `pass1`, `rz` and `solve` move the rows of H kept in host memory) |
| `hess_xc` | `hessian` | DFT | the semilocal XC terms |
| `hess_xc_grid_response` |  | DFT with grid response | of `hess_xc`: the grid's first-order terms |
| `hess_xc_setup`, `hess_xc_{densities,functional,main,vc}` |  | GPU, DFT | the device XC terms' setup and phases |
| `hess_vv10` | `hessian` | VV10 functionals | VV10's terms with their ground state |
| `hess_vv10_{setup,device_setup,potential_terms,pairs,grid}` |  | VV10 functionals | its phases |
| `hess_solvent` | `hessian` | solvent | the solvent's terms |
| `hess_cphf` | `hessian` | always | the CPHF/CPKS: setup, right-hand sides, iterations, final products |
| `hess_cphf_setup` |  | always | the response J/K's and the CPKS kernel's setup |
| `hess_cphf_setup_jk`, `hess_cphf_setup_iter_jk`, `hess_cphf_setup_restore_jk` |  | `df` | of it: the density-fitted response J/K's setup; a two-level response's iteration J/K, and the main J/K's restore after it |
| `hess_cphf_setup_xc` |  | GPU, DFT | the device CPKS kernel's setup |
| `hess_cphf_jk` |  | always | the response J/K's products |
| `hess_cphf_jk_j`, `hess_cphf_jk_k`, `hess_cphf_jk_shared` |  | always | of `hess_cphf_jk`: J alone, K alone, shared |
| `hess_cphf_jk_k_{ints,gemm,acc}`, `hess_cphf_jk_{shared,j}_{occ_check,term2}` |  | `df` | the density-fitted response J/K's phases |
| `hess_cphf_jk_j_device`, `hess_cphf_jk_k_{unpack,gemm1,contract,operator,build_operator}`, `hess_cphf_jk_shared_{upload,stream,download}` |  | GPU, `df` | *device*: the device response J/K's phases |
| `hess_cphf_xc` |  | DFT | the CPKS kernel's products |
| `hess_cphf_xc_vv10`, `hess_cphf_xc_vv10_{pairs,grid}` |  | VV10 functionals | of `hess_cphf_xc`: VV10's kernel |
| `hess_cphf_solvent` |  | solvent | the reaction field's response |
| `hess_cphf_vo` |  | always | the MO transformations of the directions and products |
| `hess_cphf_solver`, `hess_cphf_solver_orth` |  | always | the subspace algebra; of it the orthonormalization |
| `hess_assemble` | `hessian` | always | the second-order assembly |
| `hess_dipole` | `hessian` | `freq.ir` | the dipole derivatives' explicit terms |

### Polarizability (`freq.ir`)

| key | part of | when | what |
| --- | --- | --- | --- |
| `pol_grid`, `pol_grid_partition`, `pol_grid_batches`, `pol_nlc_grid` | `polarizability` | a grid built for it | as `grid` |
| `pol_vv10_setup`, `pol_vv10_device_setup` | `polarizability` | VV10 functionals | VV10's response ground state |
| `pol_cphf` | `polarizability` | `freq.ir` | the electric-field CPHF/CPKS |
| `pol_cphf_setup`, `pol_cphf_setup_xc`, `pol_cphf_setup_jk` |  | as `hess_cphf_*` | as for the Hessian |
| `pol_cphf_jk`, `pol_cphf_jk_j`, `pol_cphf_jk_k`, `pol_cphf_jk_shared` |  | `freq.ir` | as for the Hessian |
| `pol_cphf_jk_k_{ints,gemm,acc}`, `pol_cphf_jk_{shared,j}_{occ_check,term2}` |  | `df` | as for the Hessian |
| `pol_cphf_jk_j_device`, `pol_cphf_jk_k_{unpack,gemm1,contract,operator,build_operator}`, `pol_cphf_jk_shared_{upload,stream,download}` |  | GPU, `df` | *device*: as for the Hessian |
| `pol_cphf_xc`, `pol_cphf_xc_vv10`, `pol_cphf_xc_vv10_{pairs,grid}` |  | DFT | as for the Hessian |
| `pol_cphf_xc_device`, `pol_cphf_xc_device_{upload,colloc,ground,pert_in,pointwise,pert_out,download}` |  | GPU, DFT | *device*: the device kernel's calls and their phases (their count: the resource `pol_cphf_xc_dev_calls`) |
| `pol_cphf_solvent`, `pol_cphf_vo`, `pol_cphf_solver`, `pol_cphf_solver_orth` |  | as `hess_cphf_*` | as for the Hessian |

Keys change only with a release; renamed keys are listed in [CHANGELOG.md](<https://github.com/atomsforhumanity/linus/blob/main/CHANGELOG.md>).
