# Python API

The functions and classes of the `linus` package, from their docstrings. [Python](<https://linus.docs.afh.org/0.1/python/index.md>) explains how they fit together; [Settings](<https://linus.docs.afh.org/0.1/reference/settings/index.md>) lists what goes in `keywords`.

## Calculations

### compute

```
compute(inp: ProgramInput, ctx: Any = None) -> ProgramOutput[ProgramInput, SinglePointData]
```

One calculation: a `qcdata.ProgramInput` (program `linus`) in this process, as a `qcdata.ProgramOutput`. The input's calctype is the only one declared, so a setting of another calctype is an error (D41), as in the CLI.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The input; `inp.given.wavefunction.orbitals` start the SCF. | *required* |
| `ctx` | `Any` | A runner's grant (`apply_grant`); None: a direct call. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `ProgramOutput[ProgramInput, SinglePointData]` | The successful output. |

Raises:

| Type | Description |
| --- | --- |
| `LinusError` | The calculation failed or the input cannot run (a `qcdata.ProgramError` with the failed output in `output`: the error, the partial results, warnings, record and execution; decision 9). |
| `TypeError` | `inp` is not a ProgramInput. |

### Session

One molecule, model and set of settings at many geometries (see the module docs).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `inp` | `ProgramInput` | The program (`linus`), model (method and basis set), keywords (linus's settings tree: docs/cli.md, `linus --list-settings`), structure (atoms, charge, multiplicity, and the default geometry) and calctype (the default of a request). `inp.given.wavefunction.orbitals` start the default lineage (its other given fields are not used). | *required* |
| `calctypes` | `Iterable[CalcType \| str] \| None` | The calctypes the session may run, each with its lower derivatives (default: every one the method supports: energy, gradient and Hessian, less the derivatives the method lacks); a setting that applies to none of them is an input error here. | `None` |
| `ctx` | `Any` | The runner's grant (a qccompute `RunContext`: `threads`, `memory_gib`, `gpus`, `device_memory_gib`), applied by `apply_grant`; its `progress`: when it is not None, every calculation of the session reports its progress events there (docs/python.md, "Progress events"); and its `stop_requested()`, asked before each stage and between the SCF's and the responses' iterations: a calculation it stops fails with kind `stopped` and the results it reached (docs/python.md, "Stopping"). None: a direct call, the keywords alone. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `(InputError, UnsupportedError)` | The input cannot run (`qcdata.ProgramError`s; codes `unknown_key`, `not_applicable`, `no_effect`). |
| `TypeError` | `inp` is not a ProgramInput. |

#### program

```
program: str
```

The program's name, `linus`.

#### program\_version

```
program_version: str
```

linus's version.

#### input\_data

```
input_data: ProgramInput
```

The input the session was opened with: its atoms, model, keywords and defaults (the geometry and calctype of a request that gives none).

#### closed

```
closed: bool
```

Whether the session is closed (by `close`, or after an internal error).

#### compute

```
compute(positions: ArrayLike | None = None, calctype: CalcType | str | None = None, *, accuracy: Accuracy | float | None = None, lineage: Lineage = None, outputs: Iterable[str] = (), seed: Iterable[Lineage] = (), commit: bool = True) -> Frame
```

Evaluate one geometry.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `positions` | `ArrayLike \| None` | Atomic positions (bohr), n\_atoms x 3; None: the input's. | `None` |
| `calctype` | `CalcType \| str \| None` | `energy`, `gradient` or `hessian`; None: the input's. | `None` |
| `accuracy` | `Accuracy \| float \| None` | This request's accuracy targets (`qcdata.Accuracy`; a bare number targets the calctype's highest derivative), replacing the input's `accuracy`; linus turns them into its thresholds and records `record["accuracy"]`. | `None` |
| `lineage` | `Lineage` | The chain this request continues (any JSON value; None: the default). | `None` |
| `outputs` | `Iterable[str]` | Optional outputs (`OUTPUTS`). | `()` |
| `seed` | `Iterable[Lineage]` | Lineages to start from, in order, when `lineage` has no state yet. | `()` |
| `commit` | `bool` | Whether a success becomes `lineage`'s state. | `True` |

Returns:

| Type | Description |
| --- | --- |
| `Frame` | The frame: the structure evaluated, its results, warnings, record and execution. |

Raises:

| Type | Description |
| --- | --- |
| `LinusError` | The request failed (a `qcdata.ProgramError`; `frame` has the partial results and the record). The session and every lineage stay as they were. |

#### compute\_many

```
compute_many(requests: Sequence[Request | Mapping[str, Any]]) -> list[Frame]
```

Evaluate many requests in list order, each reading its lineage as the requests before it left it. Every request runs; then failures raise together (decision 9).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `requests` | `Sequence[Request \| Mapping[str, Any]]` | `qcdata.Request` objects, or mappings of their fields. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `list[Frame]` | One frame per request, in order, when all succeeded. |

Raises:

| Type | Description |
| --- | --- |
| `ProgramErrors` | Some requests failed: one `LinusError` per failed request (with its failed frame), and `results`, every request's frame in order (the successful ones too). |

#### reset

```
reset(lineage: Lineage = ...) -> None
```

Forget a lineage's state (None: the default lineage); omitted: every lineage.

#### lineages

```
lineages() -> list[Lineage]
```

The lineages with a state (their JSON values).

#### plan

```
plan(calctype: CalcType | str | None = None) -> dict[str, Any]
```

What a request will do, decided before it runs (qccompute's Plan, as a plain dict).

- `resolved`: the settings and why each `auto` took its value; `deferred` lists the settings left `auto` because the run decides them (the DF tensors' storage from the free memory at the SCF's start);
- `resources`: estimates of its peak host memory (`memory_gib`) and, with a device, of its device memory (`gpus`, `device_memory_gib`); no threads, which the runner gives (qc\* decision 16);
- `warnings`;
- `record`: linus's plan (`linus --plan`, docs/cli.md "Plan"): where each family of kernels runs, in which arithmetic, the memory plan, the sizes, the responses, and `estimates`: peak host memory, device memory and the threads it uses well, each with its error band (the largest relative error over the cases it was fitted on).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `calctype` | `CalcType \| str \| None` | The request's calctype; None: the session's highest. | `None` |

#### close

```
close() -> None
```

Free the session's engine: its threads, memory and device.

## Settings

### settings\_schema

```
settings_schema(calctype: str | None = None) -> dict[str, Any]
```

The JSON Schema (draft 2020-12) of linus's settings (qcdata's `keywords`, a JSON request's settings), with `x-tier`, `x-concern`, `x-unit` and `x-applies-to` on every key; with `calctype` (`"energy"`, `"gradient"`, `"hessian"`) only the settings that can apply to it. `linus.settings.Settings` types the same tree for editors.

### default\_options

```
default_options() -> dict[str, Any]
```

Every setting at its default (`"auto"` where the calculation decides), as a dict.

### normalize\_options

```
normalize_options(options: dict[str, Any]) -> dict[str, Any]
```

The settings given, as the library reads them: canonical keys and values, shorthands expanded (`{"jk": "rijcosx"}` -\> `{"jk": {"kind": "rij_snk"}}`, `"b3lyp-d3bj"` -\> method `b3lyp` with dispersion `d3bj`), checked; raises `InputError` for bad ones.

### capabilities

```
capabilities() -> list[str]
```

Calculation types this build can do (energy, gradient, hessian).

## Basis sets, functionals and solvents

### available\_functionals

```
available_functionals() -> list[str]
```

Functional names linus defines (libxc names, such as `"gga_x_pbe + gga_c_pbe"`, and mixtures, such as `"0.5*b3lyp + 0.5*hf"`, work too). A dispersion suffix (`b3lyp-d3bj`) or the `dispersion` option adds D3(BJ) or D4.

### available\_basis\_sets

```
available_basis_sets(basis_dir: str | PathLike[str] | Sequence[str | PathLike[str]] | None = None) -> list[str]
```

Names of the basis sets (orbital and auxiliary) on the basis set search path (`basis_search_path`), sorted.

### basis\_search\_path

```
basis_search_path(basis_dir: str | PathLike[str] | Sequence[str | PathLike[str]] | None = None) -> list[Path]
```

Where basis sets are read from, in order: `basis_dir` (a directory or a list; the `basis_dir` option), `$LINUS_BASIS_DIR` (directories separated as in `PATH`), the source tree of a development build, and the sets shipped with the package. A basis set is read from the first directory that has its file.

### basis\_file

```
basis_file(name: str, basis_dir: str | PathLike[str] | Sequence[str | PathLike[str]] | None = None) -> Path | None
```

The Basis Set Exchange JSON file of basis set `name` on the search path (`basis_search_path`), or None.

### available\_solvents

```
available_solvents() -> list[tuple[str, float, bool]]
```

The shipped solvent database: (name, dielectric constant at 298.15 K, has SMD descriptors). The other liquids of the CRC table resolve by name through `solvent_table()`.

### solvent\_table

```
solvent_table() -> Path | None
```

The full CRC permittivity table that solvent names outside the shipped table resolve through: `$LINUS_SOLVENT_TABLE`, else qcref's where it is installed; None without one.

## Errors

### LinusError

Bases: `ProgramError`, `RuntimeError`

A linus calculation failed (also a `qcdata.ProgramError` and a RuntimeError).

#### code

```
code: str | None
```

The error's code (`error.code`): every error linus raises has one.

### InputError

Bases: `LinusError`, `ValueError`

Settings or a molecule linus cannot run as given (also a ValueError).

### UnsupportedError

Bases: `LinusError`, `NotImplementedError`

A valid request for something linus does not implement (also a NotImplementedError).

### ConvergenceError

Bases: `LinusError`

An SCF or a response did not converge; `failure` has its history.

### NumericalError

Bases: `LinusError`, `ArithmeticError`

A numerical failure: non-finite energies, singular matrices (also an ArithmeticError).

### ResourceError

Bases: `LinusError`, `MemoryError`

Not enough memory for the request as set up (also a MemoryError).

### BackendError

Bases: `LinusError`

The GPU backend failed: no usable device for backend gpu, or a device error in a calculation (code `device_lost` when it poisoned the CUDA context).

## Build information

### GPU\_BUILD

```
GPU_BUILD: bool = False
```

Returns True when the argument is true, False otherwise. The builtins True and False are the only two instances of the class bool. The class bool is a subclass of the class int, and cannot be subclassed.

### NUMERICS\_EPOCH

```
NUMERICS_EPOCH: int = 19
```

int(\[x\]) -\> integer int(x, base=10) -\> integer

Convert a number or string to an integer, or return 0 if no arguments are given. If x is a number, return x.**int**(). For floating-point numbers, this truncates towards zero.

If x is not a number or if base is given, then x must be a string, bytes, or bytearray instance representing an integer literal in the given base. The literal can be preceded by '+' or '-' and be surrounded by whitespace. The base defaults to 10. Valid bases are 0 and 2-36. Base 0 means to interpret the base from the string as an integer iteral.

> > > int('0b100', base=0) 4

## Vibrational analysis: `linus.vib`

Harmonic vibrational analysis and thermochemistry of any Cartesian Hessian, as qcdata's `VibrationalAnalysis` and `Thermochemistry` (computed by the Rust `linus::vib`).

A `hessian` request carries its analysis (the settings group `freq`; there is no separate frequencies calculation): `frame.results.vibrational_analysis` and `frame.results.thermochemistry`. These functions analyse a Hessian from anywhere:

```
>>> va = linus.vib.harmonic_analysis(numbers, positions, hessian)               # any program's Hessian
>>> va.frequencies, va.n_imaginary(), va.normal_modes_cartesian.shape          # cm^-1, (nmodes, natoms, 3)
>>> th = linus.vib.thermochemistry(va, energy, multiplicity=1, temperature=[298.15, 310.15])
>>> th[0].zero_point_energy, th[0].total.gibbs, th[0].gibbs_correction          # Eh
```

Units: Eh, bohr, u, cm^-1 (frequencies, rotational constants), mdyn/Å (force constants), km/mol (IR intensities), K, Pa, Eh/K (entropies, heat capacities). Conventions: the Rust module `linus::vib` (crates/linus-vib/src/lib.rs and thermo.rs).

The keyword arguments are the keys of the `freq` settings (`linus --list-settings freq`). Of the analysis: `mass_table` (`"isotope"`: most abundant isotope, default; `"average"`: standard atomic weights as ORCA), `masses` (all atoms, u), `isotopes` (`[(atom, mass), ...]`), `projection` (`"translations_rotations"` default, `"translations"`, `"none"`), `symmetry_number` (default: detected), `symmetry_tol` (bohr, 0.01), `codata` (`"codata2022"` default, `"codata2014"`). Of the thermochemistry: `thermo` (`"rrho"` default, `"qrrho"` Grimme entropy, `"qrrho-hg"` plus Head-Gordon enthalpy, `"quasiharmonic"` Truhlar), `temperature` (K, 298.15; a list gives one thermochemistry per temperature), `pressure` (Pa, 101325), `concentration` (mol/L, standard state instead), `rotor_cutoff` (cm^-1, qrrho models), `raise_below` (cm^-1, quasiharmonic), `qrrho_alpha` (4), `qrrho_bav` (kg m², 1e-44), `imaginary_as_real` (cm^-1), `scale`, `electronic_degeneracy`, `codata`. A setting that cannot take effect (`rotor_cutoff` with `thermo="rrho"`) is an `InputError`.

linus's analysis has more than qcdata's model holds (the eigenvalues, the detected symmetry number and its tolerance, the Hessian's asymmetry, the analysis's warnings, per-mode thermochemistry): a frame keeps them in `record["vibrational_analysis"]` and `record["thermochemistry"]`.

### analysis\_model

```
analysis_model(d: Mapping[str, Any], dipole_derivatives: ArrayLike | None = None) -> VibrationalAnalysis
```

linus's harmonic analysis (the library's dict; its field names are qcdata's where qcdata has the field) as qcdata's model, with the dipole derivatives (3N x 3) of an IR run.

### analysis\_record

```
analysis_record(d: Mapping[str, Any]) -> dict[str, Any]
```

What linus's analysis has beyond qcdata's model (`eigenvalues`, `codata`, `center_of_mass`, `principal_axes`, `rotational_constants_ghz`, `detected_symmetry_number`, `symmetry_tol`, `max_deviation`, `hessian_asymmetry`, `warnings`, `n_imaginary`): a frame's `record["vibrational_analysis"]`.

### thermochemistry\_model

```
thermochemistry_model(t: Mapping[str, Any]) -> Thermochemistry
```

One of linus's thermochemistry entries (the library's dict) as qcdata's model.

### thermochemistry\_record

```
thermochemistry_record(t: Mapping[str, Any]) -> dict[str, Any]
```

What one of linus's thermochemistry entries has beyond qcdata's model (`modes`, `low_frequencies`, `energy_0k`, `mass`, `warnings`, the corrections): an entry of a frame's `record["thermochemistry"]`.

### harmonic\_analysis

```
harmonic_analysis(numbers: Sequence[int | str], positions_bohr: ArrayLike, hessian: ArrayLike, dipole_derivatives: ArrayLike | None = None, **freq: Any) -> VibrationalAnalysis
```

Harmonic analysis of a Cartesian Hessian ((3N, 3N) or (N, N, 3, 3) as PySCF's, Eh/bohr²) of atoms `numbers` (atomic numbers or symbols) at `positions_bohr` (N x 3), as qcdata's `VibrationalAnalysis`. `dipole_derivatives` (3N x 3) add IR intensities. Keyword arguments: the analysis's `freq` settings (see the module docs).

### thermochemistry

```
thermochemistry(analysis: VibrationalAnalysis, energy: float, multiplicity: int = 1, **freq: Any) -> list[Thermochemistry]
```

Ideal-gas thermochemistry of a harmonic analysis (any program's `VibrationalAnalysis` with its masses, frequencies, external flags, rotor type, moments of inertia and symmetry number) at electronic energy `energy` (Eh): one `Thermochemistry` per temperature (`temperature` may be a list). Keyword arguments: the thermochemistry's `freq` settings (see the module docs); `codata` names the constants (default CODATA 2022).

### atomic\_mass

```
atomic_mass(z: int | str, table: str = 'isotope') -> float
```

Default mass (u) of an element: `"isotope"` (most abundant) or `"average"`.
