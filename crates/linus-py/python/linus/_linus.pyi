"""Type stub of the compiled extension `linus._linus` (crates/linus-py/src/lib.rs, pyo3), which
the Python package `linus` wraps; written from its #[pyfunction]s and #[pyclass], and checked
against the built module by ``python -m mypy.stubtest linus._linus`` (CI). The CPU and GPU builds
have the same names.

Settings and requests go in as JSON text; results come back as dicts (numpy arrays for the
orbitals, AO matrices and the Hessian). Arrays going in are 2-D float64 numpy arrays (no
conversion: the Python layer makes them). Errors are the classes of `linus.errors`.
"""

from collections.abc import Callable, Sequence
from os import PathLike
from typing import Any, TypedDict, final

import numpy as np
import numpy.typing as npt

__all__ = [
    "__version__",
    "NUMERICS_EPOCH",
    "GPU_BUILD",
    "THREADS_USED_WELL",
    "Session",
    "capabilities",
    "device_lost",
    "default_options",
    "normalize_options",
    "settings_schema",
    "record_schema",
    "available_functionals",
    "available_solvents",
    "basis_search_path",
    "available_basis_sets",
    "find_basis_file",
    "set_package_basis_dir",
    "set_solvent_table",
    "solvent_table",
    "element_symbols",
    "harmonic_analysis",
    "thermochemistry",
    "atomic_mass",
]

# A 2-D float64 array, as the binding reads it (positions in bohr, n x 3; Hessians; orbitals)
_Matrix = npt.NDArray[np.float64]
# A directory or file, as pyo3 reads a PathBuf (os.fspath)
_Path = str | PathLike[str]
# An ECP term: (power of r, exponent, coefficient)
_EcpTerm = tuple[int, float, float]

__version__: str
"""linus's version (PEP 440)."""
NUMERICS_EPOCH: int
"""The numerics epoch: which arithmetic produced linus's results. Within an epoch a result is
bitwise the same on every release (at any thread count, and per device); a new epoch can move
them."""
GPU_BUILD: bool
"""Whether this build has the GPU backend: True in ``afh-linus-cuda13``, False in ``afh-linus``."""
THREADS_USED_WELL: int
"""The threads a calculation uses well (one CCD's 8 cores): linus's cap under a runner."""

class _Shell(TypedDict):
    atom: int
    l: int
    pure: bool
    exponents: list[float]
    coefficients: list[float]

class _EcpCenter(TypedDict):
    atom: int
    core_electrons: int
    local: list[_EcpTerm]
    semilocal: list[list[_EcpTerm]]

@final
class Session:
    def __new__(
        cls,
        numbers: Sequence[int],
        positions: _Matrix,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        options: str = "{}",
        calctypes: Sequence[str] | None = None,
        progress: Callable[[dict[str, Any]], object] | None = None,
        stop: Callable[[], object] | None = None,
    ) -> Session: ...
    @property
    def calctypes(self) -> list[str]: ...
    @property
    def closed(self) -> bool: ...
    @property
    def numbers(self) -> list[int]: ...
    @property
    def ecp_core_electrons(self) -> list[int]: ...
    @property
    def threads(self) -> int: ...
    @property
    def options(self) -> dict[str, Any]: ...
    def compute(self, positions: _Matrix | None, calctype: str, request: str = "{}") -> dict[str, Any]: ...
    def reset(self, lineage: str | None = None) -> None: ...
    def lineages(self) -> list[str]: ...
    def close(self) -> None: ...
    def plan(self, calctype: str) -> dict[str, Any]: ...
    def set_guess_orbitals(self, c_alpha: _Matrix, c_beta: _Matrix, restricted: bool = False) -> None: ...
    def basis_shells(self) -> list[_Shell]: ...
    def ecp_centers(self) -> list[_EcpCenter]: ...

def capabilities() -> list[str]: ...
def device_lost() -> bool: ...
def default_options() -> dict[str, Any]: ...
def normalize_options(options: object) -> dict[str, Any]: ...
def settings_schema(calctype: str | None = None) -> str: ...
def record_schema() -> str: ...
def available_functionals() -> list[str]: ...
def available_solvents() -> list[tuple[str, float, bool]]: ...
def basis_search_path(basis_dir: Sequence[_Path] | None = None) -> list[str]: ...
def available_basis_sets(path: Sequence[_Path]) -> list[str]: ...
def find_basis_file(name: str, path: Sequence[_Path]) -> str | None: ...
def set_package_basis_dir(dir: _Path) -> bool: ...
def set_solvent_table(path: _Path) -> bool: ...
def solvent_table() -> str | None: ...
def element_symbols() -> list[str]: ...
def harmonic_analysis(
    numbers: Sequence[int],
    positions: _Matrix,
    hessian: _Matrix,
    options: str = "{}",
    dipole_derivatives: _Matrix | None = None,
) -> dict[str, Any]: ...
def thermochemistry(
    analysis: dict[str, Any], energy: float, multiplicity: int = 1, options: str = "{}"
) -> list[dict[str, Any]]: ...
def atomic_mass(z: int, table: str = "isotope") -> float: ...
