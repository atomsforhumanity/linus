#!/usr/bin/env python3
"""A short tour of linus, a Hartree-Fock and DFT program.

    https://github.com/atomsforhumanity/linus        pip install afh-linus

The tour runs four calculations on one molecule and writes one page of results:

  1. a vibrational analysis: energy, gradient, analytic Hessian, frequencies, IR intensities,
     and the molecular orbitals (drawn on the page around the HOMO-LUMO gap)
  2. the single-point energy on N threads
  3. the same energy on 1 thread, to compare the two results bit for bit
  4. the energy in water (C-PCM implicit solvent)

It writes, into the current directory:

  linus_tour.html   the report: one self-contained file, open it in a browser
  linus_tour.json   the same data (a "summary" block comes first)
  <molecule>.xyz    the geometry of a built-in molecule, so that the code on the page runs as it is

Usage:

  python linus_tour.py                  caffeine, B3LYP-D3(BJ)/def2-SVP (about a minute on 8 cores)
  python linus_tour.py --quick          formamide instead of caffeine (a few seconds)
  python linus_tour.py --xyz mol.xyz    your own molecule (an XYZ file, coordinates in angstrom)
  python linus_tour.py --threads 4      the number of threads (default: all the physical cores available;
                                        on Apple silicon the performance cores)
  python linus_tour.py --help           the other options (--charge, --basis, --memory-gib, ...)

It needs only what `pip install afh-linus` installs: linus, qcdata and numpy.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time

TOUR_VERSION = "1.1"  # 1.1: the timing keys of linus 0.1.6 (J and K timed apart); all physical cores by default
EH_TO_KCAL = 627.5094740628974  # kcal/mol per Eh (CODATA 2022, as qcref.constants.HARTREE_TO_KCAL_PER_MOL)
AU_TO_DEBYE = 2.541746473  # debye per e*bohr
EH_TO_EV = 27.211386245988  # eV per Eh
BOHR_TO_ANGSTROM = 0.529177210544  # CODATA 2022, as qcdata
REPO = "https://github.com/atomsforhumanity/linus"
LINKS = {
    "repo": REPO,
    "usage": REPO + "/blob/main/docs/usage.md",
    "python": REPO + "/blob/main/docs/python.md",
    "timings": REPO + "/blob/main/docs/timings.md",
    "reproducibility": REPO + "/blob/main/docs/usage.md#10-reproducibility",
    "solvation": REPO + "/blob/main/docs/solvation.md",
    "gpu": REPO + "/blob/main/docs/gpu.md",
    "optimizations": REPO + "/blob/main/docs/usage.md#4-transition-states-and-geometry-optimizations",
    "limitations": REPO + "#limitations",
    "issues": REPO + "/issues",
    "discussions": REPO + "/discussions",
    "datasets": "https://github.com/atomsforhumanity/datasets",
}
THREEDMOL = {
    "src": "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.5.3/3Dmol-min.js",
    "integrity": "sha512-MvPSUXDx79leVqN1wGTdaRoGjRC8cqwxPvMmN5i1D7tYqcSIFR0QY4/oG3bP25C33UyiNfQ75hFKEPFKx8wK6Q==",
}

# The B3LYP-D3(BJ)/def2-SVP minimum of caffeine (angstrom): the geometry of the example in the
# linus publication, which gives it in bohr to four decimals.
CAFFEINE_XYZ = """24
caffeine, C8H10N4O2: B3LYP-D3(BJ)/def2-SVP minimum, coordinates in angstrom
O      0.40355054     2.59090454     0.00005292
O     -3.07795925    -0.41773249     0.00058209
N     -0.96400212    -1.29706626     0.00026459
N      2.25186070     0.12954258     0.00010584
N     -1.33797166     1.06211158     0.00026459
N      1.38840225    -1.94387957     0.00021167
C      0.87277197     0.26363609     0.00010584
C      0.38338889    -1.03253057     0.00015875
C      0.03153896     1.42692635     0.00010584
C     -1.87482194    -0.24024645     0.00037042
C      2.49501763    -1.20800574     0.00015875
C     -1.44042037    -2.67361494     0.00052918
C      3.21845579     1.21308584     0.00026459
C     -2.32832681     2.13671174     0.00047626
H      3.51056161    -1.60425363     0.00021167
H     -1.07137218    -3.20231589    -0.89071108
H     -2.53481176    -2.64747358     0.00058209
H     -1.07126635    -3.20199838     0.89198111
H      4.22918427     0.78408187     0.00005292
H      3.08356852     1.84518802    -0.88832978
H      3.08378019     1.84481759     0.88912355
H     -1.78390929     3.08621441    -0.00042334
H     -2.97032460     2.06119815     0.88944106
H     -2.97175338     2.06024563    -0.88737726
"""

# Formamide, optimized with qcopt and linus at B3LYP-D3(BJ)/def2-SVP (angstrom).
FORMAMIDE_XYZ = """6
formamide, CH3NO: B3LYP-D3(BJ)/def2-SVP minimum, coordinates in angstrom
N     -0.69222381    -0.01047520    -0.06497726
C      0.66204306     0.01926900     0.05936132
O      1.36127703     0.98656054    -0.13803041
H     -1.18266668     0.83249871    -0.34438094
H     -1.22156017    -0.85353603     0.11537960
H      1.07313057    -0.97431702     0.37264669
"""

DEFAULT_METHOD, DEFAULT_BASIS, QUICK_XYZ_BASIS = "b3lyp-d3bj", "def2-svp", "6-31g"
PRETTY = {
    "b3lyp-d3bj": "B3LYP-D3(BJ)", "b3lyp": "B3LYP", "pbe0": "PBE0", "pbe": "PBE", "hf": "HF",
    "wb97x-d3bj": "ωB97X-D3(BJ)", "wb97m-v": "ωB97M-V", "r2scan": "r²SCAN",
    "def2-svp": "def2-SVP", "def2-tzvp": "def2-TZVP", "def2-tzvpp": "def2-TZVPP", "def2-qzvp": "def2-QZVP",
    "6-31g": "6-31G", "6-31g*": "6-31G*", "sto-3g": "STO-3G", "cc-pvdz": "cc-pVDZ", "cc-pvtz": "cc-pVTZ",
}


def say(text: str = "") -> None:
    print(text, flush=True)


# ------------------------------------------------------------------------------- the machine


def physical_cores() -> tuple[int, int, int | None]:
    """(physical cores this process may use, logical CPUs it may use, all physical cores or None).

    It respects the CPU affinity of the process (taskset, a batch system) and a cgroup CPU
    quota (a container), so the tour never starts more threads than it was given cores. On
    Apple silicon the first number is the performance cores only, as in linus's own default
    (the efficiency cores slow a calculation that is spread over both kinds); the third number
    is then the machine's physical cores of both kinds, and None everywhere else.
    """
    total = None
    logical = os.cpu_count() or 1
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(logical))
    n = None
    if sys.platform.startswith("linux"):
        cores, known = set(), True
        for cpu in allowed:
            base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
            try:
                with open(base + "physical_package_id") as f, open(base + "core_id") as g:
                    cores.add((f.read().strip(), g.read().strip()))
            except OSError:
                known = False
                break
        n = len(cores) if known and cores else max(1, len(allowed) // 2)
        try:  # a container's CPU quota (cgroup v2)
            with open("/sys/fs/cgroup/cpu.max") as f:
                quota, period = f.read().split()[:2]
            if quota != "max":
                n = max(1, min(n, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    elif sys.platform == "darwin":
        found = {}
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):  # the performance cores (Apple silicon only); all cores
            try:
                found[key] = int(subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
        n = found.get("hw.perflevel0.physicalcpu") or found.get("hw.physicalcpu")
        if n and found.get("hw.physicalcpu", 0) > n:
            total = found["hw.physicalcpu"]
    if not n:
        n = max(1, len(allowed) // 2)
    return n, len(allowed), total


def cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith(("model name", "hardware")):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def nvidia_gpus() -> list[dict]:
    """NVIDIA GPUs that nvidia-smi reports (empty without one). Nothing is installed or changed."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.stdout.splitlines() if out.returncode == 0 else []:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            try:
                major = int(parts[1].split(".")[0])
            except ValueError:
                major = None
            try:
                mem = round(float(parts[2]) / 1024, 1) if len(parts) > 2 else None
            except ValueError:
                mem = None
            gpus.append({"name": parts[0], "driver": parts[1], "driver_major": major, "memory_gib": mem})
    return gpus


def cuda13_runtime_found() -> bool:
    """Whether the dynamic loader would find NVRTC 13 (one of the CUDA 13 libraries linus's GPU build loads)."""
    name = "libnvrtc.so.13"
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    if any(os.path.exists(os.path.join(d, name)) for d in dirs):
        return True
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=10).stdout
        return name in out
    except (OSError, subprocess.SubprocessError):
        return False


# ------------------------------------------------------------------------------- the molecule

COVALENT = {  # covalent radii in angstrom (Cordero et al. 2008), for drawing bonds only
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39,
    "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44,
    "Ba": 2.15, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Pb": 1.46, "Bi": 1.48,
}


def find_bonds(symbols, xyz) -> list[list[int]]:
    """Pairs of atoms closer than the sum of their covalent radii plus 0.4 angstrom (for drawing)."""
    import numpy as np

    n, bonds = len(symbols), []
    rad = [COVALENT.get(s, 1.4) for s in symbols]
    for i in range(n):
        for j in range(i + 1, n):
            if symbols[i] == "H" and symbols[j] == "H" and n > 2:
                continue
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if 0.4 < d < rad[i] + rad[j] + 0.4:
                bonds.append([i, j])
    return bonds


def display_frame(xyz):
    """Center and principal axes of the atoms: the page looks along the axis of least extent."""
    import numpy as np

    center = xyz.mean(axis=0)
    if len(xyz) < 2:
        return center, np.eye(3)
    _, _, vt = np.linalg.svd(xyz - center, full_matrices=True)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1.0
    return center, vt


def describe_modes(symbols, xyz, bonds, modes) -> list[dict]:
    """For each normal mode: the atoms that move most and the bond whose length changes most.

    These are plain geometric facts about the displacement vectors, not an assignment.
    """
    import numpy as np

    notes = []
    for d in modes:
        amp = np.linalg.norm(d, axis=1)
        top = float(amp.max()) or 1.0
        order = [int(i) for i in np.argsort(-amp)[:4] if amp[i] >= 0.6 * top]
        best = None
        for i, j in bonds:
            e = xyz[j] - xyz[i]
            dr = float(np.dot(d[j] - d[i], e / np.linalg.norm(e)))
            if best is None or abs(dr) > abs(best[2]):
                best = (i, j, dr)
        note = {"atoms": order}
        if best is not None and abs(best[2]) >= 0.6 * top:
            note["bond"] = [best[0], best[1]]
        notes.append(note)
    return notes


# ------------------------------------------------------------------------------- the orbitals
#
# linus writes the SCF orbitals as a Molden file (keyword output.molden). The reader and the grid
# evaluation below are adapted from the orbitals module of mepd, Atoms for Humanity's molecular
# design studio (MIT licence, copyright (c) 2026 Jan Estrada Pabon), reduced to what a Cartesian
# Molden file from linus needs: contraction coefficients of normalized primitives, and every
# Cartesian component normalized on its own.

_SHELL_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_CARTESIAN = {  # Molden's order of the Cartesian components of a shell, as powers of (x, y, z)
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
    3: [(3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0), (2, 0, 1), (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1)],
    4: [(4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1), (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3),
        (2, 2, 0), (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
}


def parse_molden(text: str) -> dict:
    """Atoms (bohr), shells and orbitals of a Cartesian Molden file.

    Returns {"atoms": [(Z, xyz)], "shells": [(atom, l, exponents, coefficients)],
    "orbitals": [{"energy", "spin", "occupation", "coefficients"}]}, the coefficients over the
    Cartesian functions in the file's order.
    """
    import numpy as np

    if re.search(r"^\s*\[(5D|5D7F|5D10F|7F|9G)\]", text, re.M | re.I):
        raise ValueError("this reader takes a Cartesian Molden file (output.molden: \"cartesian\")")
    atoms, shells, orbitals = [], [], []
    for section in re.split(r"^\s*\[", text, flags=re.M):
        head, _, body = section.partition("]")
        name, lines = head.strip().lower(), body.splitlines()
        if name == "atoms":
            scale = 1.0 / BOHR_TO_ANGSTROM if "angs" in lines[0].lower() else 1.0
            for line in lines[1:]:
                p = line.split()
                if len(p) >= 6:
                    atoms.append((int(p[2]), np.array([float(v) for v in p[3:6]]) * scale))
        elif name == "gto":
            i, atom = 1, None
            while i < len(lines):
                p = lines[i].split()
                i += 1
                if not p:
                    atom = None
                elif atom is None and p[0].isdigit():
                    atom = int(p[0]) - 1
                elif p[0].lower() in _SHELL_L:
                    n = int(p[1])
                    prim = np.array([[float(v.replace("D", "E")) for v in lines[i + k].split()[:2]] for k in range(n)])
                    shells.append((atom, _SHELL_L[p[0].lower()], prim[:, 0], prim[:, 1]))
                    i += n
        elif name == "mo":
            cur = None
            for line in lines:
                if "=" in line:
                    key, value = (v.strip() for v in line.split("=", 1))
                    key = key.lower()
                    if cur is None or key == "sym" or (key == "ene" and (cur["c"] or cur["energy"] is not None)):
                        cur = {"energy": None, "spin": "alpha", "occupation": 0.0, "c": {}}
                        orbitals.append(cur)
                    if key == "ene":
                        cur["energy"] = float(value.replace("D", "E"))
                    elif key == "spin":
                        cur["spin"] = value.lower()
                    elif key == "occup":
                        cur["occupation"] = float(value.replace("D", "E"))
                else:
                    p = line.split()
                    if len(p) == 2 and cur is not None:
                        cur["c"][int(p[0]) - 1] = float(p[1].replace("D", "E"))
    nbf = sum(len(_CARTESIAN[l]) for _, l, _, _ in shells)
    for orb in orbitals:
        c = np.zeros(nbf)
        for k, v in orb.pop("c").items():
            if k < nbf:
                c[k] = v
        orb["coefficients"] = c
    if not atoms or not shells or not orbitals:
        raise ValueError("the Molden file has no atoms, no basis set or no orbitals")
    return {"atoms": atoms, "shells": shells, "orbitals": orbitals}


def _double_factorial(n: int) -> int:
    return 1 if n <= 0 else n * _double_factorial(n - 2)


def evaluate_orbitals(mol: dict, coefficients, points):
    """The orbitals with these coefficient vectors at `points` (bohr, n x 3): an array (orbitals, n)."""
    import numpy as np

    C = np.atleast_2d(np.asarray(coefficients, dtype=float))
    pts = np.asarray(points, dtype=np.float32)
    out = np.zeros((len(C), len(pts)), dtype=np.float32)
    start = 0
    for atom, l, alphas, cs in mol["shells"]:
        comps = _CARTESIAN[l]
        w_all = C[:, start:start + len(comps)]
        start += len(comps)
        if not np.any(w_all):
            continue
        # contraction coefficients of primitives normalized as x^l exp(-a r^2)
        cn = cs * (2 * alphas / math.pi) ** 0.75 * (4 * alphas) ** (l / 2) / math.sqrt(_double_factorial(2 * l - 1))
        d = pts - np.asarray(mol["atoms"][atom][1], dtype=np.float32)
        r2 = np.einsum("ij,ij->i", d, d)
        keep = np.nonzero(r2 < 40.0 / alphas.min())[0]  # exp(-40): nothing is left beyond this
        if not len(keep):
            continue
        dk = d[keep]
        radial = np.exp(-np.outer(r2[keep], alphas.astype(np.float32))) @ cn.astype(np.float32)
        a2 = alphas[:, None] + alphas[None, :]
        angular = np.zeros((len(C), len(keep)), dtype=np.float32)
        for (lx, ly, lz), w in zip(comps, w_all.T):
            if not np.any(w):
                continue
            # <f|f> of the contracted component x^lx y^ly z^lz sum_k cn_k exp(-a_k r^2): it is given unit norm
            fac = _double_factorial(2 * lx - 1) * _double_factorial(2 * ly - 1) * _double_factorial(2 * lz - 1) / 2 ** l
            norm = float((np.outer(cn, cn) * fac * (math.pi / a2) ** 1.5 / a2 ** l).sum())
            part = np.ones(len(keep), dtype=np.float32)
            for axis, power in enumerate((lx, ly, lz)):
                if power:
                    part *= dk[:, axis] ** power
            angular += np.outer((w / math.sqrt(norm)).astype(np.float32), part)
        out[:, keep] += angular * radial
    return out


def orbital_grid(xyz_view, margin=5.0, spacing=0.3, max_points=48 ** 3):
    """(origin, spacing, (nx, ny, nz)) of a box around the atoms (bohr, in the page's viewing frame)."""
    lo, hi = xyz_view.min(axis=0) - margin, xyz_view.max(axis=0) + margin
    span = hi - lo
    h = max(spacing, (float(span.prod()) / max_points) ** (1.0 / 3.0))
    while True:
        n = tuple(int(math.ceil(s / h)) + 1 for s in span)
        if n[0] * n[1] * n[2] <= max_points:
            return lo, h, n
        h *= 1.02


def frontier_orbitals(molden_text: str, center, axes, below=1, above=1, levels=5) -> dict:
    """The orbitals around the HOMO-LUMO gap on a grid, with the checks the page reports.

    `center` (angstrom) and `axes` are the page's viewing frame (display_frame): the grid is a box
    along those axes, so the surfaces sit on the molecule as the page draws it.
    """
    import base64
    import numpy as np

    mol = parse_molden(molden_text)
    spins = sorted({o["spin"] for o in mol["orbitals"]})
    orbs = sorted((o for o in mol["orbitals"] if o["spin"] == spins[0]), key=lambda o: o["energy"])
    occupied = [i for i, o in enumerate(orbs) if o["occupation"] > 0.5]
    if not occupied:
        raise ValueError("no occupied orbitals")
    homo = occupied[-1]
    lumo = homo + 1 if homo + 1 < len(orbs) else None

    def name(i):
        if i <= homo:
            return "HOMO" if i == homo else f"HOMO−{homo - i}"
        return "LUMO" if i == lumo else f"LUMO+{i - lumo}"

    ladder = [{"index": i, "name": name(i), "energy_ev": orbs[i]["energy"] * EH_TO_EV, "occupation": orbs[i]["occupation"]}
              for i in range(max(0, homo - levels + 1), min(len(orbs), homo + levels + 1))]
    picks = [i for i in range(homo - below, homo + above + 2) if 0 <= i < len(orbs)]

    center_b, axes = np.asarray(center, dtype=float) / BOHR_TO_ANGSTROM, np.asarray(axes, dtype=float)
    atoms_view = np.array([(p - center_b) @ axes.T for _, p in mol["atoms"]])
    origin, h, n = orbital_grid(atoms_view)
    gx, gy, gz = (origin[k] + h * np.arange(n[k]) for k in range(3))
    view_pts = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    values = evaluate_orbitals(mol, [orbs[i]["coefficients"] for i in picks], view_pts @ axes + center_b).astype(float)

    dv = h ** 3
    overlap = (values @ values.T) * dv  # on the grid: 1 on the diagonal and 0 elsewhere, if all is right
    shown = []
    for k, i in enumerate(picks):
        v = values[k]
        top = float(np.abs(v).max()) or 1.0
        q = np.round(v / top * 32767.0).astype("<i2")
        shown.append({
            "index": i, "name": name(i), "energy_ev": orbs[i]["energy"] * EH_TO_EV, "occupation": orbs[i]["occupation"],
            "norm_on_grid": float(overlap[k, k]),
            "scale": top / 32767.0, "values_b64_int16": base64.b64encode(q.tobytes()).decode("ascii"),
        })
    off = overlap - np.diag(np.diag(overlap))
    kh, kl = (picks.index(homo), picks.index(lumo)) if lumo in picks else (None, None)
    return {
        "spin": spins[0] if len(spins) > 1 else None, "n_orbitals": len(orbs),
        "homo": homo, "lumo": lumo,
        "gap_ev": (orbs[lumo]["energy"] - orbs[homo]["energy"]) * EH_TO_EV if lumo is not None else None,
        "ladder": ladder, "shown": shown,
        "grid": {"origin_bohr": [float(v) for v in origin], "spacing_bohr": float(h), "n": [int(v) for v in n],
                 "margin_bohr": 5.0, "frame": "the page's viewing frame; x is the slowest index, z the fastest"},
        "checks": {
            "norms_on_grid": [float(overlap[k, k]) for k in range(len(picks))],
            "homo_lumo_overlap_on_grid": float(overlap[kh, kl]) if kh is not None else None,
            "largest_overlap_on_grid": float(np.abs(off).max()) if len(picks) > 1 else 0.0,
        },
    }


# ------------------------------------------------------------------------------- where the time went
#
# linus returns the seconds of named phases as a flat dict, out.execution.timings, and its
# docs/timings.md says how the keys nest. A key that extends another by "_part" is a part of it
# (`hess_cphf_jk` is inside `hess_cphf`). The two-electron keys (`jk`, `grad_2e`, `hess_2e`,
# `hess_cphf_jk`, `pol_cphf_jk`) each have exactly three parts that sum to them: `_j`, the seconds
# of J alone, `_k`, the seconds of K alone, and `_shared`, a pass that makes both and the work
# the two share. linus never splits shared time by a guess, and neither does the tour.
#
# The tree below says which keys the tour adds up and how it classes them. A leaf (_is) has a
# kind of work; a sum (_sum) is a key whose parts are counted, and whatever its parts do not
# cover counts as "not attributed"; a J/K key (_jk) is counted through its three parts. Keys the
# tree does not name are never added to a kind: each is a part of a counted key, or its time is
# in "not attributed".

KINDS = [
    ("setup", "Set-up", "work done once, before the iterations start"),
    ("integrals", "Integral work", "Coulomb (J) and exact exchange (K), their derivatives and their response; one-electron derivative integrals"),
    ("grid", "Grid work: XC", "the exchange-correlation functional on the integration grid"),
    ("linalg", "Linear algebra", "diagonalizations and the solvers' own dense algebra"),
    ("control", "SCF control", "Fock matrix assembly, energy, convergence acceleration, checks"),
    ("unattributed", "Not attributed", "time that no named phase covers"),
]
# The integral work has four parts, and the page draws each in its own color: (id, label, the
# short label inside a bar, its name in a sentence, what it is).
INTEGRAL_PARTS = [
    ("j", "J (Coulomb)", "J", "J", "the seconds linus timed for J alone"),
    ("k", "K (exact exchange)", "K", "K", "the seconds linus timed for K alone"),
    ("shared", "J and K together", "J+K", "J and K together",
     "one pass that makes both, and the set-up and sums the two share; linus reports this time as shared, and it is not split here"),
    ("other", "One-electron integrals", "1e", "one-electron integrals",
     "one-electron and effective-core-potential derivative integrals, dipole derivatives"),
]
STAGES = [
    ("scf", "SCF energy"),
    ("gradient", "Gradient"),
    ("hessian", "Hessian: second-derivative terms"),
    ("response", "Hessian: orbital response (CPKS)"),
    ("ir", "IR intensities: electric-field response"),
    ("other", "Harmonic analysis and the result"),
]
_STAGE_KEYS = (("grad_", "gradient"), ("hess_", "hessian"), ("pol_", "polarizability"))  # else `energy`


def _is(kind, what, part=None, stage=None):
    return {"kind": kind, "what": what, "part": part, "stage": stage}


def _sum(what, parts, stage=None):
    return {"what": what, "parts": parts, "stage": stage}


def _jk(what):
    return {"what": what, "jk": True, "stage": None}


def _cpks(p, what, stage=None):
    """The CPKS solve of the Hessian (p = "hess_") or of the electric field (p = "pol_")."""
    return _sum(what, {
        p + "cphf_setup": _is("setup", "setting up J and K and the XC kernel for the response"),
        p + "cphf_jk": _jk("J and K of the trial vectors, every iteration"),
        p + "cphf_xc": _is("grid", "XC kernel on the grid, every iteration"),
        p + "cphf_vo": _is("linalg", "transformations to the molecular-orbital basis"),
        p + "cphf_solver": _is("linalg", "the iterative solver's own algebra"),
    }, stage)


TIMING_TREE = {
    "energy": _sum("the SCF stage: set-up, iterations and the final energy", {
        "pairs": _is("setup", "shell-pair data for the integrals"),
        "guess": _is("setup", "starting density (superposition of atomic densities)"),
        "one_electron": _is("setup", "overlap, kinetic-energy and nuclear-attraction integrals"),
        "ecp": _is("setup", "effective core potential integrals"),
        "grid": _is("setup", "building the XC integration grid of the SCF"),
        "nlc_grid": _is("setup", "building the grid of the VV10 nonlocal correlation"),
        "setup_jk": _is("setup", "setting up J and K: the density-fitting metric and tensor"),
        "pcm_setup": _is("setup", "building the solvent cavity and its matrices"),
        "scf_total": _sum("the SCF iterations", {
            "orthogonalizer": _is("setup", "orthogonalizing the basis set"),
            "jk": _jk("Coulomb (J) and exchange (K) matrices, every iteration"),
            "xc": _is("grid", "XC energy and potential on the grid, every iteration"),
            "fock": _is("control", "Fock matrix from its terms, the energy and the orbital gradient"),
            "diis": _is("control", "DIIS extrapolation"),
            "diag": _is("linalg", "diagonalizing the Fock matrix, new density"),
            "soscf": _is("control", "second-order SCF steps"),
            "newton": _is("control", "trust-region Newton steps"),
            "stability": _is("control", "stability analysis of the converged orbitals"),
            "closed_shell_probe": _is("control", "probe for a lower open-shell solution"),
            "mode_check": _is("control", "check of an open-shell solution before its Hessian"),
        }),
    }, "scf"),
    "dipole": _is("control", "the dipole moment of the result", stage="scf"),
    "gradient": _sum("the gradient stage", {
        "grad_pairs": _is("setup", "shell-pair data for derivative integrals"),
        "grad_grid": _is("setup", "building a grid for the gradient"),
        "grad_nlc_grid": _is("setup", "building the VV10 grid for the gradient"),
        "grad_1e": _is("integrals", "one-electron derivative integrals", "other"),
        "grad_ecp": _is("integrals", "effective core potential derivative integrals", "other"),
        "grad_2e": _jk("J and K gradient"),
        "grad_xc": _is("grid", "XC gradient on the grid"),
    }, "gradient"),
    "hessian": _sum("the Hessian's own terms, after its gradient", {
        "hess_grid": _is("setup", "building the grid of the CPKS kernel"),
        "hess_nlc_grid": _is("setup", "building the VV10 grid of the Hessian"),
        "hess_pairs": _is("setup", "shell-pair data for second-derivative integrals"),
        "hess_1e": _is("integrals", "one-electron second-derivative integrals", "other"),
        "hess_fock_deriv": _is("integrals", "first derivatives of the overlap and core Hamiltonian matrices", "other"),
        "hess_ecp": _is("integrals", "effective core potential second-derivative integrals", "other"),
        "hess_2e": _jk("J and K second-derivative terms and the derivative Fock matrices"),
        "hess_xc": _is("grid", "XC second-derivative terms on the grid, with the grid's own derivatives"),
        "hess_vv10": _is("grid", "VV10 second-derivative terms"),
        "hess_cphf": _cpks("hess_", "solving the CPKS equations for the nuclear displacements", "response"),
        "hess_assemble": _is("linalg", "assembling the Hessian from the response", stage="response"),
        "hess_dipole": _is("integrals", "dipole derivatives, for the IR intensities", "other", stage="ir"),
    }, "hessian"),
    "polarizability": _sum("the response to an electric field, for the IR intensities (it also gives the polarizability)", {
        "pol_grid": _is("setup", "building a grid for the electric-field response"),
        "pol_cphf": _cpks("pol_", "solving the CPKS equations for the three field directions"),
    }, "ir"),
}


def attribute_timings(timings: dict) -> dict:
    """Group out.execution.timings by stage and by kind of work; nothing is dropped."""
    t = {k: float(v) for k, v in timings.items()}
    total = t.get("total", 0.0)
    kinds = [k[0] for k in KINDS]
    cells = {s: dict.fromkeys(kinds, 0.0) for s, _ in STAGES}
    split = {s: {p[0]: 0.0 for p in INTEGRAL_PARTS} for s, _ in STAGES}  # each stage's integral work, by part
    rows, notes, counted = [], [], set()

    def add(stage, kind, part, seconds):
        cells[stage][kind] += seconds
        if kind == "integrals":
            split[stage][part or "other"] += seconds

    def walk(key, node, stage, parent):
        if key not in t:
            return 0.0
        counted.add(key)
        stage = node["stage"] or stage
        row = {"key": key, "seconds": t[key], "stage": stage, "kind": None, "part": None, "what": node["what"], "parent": parent}
        rows.append(row)
        if node.get("jk"):  # J alone, K alone and what the two share: three parts that sum to the key
            named = 0.0
            for part, what in (("j", "J alone"), ("k", "K alone"), ("shared", "a pass that makes both J and K, and the work the two share")):
                sub = f"{key}_{part}"
                if sub in t:
                    counted.add(sub)
                    named += t[sub]
                    add(stage, "integrals", part, t[sub])
                    rows.append({"key": sub, "seconds": t[sub], "stage": stage, "kind": "integrals", "part": part, "what": what, "parent": key})
            rest = t[key] - named
            if named == 0.0 and t[key] > 0.0:
                notes.append(f"this linus does not time the J and the K of `{key}` apart (linus 0.1.6 and newer do): its time is drawn as J and K together")
            elif abs(rest) > 1e-3:
                notes.append(f"the J, K and shared parts of `{key}` add up to {named:.3f} s, the key itself is {t[key]:.3f} s")
            rest = max(rest, 0.0)
            add(stage, "integrals", "shared", rest)  # not timed apart, so not split
            row.update(sum_of="jk", unsplit=rest)
        elif "parts" in node:  # the sum of its parts, and the rest as "not attributed"
            named = sum(walk(k, n, stage, key) for k, n in node["parts"].items())
            rest = t[key] - named
            if rest < -1e-3:
                notes.append(f"the parts of `{key}` add up to {-rest:.3f} s more than `{key}` itself")
            rest = max(rest, 0.0)
            cells[stage]["unattributed"] += rest
            row.update(sum_of="parts", unattributed=rest)
        else:
            row.update(kind=node["kind"], part=(node["part"] or "other") if node["kind"] == "integrals" else None)
            add(stage, node["kind"], node["part"], t[key])
        return t[key]

    top = sum(walk(k, n, "other", None) for k, n in TIMING_TREE.items())
    rest = total - top
    if rest < -1e-3:
        notes.append(f"the stages add up to {-rest:.3f} s more than the total")
    cells["other"]["unattributed"] += max(rest, 0.0)

    uncounted = []
    for key, sec in t.items():
        if key in counted or key == "total":
            continue
        owner = max((o for o in t if key.startswith(o + "_")), key=len, default=None)
        if owner:
            why = f"part of `{owner}`"
        else:
            inside = next((s for p, s in _STAGE_KEYS if key.startswith(p)), "energy")
            why = f"not named in the tour's tree; it lies inside `{inside}`, where its time counts as not attributed"
        uncounted.append({"key": key, "seconds": sec, "why": why})

    by_kind = {k: sum(cells[s][k] for s, _ in STAGES) for k in kinds}
    by_part = {p[0]: sum(split[s][p[0]] for s, _ in STAGES) for p in INTEGRAL_PARTS}
    derivative = sum(cells[s][k] for s in ("gradient", "hessian", "response", "ir") for k in kinds if k != "unattributed")
    return {
        "total": total,
        "n_keys": len(t),
        "kinds": [{"id": k, "label": lab, "what": what, "seconds": by_kind[k],
                   **({"parts": [{"id": p, "label": plab, "short": short, "name": pname, "what": pwhat, "seconds": by_part[p]}
                                 for p, plab, short, pname, pwhat in INTEGRAL_PARTS]} if k == "integrals" else {})}
                  for k, lab, what in KINDS],
        "stages": [{"id": s, "label": lab, "seconds": sum(cells[s].values()), "kinds": cells[s], "integral_parts": split[s]}
                   for s, lab in STAGES],
        # one partition of the total: the SCF's own parts, the derivative work, and the rest
        "groups": {
            "setup": cells["scf"]["setup"],
            "j": split["scf"]["j"],
            "k": split["scf"]["k"],
            "j_and_k_together": split["scf"]["shared"],
            "xc": cells["scf"]["grid"],
            "linear_algebra_and_scf_control": cells["scf"]["linalg"] + cells["scf"]["control"],
            "derivative_work": derivative,
            "not_attributed": by_kind["unattributed"],
        },
        "integral_work": {"j": by_part["j"], "k": by_part["k"], "j_and_k_together": by_part["shared"], "one_electron": by_part["other"]},
        "rows": rows,
        "uncounted": uncounted,
        "notes": notes,
        "raw": t,
    }


# ------------------------------------------------------------------------------- the calculations

MORE_CODE = '''def energy(**keywords):
    inp = qcdata.ProgramInput(program="linus", calctype="energy", structure=mol,
                              model={model}, keywords=keywords)
    return float(linus.compute(inp).results.energy)

e_n = energy({kw_n})
e_1 = energy({kw_1})
print(e_n.hex(), e_1.hex(), e_n == e_1)        # every bit of both energies
e_w = energy({kw_n}, solvent={{"name": "water", "model": "cpcm"}})
print((e_w - e_n) * 627.5095)                  # kcal/mol
'''

MAIN_CODE = '''import linus, qcdata

mol = qcdata.Structure.open({open_args})    # an XYZ file: angstrom on disk, bohr in memory
inp = qcdata.ProgramInput(
    program="linus", calctype="hessian", structure=mol,
    model={model},
    keywords={keywords},
)
out = linus.compute(inp)    # energy, gradient, analytic Hessian, frequencies, IR intensities, orbitals

vib = out.results.vibrational_analysis
print(out.results.energy)                         # Eh
print(vib.frequencies)                            # cm^-1, one per normal mode (imaginary ones negative)
print(vib.ir_intensities)                         # km/mol
print(out.record["homo_lumo_gap"])                # Eh
molden = out.results.files["orbitals.molden"]     # the orbitals as a Molden file, for any viewer
print(out.execution.timings["total"])             # seconds; the other keys are the phases
'''


def py_literal(obj) -> str:
    """A value as Python source with double-quoted strings, as the docs write them."""
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {py_literal(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ", ".join(py_literal(v) for v in obj) + "]"
    return json.dumps(obj) if isinstance(obj, str) else repr(obj)


def float_hex(x: float) -> str:
    return float(x).hex()


def failure_text(exc) -> str:
    err = getattr(exc, "error", None)
    kind, code = getattr(err, "kind", None), getattr(err, "code", None)
    head = type(exc).__name__ + (f" (kind {kind}" + (f", code {code})" if code else ")") if kind else "")
    return f"{head}: {exc}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="A short tour of linus: four calculations on one molecule and one page of results.",
        epilog="Output: linus_tour.html and linus_tour.json in the current directory.",
    )
    ap.add_argument("--threads", type=int, default=None, metavar="N",
                    help="threads for the calculations (default: all the physical cores this process may use, "
                         "on Apple silicon the performance cores; linus's own default stops at 8)")
    ap.add_argument("--quick", action="store_true",
                    help="for slow machines: formamide instead of caffeine; with --xyz, the 6-31G basis set")
    ap.add_argument("--xyz", metavar="FILE", help="run the tour on your molecule (an XYZ file, angstrom)")
    ap.add_argument("--charge", type=int, default=None, help="with --xyz: the molecular charge (default 0)")
    ap.add_argument("--multiplicity", type=int, default=None, help="with --xyz: the spin multiplicity (default 1)")
    ap.add_argument("--method", default=DEFAULT_METHOD, help="the method (default: %(default)s)")
    ap.add_argument("--basis", default=None, help=f"the basis set (default: {DEFAULT_BASIS})")
    ap.add_argument("--memory-gib", type=float, default=None, metavar="GIB",
                    help="memory limit of the process, linus's memory_gib (set it on shared machines)")
    ap.add_argument("--from-html", metavar="FILE",
                    help="write linus_tour.html again from the data embedded in an earlier page, without computing")
    args = ap.parse_args(argv)
    try:  # a terminal that cannot print a character gets a "?" instead of an exception
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    if args.from_html:
        with open(args.from_html, encoding="utf-8") as f:
            found = re.search(r'<script type="application/json" id="tour-data">(.*?)</script>', f.read(), re.S)
        if not found:
            say(f"linus_tour: {args.from_html} is not a page written by linus_tour.py")
            return 2
        data = json.loads(found.group(1))
        if isinstance(data.get("timings"), dict) and data["timings"].get("raw"):
            data["timings"] = attribute_timings(data["timings"]["raw"])  # counted with this file's tree
        write_html(data, "linus_tour.html")
        say("wrote linus_tour.html from the data in " + args.from_html)
        return 0

    try:
        import numpy as np
        import linus
        import qcdata
    except ImportError as exc:
        say(f"linus_tour: cannot import {exc.name}: {exc}")
        say("Install linus into this Python first:  python -m pip install afh-linus")
        say("(wheels: Linux x86-64 and 64-bit ARM, macOS 11 or newer; Python 3.11 or newer)")
        return 1

    t_start = time.perf_counter()
    cores, logical, all_cores = physical_cores()  # all_cores: set on Apple silicon, where `cores` are the performance cores
    kind = "performance core" if all_cores else "physical core"
    # All the physical cores this process may use, and the tour passes the count to linus as the
    # keyword `threads`. Left out, linus 0.1.6 chooses the same count but stops at 8.
    threads = args.threads if args.threads else cores
    if threads < 1:
        say("linus_tour: --threads must be at least 1")
        return 2
    if threads > cores:
        say(f"note: {threads} threads on {cores} {kind}(s) available to this process; "
            "more threads than cores usually makes linus slower")

    # the molecule
    if args.xyz:
        if not os.path.isfile(args.xyz):
            say(f"linus_tour: no such file: {args.xyz}")
            return 2
        xyz_path, name, source = args.xyz, os.path.splitext(os.path.basename(args.xyz))[0], "file"
        basis = args.basis or (QUICK_XYZ_BASIS if args.quick else DEFAULT_BASIS)
    else:
        if args.charge is not None or args.multiplicity is not None:
            say("linus_tour: --charge and --multiplicity need --xyz")
            return 2
        name, text = ("formamide", FORMAMIDE_XYZ) if args.quick else ("caffeine", CAFFEINE_XYZ)
        xyz_path, source = name + ".xyz", "built in"
        with open(xyz_path, "w", encoding="utf-8") as f:
            f.write(text)
        basis = args.basis or DEFAULT_BASIS
    method = args.method
    open_args = repr(xyz_path).replace("'", '"')
    open_kw = {}
    if args.charge is not None:
        open_kw["charge"] = args.charge
        open_args += f", charge={args.charge}"
    if args.multiplicity is not None:
        open_kw["multiplicity"] = args.multiplicity
        open_args += f", multiplicity={args.multiplicity}"
    try:
        mol = qcdata.Structure.open(xyz_path, **open_kw)
    except Exception as exc:  # qcdata's own message says what is wrong with the file
        say(f"linus_tour: cannot read {xyz_path} as an XYZ file: {type(exc).__name__}: {exc}")
        return 2
    natoms = len(mol.symbols)
    if natoms < 2:
        say("linus_tour: the tour needs a molecule of at least two atoms (one atom has no vibrations)")
        return 2
    label = f"{PRETTY.get(method.lower(), method)}/{PRETTY.get(basis.lower(), basis)}"
    model = {"method": method, "basis": basis}
    base_kw = {"threads": threads}
    if args.memory_gib:
        base_kw["memory_gib"] = args.memory_gib

    def make_input(calctype, **kw):
        return qcdata.ProgramInput(program="linus", calctype=calctype, structure=mol, model=model,
                                   keywords={**base_kw, **kw})

    say(f"linus tour: {name} ({mol.formula}, {natoms} atoms), {label}, {threads} thread{'s' if threads != 1 else ''}"
        + (f" (--threads; {cores} {kind}{'s' if cores != 1 else ''}"
           + (f" of {all_cores} physical cores" if all_cores else "") + " available)" if args.threads else
           f" (the {cores} performance core{'s' if cores != 1 else ''} of this machine's {all_cores} physical cores)" if all_cores else
           f" (all {cores} physical cores available)" if cores > 1 else " (the one physical core available)")
        + f"; linus {linus.__version__}")
    if tuple(int(x) for x in re.findall(r"\d+", linus.__version__)[:3]) < (0, 1, 6):
        say(f"note: this tour is written for linus 0.1.6 or newer, and this is {linus.__version__}: an older linus does not "
            "time J and K apart, and most of its time will be shown as not attributed (pip install --upgrade afh-linus)")

    # what the main calculation will need, before running it (linus plans a calculation first)
    plan = {}
    try:
        with linus.Session(make_input("hessian", freq={"ir": True})) as session:
            rec = session.plan("hessian")["record"]
        plan = {"nbf": rec["sizes"].get("nbf"), "naux": rec["sizes"].get("naux"),
                "required_gib": rec["memory"].get("required_gib")}
        say(f"plan: {plan['nbf']} basis functions; the vibrational analysis needs about "
            f"{plan['required_gib']:.1f} GiB of memory")
        if plan["nbf"] and plan["nbf"] > 450:
            say("note: this is a good deal larger than caffeine in def2-SVP (246 basis functions); "
                "the Hessian will take correspondingly longer")
    except linus.LinusError as exc:
        say("linus_tour: linus cannot run this calculation:")
        say("  " + failure_text(exc))
        return 1
    except Exception as exc:  # the plan is a courtesy; the calculation itself reports real problems
        say(f"note: no plan ({type(exc).__name__}: {exc})")

    steps, failures = [], []

    # 1. the vibrational analysis: the lines shown on the page are the lines that run here
    main_kw = {**base_kw, "freq": {"ir": True}, "output": {"molden": "cartesian"}}
    code = MAIN_CODE.format(open_args=open_args, model=py_literal(model), keywords=py_literal(main_kw))
    say("[1/4] vibrational analysis: energy, gradient, analytic Hessian, frequencies, IR intensities; orbitals ...")
    scope: dict = {}
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<the code on the page>", "exec"), scope)  # noqa: S102
    except linus.LinusError as exc:
        say("      FAILED: " + failure_text(exc))
        say("      input: " + py_literal({"calctype": "hessian", "model": model, "keywords": main_kw}))
        say(f"      If this looks like a bug in linus, please report it: {LINKS['issues']}")
        return 1
    wall_main = time.perf_counter() - t0
    out = scope["out"]
    vib = out.results.vibrational_analysis
    freqs = np.asarray(vib.frequencies, dtype=float)
    has_ir = vib.ir_intensities is not None
    inten = np.asarray(vib.ir_intensities, dtype=float) if has_ir else np.zeros_like(freqs)
    n_imag = int(vib.n_imaginary())
    real = freqs > 0
    strongest = int(np.argmax(np.where(real, inten, -1.0))) if has_ir and real.any() else int(np.argmax(real))
    say(f"      done in {wall_main:.1f} s: E = {out.results.energy:.6f} Eh; {len(freqs)} frequencies from "
        f"{freqs.min():.0f} to {freqs.max():.0f} cm-1" + (f"; {n_imag} imaginary" if n_imag else ""))
    if has_ir:
        say(f"      strongest IR band: {freqs[strongest]:.0f} cm-1 ({inten[strongest]:.0f} km/mol)")
    else:
        say("      note: linus returned no IR intensities for this run (see the warnings in linus_tour.json)")
    steps.append({"name": "vibrational analysis", "calctype": "hessian", "threads": threads, "wall_s": wall_main})

    # the orbitals around the HOMO-LUMO gap, on a grid in the page's viewing frame
    xyz = np.asarray(mol.geometry_angstrom, dtype=float)
    center, axes = display_frame(xyz)
    orbitals, t0 = None, time.perf_counter()
    try:
        orbitals = frontier_orbitals(scope["molden"], center, axes)
    except Exception as exc:  # the page then says that the orbitals are missing, and why
        failures.append({"step": "orbitals on a grid", "error": f"{type(exc).__name__}: {exc}"})
        say(f"      orbitals: FAILED to put them on a grid: {type(exc).__name__}: {exc}")
    if orbitals:
        orbitals["wall_s"] = time.perf_counter() - t0
        by_name = {o["name"]: o for o in orbitals["ladder"]}
        ck, gn = orbitals["checks"], orbitals["grid"]["n"]
        say(f"      orbitals: HOMO {by_name['HOMO']['energy_ev']:.2f} eV" + (f", LUMO {by_name['LUMO']['energy_ev']:.2f} eV, "
            f"gap {orbitals['gap_ev']:.2f} eV" if orbitals["gap_ev"] is not None else ""))
        say(f"      orbitals on a {gn[0]} x {gn[1]} x {gn[2]} grid ({orbitals['wall_s']:.1f} s): integral of |psi|^2 "
            f"{min(ck['norms_on_grid']):.3f} to {max(ck['norms_on_grid']):.3f} (1 is exact)"
            + (f", HOMO-LUMO overlap {ck['homo_lumo_overlap_on_grid']:.4f} (0 is exact)" if ck["homo_lumo_overlap_on_grid"] is not None else ""))
        if any(abs(v - 1.0) > 0.05 for v in ck["norms_on_grid"]):
            say("      note: an orbital's integral on the grid is more than 5% from 1: the box or the grid is too coarse "
                "for it, and its surface on the page may be cut off or rough")

    def energy_step(number, title, keywords):
        say(f"[{number}/4] {title} ...")
        t0 = time.perf_counter()
        try:
            res = linus.compute(make_input("energy", **keywords))
        except linus.LinusError as exc:
            text = failure_text(exc)
            say("      FAILED: " + text)
            say("      input: " + py_literal({"calctype": "energy", "model": model, "keywords": {**base_kw, **keywords}}))
            failures.append({"step": title, "error": text})
            return None, time.perf_counter() - t0
        wall = time.perf_counter() - t0
        steps.append({"name": title, "calctype": "energy", "threads": res.execution.threads, "wall_s": wall})
        return res, wall

    # 2. and 3. the same energy on N threads and on 1 thread
    e_n, wall_n = energy_step(2, f"energy on {threads} thread{'s' if threads != 1 else ''}", {})
    if e_n is not None:
        say(f"      done in {wall_n:.1f} s: E = {e_n.results.energy!r} Eh   {float_hex(e_n.results.energy)}")
    e_1 = wall_1 = None
    if threads > 1:
        e_1, wall_1 = energy_step(3, "the same energy on 1 thread", {"threads": 1})
        if e_1 is not None:
            say(f"      done in {wall_1:.1f} s: E = {e_1.results.energy!r} Eh   {float_hex(e_1.results.energy)}")
    else:
        say("[3/4] skipped: the tour has one thread, so there is no second thread count to compare with")
    check = None
    if e_n is not None and e_1 is not None:
        same_e = float_hex(e_n.results.energy) == float_hex(e_1.results.energy)
        orb_n, orb_1 = e_n.results.wavefunction.orbitals, e_1.results.wavefunction.orbitals
        eps_n = np.concatenate([np.ravel(x) for x in (orb_n.energies_a, orb_n.energies_b) if x is not None])
        eps_1 = np.concatenate([np.ravel(x) for x in (orb_1.energies_a, orb_1.energies_b) if x is not None])
        same_orb = eps_n.shape == eps_1.shape and eps_n.tobytes() == eps_1.tobytes()
        dip_n, dip_1 = np.asarray(e_n.results.dipole_moment, float), np.asarray(e_1.results.dipole_moment, float)
        same_dip = dip_n.tobytes() == dip_1.tobytes()
        check = {
            "threads_n": threads, "energy_n": e_n.results.energy, "energy_1": e_1.results.energy,
            "hex_n": float_hex(e_n.results.energy), "hex_1": float_hex(e_1.results.energy),
            "identical": bool(same_e), "difference_eh": abs(e_n.results.energy - e_1.results.energy),
            "orbital_energies_identical": bool(same_orb), "n_orbital_energies": int(eps_n.size),
            "dipole_identical": bool(same_dip), "wall_n_s": wall_n, "wall_1_s": wall_1,
        }
        say("      identical bits at 1 and " + str(threads) + " threads: " + ("yes" if same_e else
            f"NO, the energies differ by {check['difference_eh']:.3e} Eh"))

    # 4. implicit solvent
    solvent = None
    e_w, wall_w = energy_step(4, "energy in water (C-PCM implicit solvent)", {"solvent": {"name": "water", "model": "cpcm"}})
    if e_w is not None and e_n is not None:
        rec = e_w.record.get("solvation") or {}
        delta = (e_w.results.energy - e_n.results.energy) * EH_TO_KCAL
        solvent = {
            "name": "water", "model": "cpcm", "energy": e_w.results.energy, "gas_energy": e_n.results.energy,
            "delta_kcal_mol": delta, "eps": rec.get("eps"), "npoints": rec.get("npoints"),
            "area_angstrom2": rec.get("area_angstrom2"), "preset": rec.get("preset"),
            "electrostatic_component_eh": (e_w.results.energy_components or {}).get("solvation_electrostatic"),
            "wall_s": wall_w, "gas_wall_s": wall_n, "scf_iterations": e_w.results.scf_iterations,
        }
        say(f"      done in {wall_w:.1f} s: E = {e_w.results.energy:.6f} Eh; in water minus gas phase: {delta:.2f} kcal/mol")

    # ------------------------------------------------------------------------- the data of the page
    symbols = [str(s) for s in mol.symbols]
    modes = np.asarray(vib.normal_modes_cartesian, dtype=float)
    bonds = find_bonds(symbols, xyz)
    thermo = (out.results.thermochemistry or [None])[0]
    settings = out.resolved.settings
    e_settings = e_n.resolved.settings if e_n is not None else {}
    polar = out.results.polarizability
    gpus = nvidia_gpus()
    compute_s = sum(s["wall_s"] for s in steps)
    grad = out.results.gradient

    summary = {
        "molecule": f"{name} ({mol.formula})", "level": label, "threads": threads,
        "energy_eh": out.results.energy,
        "vibrational_analysis_s": wall_main,
        "n_frequencies": int(len(freqs)), "n_imaginary": n_imag,
        "lowest_frequency_cm1": float(freqs.min()), "highest_frequency_cm1": float(freqs.max()),
        "strongest_ir_band_cm1": float(freqs[strongest]) if has_ir else None,
        "strongest_ir_intensity_km_mol": float(inten[strongest]) if has_ir else None,
        "homo_lumo_gap_ev": orbitals["gap_ev"] if orbitals else None,
        "homo_ev": by_name["HOMO"]["energy_ev"] if orbitals else None,
        "lumo_ev": by_name["LUMO"]["energy_ev"] if orbitals and "LUMO" in by_name else None,
        "same_bits_at_1_and_n_threads": check["identical"] if check else None,
        "energy_hex_n_threads": check["hex_n"] if check else None,
        "energy_hex_1_thread": check["hex_1"] if check else None,
        "solvation_energy_water_kcal_mol": solvent["delta_kcal_mol"] if solvent else None,
        "compute_s": compute_s,
        "steps": steps,
        "failures": failures,
    }
    timings = attribute_timings(out.execution.timings)
    grp, iw = timings["groups"], timings["integral_work"]

    def used(st):  # the settings that decide whether two runs give the same energy
        return {"grid": (st.get("grid") or {}).get("xc"), "aux": (st.get("jk") or {}).get("aux"),
                "jk": (st.get("jk") or {}).get("kind"), "scf_e_tol": (st.get("scf") or {}).get("e_tol")}

    set_h, set_e = used(settings), used(e_settings)
    # The Hessian run's energy (the headline) and the energy runs' energy. Since linus 0.1.6 the
    # two use one grid and one auxiliary basis and agree to about 1e-11 Eh; the SCF thresholds
    # are still each calctype's, so they do not agree to the last bit.
    two = None
    if e_n is not None:
        diff = e_n.results.energy - out.results.energy
        differing = [f"{what} {set_e[k]} against {set_h[k]}" for k, what in
                     (("grid", "grid"), ("aux", "auxiliary basis"), ("jk", "jk"), ("scf_e_tol", "scf.e_tol")) if set_e[k] != set_h[k]]
        agree = abs(diff) <= 1e-9
        if agree:
            text = (f"the energy runs (bit check, water) and the Hessian run agree to {abs(diff):.1e} Eh: both use the grid "
                    f"{set_h['grid']} and the auxiliary basis {set_h['aux']}"
                    + (f"; they need not agree to the last bit ({'; '.join(differing)})" if differing else ""))
        else:
            text = (f"the energy runs (bit check, water) give {e_n.results.energy:.6f} Eh, {abs(diff):.1e} Eh from the Hessian "
                    f"run's energy" + (f": the two runs resolved different settings ({'; '.join(differing)})" if differing else "")
                    + ". Never subtract energies of runs with different resolved settings.")
        two = {
            "hessian_run_eh": out.results.energy, "energy_runs_eh": e_n.results.energy, "difference_eh": diff,
            "agree_to_1e-9_eh": agree, "hessian_run_settings": set_h, "energy_run_settings": set_e,
            "rule": "never subtract energies of runs with different resolved settings",
            "text": text,
        }
    gpu_line = None
    if gpus:
        gpu_line = (f"{gpus[0]['name']} (driver {gpus[0]['driver']}) is visible; this tour ran on the CPU. "
                    "The GPU build is the package afh-linus-cuda13 (not installed by the tour).")
    summary.update({
        "two_energies": two,
        "where_the_time_went_s": {  # the vibrational analysis; the scf_* entries are the SCF's own parts
            "total": timings["total"], "scf_setup": grp["setup"], "scf_j": grp["j"], "scf_k": grp["k"],
            "scf_j_and_k_together": grp["j_and_k_together"], "scf_xc": grp["xc"],
            "scf_linear_algebra_and_control": grp["linear_algebra_and_scf_control"],
            "derivative_work": grp["derivative_work"], "not_attributed": grp["not_attributed"],
            "by_kind_of_work_whole_calculation": {k["id"]: k["seconds"] for k in timings["kinds"]},
            # the integral work of the whole calculation; "together" is a pass that makes both J and K (not split)
            "integral_work_whole_calculation": iw,
        },
        "gpu": gpu_line,
    })
    data = {
        "summary": summary,
        "tour": {
            "version": TOUR_VERSION, "quick": bool(args.quick), "threads": threads,
            "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "command": "python linus_tour.py" + "".join(" " + a for a in (sys.argv[1:] if argv is None else argv)),
            "compute_s": compute_s,
        },
        "versions": {
            "linus": linus.__version__, "numerics_epoch": getattr(linus, "NUMERICS_EPOCH", None),
            "gpu_build": bool(getattr(linus, "GPU_BUILD", False)), "qcdata": qcdata.__version__,
            "numpy": np.__version__, "python": platform.python_version(),
        },
        "machine": {
            "cpu_model": cpu_model(), "physical_cores_available": cores, "logical_cpus_available": logical,
            # Apple silicon: the count above is the performance cores, this one all physical cores; None elsewhere
            "physical_cores_of_both_kinds": all_cores,
            "os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()).strip(),
            "gpus": gpus, "cuda13_runtime_found": cuda13_runtime_found() if gpus else None,
        },
        "model": {"method": method, "basis": basis, "label": label},
        "molecule": {
            "name": name, "formula": mol.formula, "source": source, "xyz_file": xyz_path,
            "charge": int(mol.charge), "multiplicity": int(mol.multiplicity), "natoms": natoms,
            "symbols": symbols, "geometry_angstrom": xyz.round(8).tolist(), "bonds": bonds,
            "display_center": center.round(8).tolist(), "display_axes": axes.round(8).tolist(),
        },
        "vibrations": {
            "wall_s": wall_main, "energy": out.results.energy,
            "frequencies": freqs.tolist(), "has_ir": bool(has_ir), "ir_intensities": inten.tolist(),
            "reduced_masses": np.asarray(vib.reduced_masses, float).tolist() if vib.reduced_masses is not None else None,
            "normal_modes_cartesian": modes.round(6).tolist(),
            "mode_notes": describe_modes(symbols, xyz, bonds, modes),
            "strongest": strongest, "n_imaginary": n_imag,
            "point_group": vib.point_group, "rotor_type": vib.rotor_type,
            "nbf": out.results.calcinfo_nbasis, "scf_iterations": out.results.scf_iterations,
            "cphf_iterations": out.record.get("cphf_iterations"),
            "max_gradient": float(np.abs(grad).max()) if grad is not None else None,
            "dipole_debye": float(np.linalg.norm(out.results.dipole_moment)) * AU_TO_DEBYE,
            "polarizability_iso_au": float(np.trace(np.asarray(polar)) / 3.0) if polar is not None else None,
            "zero_point_energy": getattr(thermo, "zero_point_energy", None),
            "temperature": getattr(thermo, "temperature", None),
            "gibbs_energy": getattr(getattr(thermo, "total", None), "gibbs", None),
            "gibbs_correction": getattr(thermo, "gibbs_correction", None),
            "peak_memory_gib": out.execution.peak_memory_gib,
            "plan": plan,
            "warnings": [getattr(w, "message", str(w)) for w in (out.warnings or [])],
            "settings": set_h,
            "energy_settings": set_e,
        },
        "orbitals": orbitals,
        "timings": timings,
        "threads_check": check,
        "solvent": solvent,
        "failures": failures,
        "code": code,
        "code_more": MORE_CODE.format(model=py_literal(model),
                                      kw_n=", ".join(f"{k}={py_literal(v)}" for k, v in base_kw.items()),
                                      kw_1=", ".join(f"{k}={py_literal(v)}" for k, v in {**base_kw, "threads": 1}.items())),
        "links": LINKS,
    }

    write_json(data, "linus_tour.json")
    write_html(data, "linus_tour.html")
    wall = time.perf_counter() - t_start

    say()
    say(f"wrote linus_tour.html and linus_tour.json ({wall:.1f} s in all, {compute_s:.1f} s of it in linus)")
    say("summary")
    say(f"  energy                      {out.results.energy:.6f} Eh ({label}, {plan.get('nbf') or out.results.calcinfo_nbasis} basis functions)")
    say(f"  vibrational analysis        {wall_main:.1f} s for {len(freqs)} frequencies" + (" and IR intensities" if has_ir else "")
        + (f"; {n_imag} imaginary" if n_imag else "; none imaginary"))
    if has_ir:
        say(f"  strongest IR band           {freqs[strongest]:.0f} cm-1 ({inten[strongest]:.0f} km/mol); lowest mode {freqs.min():.0f} cm-1")
    if orbitals and orbitals["gap_ev"] is not None:
        say(f"  HOMO-LUMO gap               {orbitals['gap_ev']:.2f} eV (HOMO {by_name['HOMO']['energy_ev']:.2f} eV, LUMO {by_name['LUMO']['energy_ev']:.2f} eV)")
    if check:
        say(f"  1 thread and {threads} threads      " + (f"identical bits ({check['hex_n']})" if check["identical"] else
            f"DIFFERENT: {check['hex_1']} and {check['hex_n']}") + f"; {wall_1:.1f} s and {wall_n:.1f} s")
    if solvent:
        say(f"  in water (C-PCM)            {solvent['delta_kcal_mol']:.2f} kcal/mol relative to the gas phase; {wall_w:.1f} s")
    if two and not two["agree_to_1e-9_eh"]:
        say("  two energies                " + two["text"])
    say(f"  where the time went in the vibrational analysis ({timings['total']:.1f} s)  SCF set-up {grp['setup']:.2f}, J {grp['j']:.2f}, K {grp['k']:.2f}, "
        + (f"J and K together {grp['j_and_k_together']:.2f}, " if grp["j_and_k_together"] >= 0.005 else "")
        + f"XC {grp['xc']:.2f}, linear algebra and SCF control {grp['linear_algebra_and_scf_control']:.2f}, "
        f"derivative work {grp['derivative_work']:.2f}, not attributed {grp['not_attributed']:.2f} s")
    say(f"  integral work in the whole analysis ({sum(iw.values()):.2f} s)  J {iw['j']:.2f}, K {iw['k']:.2f}, J and K together {iw['j_and_k_together']:.2f} "
        f"(a pass that makes both; not split), one-electron integrals {iw['one_electron']:.2f} s")
    if gpu_line:
        say("  GPU                         " + gpu_line)
    if failures:
        say(f"  {len(failures)} step(s) failed; the page says which. Problems and feature requests: {LINKS['issues']}")
    say("the page is at " + os.path.abspath("linus_tour.html"))
    return 3 if failures else 0


def write_json(data: dict, path: str) -> None:
    if data.get("orbitals"):  # the orbital values on the grid stay in the page: they would make this file 1 MB of base64
        slim = [{**o, "values_b64_int16": None} for o in data["orbitals"]["shown"]]
        data = {**data, "orbitals": {**data["orbitals"], "shown": slim,
                                     "note": "the values of the orbitals on the grid are embedded in linus_tour.html only"}}
    text = json.dumps(data, indent=1)
    # keep lists of numbers on one line
    text = re.sub(r"\[\s+((?:-?[\d.eE+-]+|true|false|null)(?:,\s+(?:-?[\d.eE+-]+|true|false|null))*)\s+\]",
                  lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def write_html(data: dict, path: str) -> None:
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")  # no "</script>" inside the page's data
    title = f"linus tour: {data['molecule']['name']}"
    title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    page = (PAGE.replace("__TITLE__", title)
            .replace("__3DMOL_SRC__", THREEDMOL["src"]).replace("__3DMOL_SRI__", THREEDMOL["integrity"])
            .replace("__DATA__", blob))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="linus_tour.py">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light dark;
  --bg: #f6f5f1; --card: #ffffff; --soft: #f1f0eb; --ink: #0b0b0b; --ink2: #52514e; --muted: #6f6e68;
  --line: #e1e0d9; --axis: #c3c2b7; --accent: #6250d6; --accent-soft: rgba(98, 80, 214, .12);
  --k-setup: #8f8e87; --k-integrals: #eb6834; --k-grid: #1baf7a; --k-linalg: #2a78d6; --k-control: #eda100;
  --k-int-j: #f4aa8d; --k-int-other: #9a3c14;
  --k-na: #b9b7ae; --orb-plus: #2a78d6; --orb-minus: #e34948; --good: #0ca30c; --bad: #d03b3b; --bond: #77766f; --atom-edge: rgba(11, 11, 11, .55);
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f0f0e; --card: #1a1a19; --soft: #242422; --ink: #f0efec; --ink2: #c3c2b7; --muted: #9a9992;
    --line: #2c2c2a; --axis: #45453f; --accent: #9085e9; --accent-soft: rgba(144, 133, 233, .18);
    --k-setup: #77766f; --k-integrals: #d95926; --k-grid: #199e70; --k-linalg: #3987e5; --k-control: #c98500;
    --k-int-j: #eaa286; --k-int-other: #8a3915;
    --k-na: #5a5953; --orb-plus: #3987e5; --orb-minus: #e66767; --bond: #a3a29a; --atom-edge: rgba(0, 0, 0, .7);
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.55 var(--sans); }
main { max-width: 1060px; margin: 0 auto; padding: 36px 16px 72px; }
h1 { font-size: clamp(1.7rem, 4.4vw, 2.6rem); line-height: 1.14; letter-spacing: -.015em; font-weight: 680; margin: 6px 0 14px; }
h2 { font-size: 1.4rem; line-height: 1.25; letter-spacing: -.01em; margin: 0 0 10px; }
h3 { font-size: 1rem; margin: 26px 0 8px; }
p { margin: 0 0 12px; max-width: 46rem; }
a { color: var(--accent); text-underline-offset: 2px; }
code, pre { font-family: var(--mono); font-size: .9em; }
p code, li code, td code, figcaption code { background: var(--soft); border-radius: 5px; padding: 1px 5px; overflow-wrap: anywhere; }
section { margin-top: 60px; }
.eyebrow { font-size: .8rem; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); margin: 0; }
.lede { font-size: 1.08rem; color: var(--ink2); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px; margin: 0; min-width: 0; }
.tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 22px; }
@media (max-width: 640px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.tile .sub.mono { font-family: var(--mono); font-size: .74rem; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 13px 16px 14px; min-width: 0; }
.tile .lab { font-size: .8rem; color: var(--muted); }
.tile .val { font-size: 1.36rem; font-weight: 650; letter-spacing: -.01em; line-height: 1.25; margin: 2px 0; }
.tile .val small { font-size: .62em; font-weight: 500; color: var(--ink2); letter-spacing: 0; }
.tile .sub { font-size: .8rem; color: var(--ink2); line-height: 1.4; overflow-wrap: anywhere; }
.alert { border-left: 3px solid var(--k-control); background: var(--card); border-radius: 8px; padding: 10px 14px; margin: 14px 0 0; max-width: 46rem; font-size: .95rem; }
.alert.bad { border-left-color: var(--bad); }
.split { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 16px; margin-top: 18px; align-items: start; }
@media (max-width: 820px) { .split { grid-template-columns: minmax(0, 1fr); } }
.split.wide-first { grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); }
@media (max-width: 820px) { .split.wide-first { grid-template-columns: minmax(0, 1fr); } }
.pick { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.pick button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.ladder svg { display: block; width: 100%; height: auto; }
.ladder text { font: 12px var(--sans); fill: var(--muted); font-variant-numeric: tabular-nums; }
.ladder .axis { stroke: var(--axis); stroke-width: 1; }
.ladder .lvl { stroke: var(--ink2); stroke-width: 2.5; stroke-linecap: round; }
.ladder .lvl.empty { stroke: var(--axis); }
.ladder .lead { stroke: var(--axis); stroke-width: 1; }
.ladder .el { fill: var(--ink2); }
.ladder .name { fill: var(--muted); }
.ladder .can .name { fill: var(--ink); font-weight: 600; }
.ladder .on .lvl { stroke: var(--accent); stroke-width: 4; }
.ladder .on .el { fill: var(--accent); }
.ladder .on .name { fill: var(--accent); }
.ladder .gap { stroke: var(--ink2); stroke-width: 1; }
.ladder .gaptext { fill: var(--ink); font-weight: 650; }
.ladder .hit { fill: transparent; }
.ladder .can .hit { cursor: pointer; }
.figtitle { font-weight: 600; font-size: .95rem; margin: 0 0 10px; }
.figtitle.second { margin-top: 24px; }
figcaption, .caption { font-size: .92rem; color: var(--ink2); margin-top: 10px; }
.fine { font-size: .8rem; color: var(--muted); margin: 8px 0 0; }
.viewer { position: relative; width: 100%; aspect-ratio: 1 / .88; min-height: 260px; border-radius: 10px; overflow: hidden; cursor: grab; touch-action: pan-y; user-select: none; -webkit-user-select: none; }
.viewer:active { cursor: grabbing; }
.viewer.wide { aspect-ratio: 3 / 2; }
.viewer svg.mol, .viewer .glbox { position: absolute; inset: 0; width: 100%; height: 100%; }
.mol .bo { stroke: var(--card); stroke-linecap: butt; }
.mol .bi { stroke: var(--bond); stroke-linecap: butt; }
.mol .at { stroke: var(--atom-edge); }
.mol .ar { stroke: var(--accent); fill: var(--accent); stroke-linecap: round; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
button, select { font: inherit; font-size: .9rem; color: var(--ink); background: var(--soft); border: 1px solid var(--line); border-radius: 8px; padding: 6px 11px; cursor: pointer; }
select { max-width: 100%; min-width: 0; flex: 1 1 9rem; }
button:hover, select:hover { border-color: var(--axis); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
label.range { display: inline-flex; align-items: center; gap: 8px; font-size: .86rem; color: var(--ink2); }
input[type=range] { accent-color: var(--accent); width: 110px; }
.spectrum { width: 100%; border-radius: 8px; }
.spectrum svg { display: block; width: 100%; height: auto; touch-action: pan-y; }
.spectrum text { font: 11.5px var(--sans); fill: var(--muted); font-variant-numeric: tabular-nums; }
.spectrum .grid { stroke: var(--line); stroke-width: 1; }
.spectrum .axis { stroke: var(--axis); stroke-width: 1; }
.spectrum .area { fill: var(--ink); opacity: .07; }
.spectrum .curve { fill: none; stroke: var(--ink); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.spectrum .stick { stroke: var(--ink2); stroke-width: 1.25; opacity: .55; }
.spectrum .sel line { stroke: var(--accent); stroke-width: 1.5; }
.spectrum .sel circle { fill: var(--accent); stroke: var(--card); stroke-width: 2; }
.spectrum .sel text { fill: var(--ink); font-weight: 650; font-size: 12px; }
.spectrum .sel rect { fill: var(--card); }
.spectrum .hov line { stroke: var(--ink2); stroke-width: 1; }
.spectrum .hov circle { fill: var(--ink); stroke: var(--card); stroke-width: 2; }
.spectrum .hit { fill: transparent; cursor: pointer; }
details { margin-top: 16px; }
summary { cursor: pointer; color: var(--accent); font-size: .95rem; }
.tablewrap { overflow-x: auto; margin-top: 10px; background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
table { border-collapse: collapse; width: 100%; font-size: .88rem; }
th, td { text-align: left; padding: 7px 12px; vertical-align: top; }
th { color: var(--muted); font-weight: 500; font-size: .8rem; white-space: nowrap; }
td { border-top: 1px solid var(--line); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.on td { background: var(--accent-soft); }
#keys-table td:first-child code { white-space: nowrap; overflow-wrap: normal; }
@media (max-width: 640px) {
  #also thead { display: none; }
  #also table, #also tbody { display: block; }
  #also tr { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 12px; padding: 9px 12px; border-top: 1px solid var(--line); }
  #also tr:first-child { border-top: 0; }
  #also td { border: 0; padding: 0; }
  #also td.n { white-space: normal; overflow-wrap: anywhere; margin-left: auto; }
  #also td:nth-child(3) { flex: 1 1 100%; }
}
td button { padding: 1px 9px; font-size: .84rem; font-variant-numeric: tabular-nums; }
.sw { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 7px; vertical-align: -1px; }
.k-setup { background: var(--k-setup); } .k-integrals { background: var(--k-integrals); } .k-grid { background: var(--k-grid); }
.k-linalg { background: var(--k-linalg); } .k-control { background: var(--k-control); }
/* the four parts of the integral work: K has the kind's own color, J a lighter one, the time J and K share is striped in both */
.k-int-k { background: var(--k-integrals); } .k-int-j { background: var(--k-int-j); } .k-int-other { background: var(--k-int-other); }
.k-int-shared { background: repeating-linear-gradient(135deg, var(--k-int-j) 0 3.5px, var(--k-integrals) 3.5px 7px); }
.k-int-all { background: linear-gradient(90deg, var(--k-int-j) 0 50%, var(--k-integrals) 50% 100%); }
.k-unattributed { background: repeating-linear-gradient(135deg, var(--k-na) 0 2px, transparent 2px 5px); box-shadow: inset 0 0 0 1px var(--k-na); }
.tbar { display: flex; gap: 2px; width: 100%; }
.tbar .seg { min-width: 3px; border-radius: 4px; cursor: default; }
.tbar.tall { height: 28px; }
.tbar.tall .seg { display: flex; align-items: center; font-size: 12px; font-weight: 650; color: #fff; overflow: hidden; white-space: nowrap; }
.tbar.tall .seg.lab { padding-left: 8px; }
.tbar.tall .seg.k-control, .tbar.tall .seg.k-unattributed, .tbar.tall .seg.k-int-j { color: #0b0b0b; }
.tbar.tall .seg.k-int-shared span { background: rgba(255, 255, 255, .88); color: #0b0b0b; border-radius: 3px; padding: 0 4px; margin-left: -4px; }
.tbar .grp { display: flex; gap: 0; min-width: 3px; }
.tbar .grp .seg { border-radius: 0; min-width: 2px; }
.tbar .grp .seg:first-child { border-radius: 4px 0 0 4px; } .tbar .grp .seg:last-child { border-radius: 0 4px 4px 0; } .tbar .grp .seg:only-child { border-radius: 4px; }
.tbar .seg:hover, .tbar .seg:focus-visible { filter: brightness(1.12); outline: 2px solid var(--ink); outline-offset: 1px; }
.legend { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 6px 22px; margin-top: 14px; font-size: .9rem; }
.legend .item { display: grid; grid-template-columns: auto 1fr auto auto; gap: 0 8px; align-items: baseline; }
.legend .item .sw { margin: 0; align-self: center; }
.legend .v { font-variant-numeric: tabular-nums; font-weight: 600; }
.legend .p { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 3.2em; text-align: right; }
.legend .w { grid-column: 2 / -1; font-size: .78rem; color: var(--muted); line-height: 1.35; margin-bottom: 4px; }
.legend { align-items: start; }
.legend .parts { grid-column: 2 / -1; display: grid; grid-template-columns: auto 1fr auto auto; gap: 3px 8px; align-items: baseline; font-size: .84rem; margin: 2px 0 4px; }
.legend .parts .sw { margin: 0; align-self: center; }
.legend .parts .w { grid-column: 2 / -1; margin: -2px 0 2px; }
.stage { display: grid; grid-template-columns: minmax(0, 17rem) minmax(0, 1fr) 4.6rem; gap: 4px 14px; align-items: center; padding: 7px 0; border-top: 1px solid var(--line); font-size: .9rem; }
.stage:first-child { border-top: 0; }
.stage .s { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.stage .tbar { height: 12px; }
.stage .tbar .seg, .stage .tbar .grp .seg:first-child, .stage .tbar .grp .seg:last-child { border-radius: 0; }
.stage .tbar > .seg:last-child, .stage .tbar > .grp:last-child > .seg:last-child { border-radius: 0 4px 4px 0; }
@media (max-width: 640px) { .stage { grid-template-columns: minmax(0, 1fr) 4.6rem; } .stage .name { grid-column: 1 / -1; } }
.bitrow { display: grid; grid-template-columns: 6.2rem minmax(0, 1fr) auto; gap: 2px 16px; align-items: baseline; padding: 8px 0; }
.bitrow + .bitrow { border-top: 1px solid var(--line); }
.bitrow .who { font-weight: 600; }
.bitrow .hex { font-family: var(--mono); font-size: 1.02rem; overflow-wrap: anywhere; }
.bitrow .dec { grid-column: 2; font-size: .84rem; color: var(--ink2); font-variant-numeric: tabular-nums; }
.bitrow .t { font-size: .84rem; color: var(--ink2); font-variant-numeric: tabular-nums; white-space: nowrap; }
.bits { display: grid; grid-template-columns: repeat(64, minmax(0, 1fr)); gap: 1px; margin: 5px 0 1px; grid-column: 2 / -1; max-width: 560px; }
.bits i { height: 12px; border-radius: 1.5px; background: var(--line); }
.bits i.one { background: var(--ink2); }
.bits i.diff { background: var(--bad); }
.bits i.gap { margin-right: 3px; }
.bitkey { grid-column: 2 / -1; font-size: .76rem; color: var(--muted); }
.verdict { display: flex; gap: 10px; align-items: flex-start; margin: 12px 0 0; padding-top: 12px; border-top: 1px solid var(--line); max-width: none; }
.verdict svg { flex: none; margin-top: 2px; }
.kv { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 0 18px; font-size: .95rem; }
.kv > div { padding: 8px 0; border-top: 1px solid var(--line); }
.kv > div:nth-child(-n+3) { border-top: 0; }
.kv .n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.kv .big { font-weight: 650; font-size: 1.1rem; }
.kv .t { color: var(--ink2); font-size: .86rem; }
.codebox { position: relative; }
pre { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; overflow-x: auto; line-height: 1.55; margin: 0 0 12px; font-size: 13.5px; tab-size: 4; }
pre .c { color: var(--muted); }
#copy { position: absolute; top: 9px; right: 9px; font-size: .78rem; padding: 3px 9px; }
ul { padding-left: 1.15rem; max-width: 46rem; margin: 0 0 14px; }
li { margin: 0 0 9px; }
footer { margin-top: 64px; padding-top: 16px; border-top: 1px solid var(--line); font-size: .8rem; color: var(--muted); }
footer p { max-width: none; margin-bottom: 6px; }
.tip { position: fixed; z-index: 20; pointer-events: none; background: var(--ink); color: var(--card); padding: 6px 10px; border-radius: 8px; font-size: 12.5px; line-height: 1.4; max-width: 300px; box-shadow: 0 4px 18px rgba(0, 0, 0, .22); }
.tip b { font-weight: 650; font-size: 13.5px; }
.tip span { opacity: .82; }
@media print { body { background: #fff; } .controls, #copy, .tip { display: none; } section { break-inside: avoid; } }
</style>
</head>
<body>
<main>
<header>
  <p class="eyebrow" id="eyebrow"></p>
  <h1 id="title"></h1>
  <p class="lede" id="lede"></p>
  <div class="tiles" id="tiles"></div>
  <div id="alerts"></div>
</header>

<section id="vibrations">
  <h2>The vibrations</h2>
  <p id="vib-intro"></p>
  <div class="split">
    <figure class="card">
      <div class="viewer" id="viewer"></div>
      <div class="controls">
        <button type="button" id="prev" aria-label="Previous mode" title="Previous mode">&larr;</button>
        <select id="mode-select" aria-label="Normal mode"></select>
        <button type="button" id="next" aria-label="Next mode" title="Next mode">&rarr;</button>
        <button type="button" id="play"></button>
        <label class="range">Amplitude <input type="range" id="amp" min="0.1" max="0.8" step="0.05" value="0.35"></label>
      </div>
      <figcaption id="mode-caption"></figcaption>
      <p class="fine" id="viewer-note"></p>
    </figure>
    <figure class="card">
      <div class="figtitle" id="spec-title"></div>
      <div class="spectrum" id="spectrum" tabindex="0" role="group"></div>
      <div class="controls">
        <label class="range">Line width <input type="range" id="fwhm" min="4" max="60" step="2" value="20"> <output id="fwhm-out"></output></label>
      </div>
      <figcaption id="spec-caption"></figcaption>
    </figure>
  </div>
  <details><summary id="modes-summary"></summary><div class="tablewrap" id="mode-table"></div></details>
  <h3>Also in the same result</h3>
  <p id="also-intro"></p>
  <div class="tablewrap" id="also"></div>
</section>

<section id="orbitals">
  <h2>The frontier orbitals</h2>
  <p id="orb-intro"></p>
  <div class="split wide-first" id="orb-split">
    <figure class="card">
      <div class="viewer wide" id="orb-viewer"></div>
      <div class="controls">
        <div class="pick" id="orb-buttons" role="group" aria-label="Orbital"></div>
        <label class="range">Surface <input type="range" id="orb-share" min="40" max="90" step="5" value="75"> <output id="orb-share-out"></output></label>
      </div>
      <figcaption id="orb-caption"></figcaption>
      <p class="fine" id="orb-note"></p>
    </figure>
    <figure class="card">
      <div class="figtitle" id="ladder-title"></div>
      <div class="ladder" id="ladder"></div>
      <figcaption id="ladder-caption"></figcaption>
    </figure>
  </div>
</section>

<section id="time">
  <h2>Where the time went</h2>
  <p id="time-intro"></p>
  <figure class="card">
    <div class="figtitle" id="time-title"></div>
    <div id="kindbar"></div>
    <div class="legend" id="legend"></div>
    <div class="figtitle second">The same seconds by stage of the calculation</div>
    <div id="stagebars"></div>
  </figure>
  <p id="time-groups" style="margin-top:14px"></p>
  <details><summary id="keys-summary"></summary><div class="tablewrap" id="keys-table"></div></details>
</section>

<section id="bits">
  <h2>Same bits at any thread count</h2>
  <p id="bits-intro"></p>
  <div class="card" id="bits-card"></div>
  <p id="bits-note2" style="margin-top:14px"></p>
  <p id="bits-note"></p>
</section>

<section id="water">
  <h2>In water</h2>
  <p id="water-intro"></p>
  <div class="card" id="water-card"></div>
  <p id="water-note" style="margin-top:14px"></p>
</section>

<section id="code">
  <h2>The code</h2>
  <p id="code-intro"></p>
  <div class="codebox"><button type="button" id="copy">Copy</button><pre><code id="code-main"></code></pre></div>
  <p id="code-more"></p>
  <pre><code id="code-rest"></code></pre>
</section>

<section id="try-next">
  <h2>What to try next</h2>
  <ul id="next-list"></ul>
  <p id="limits"></p>
</section>

<footer id="footer"></footer>
</main>
<div class="tip" id="tip" hidden></div>
<noscript><p style="padding:16px">This page draws its figures with JavaScript. The numbers are also in linus_tour.json, next to this file.</p></noscript>
<script type="application/json" id="tour-data">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("tour-data").textContent);
const M = D.molecule, V = D.vibrations, T = D.timings, B = D.threads_check, S = D.solvent, K = D.links;
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const mq = (q) => !!(window.matchMedia && window.matchMedia(q).matches);
const reduceMotion = mq("(prefers-reduced-motion: reduce)"), coarse = mq("(pointer: coarse)");
const HOWTO = coarse ? "Drag sideways to rotate." : "Drag to rotate; hold Ctrl and scroll to zoom.";
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---------------------------------------------------------------- small helpers
function fill(e, attrs, kids) {
  for (const k in attrs || {}) {
    const v = attrs[k];
    if (v === null || v === undefined || v === false) continue;
    if (k === "text") e.textContent = v;
    else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c !== null && c !== undefined && c !== false) e.appendChild(typeof c === "object" ? c : document.createTextNode(String(c)));
  return e;
}
const h = (tag, attrs, ...kids) => fill(document.createElement(tag), attrs, kids);
const sv = (tag, attrs, ...kids) => fill(document.createElementNS(NS, tag), attrs, kids);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// escaped text in which `x` is code and [text](https://...) is a link
const rich = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g, '<a href="$2">$1</a>');
const put = (id, s) => { $(id).innerHTML = rich(s); };
const fx = (x, d) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const sec = (x) => (x >= 99.95 ? x.toFixed(0) : x >= 9.995 ? x.toFixed(1) : x >= 0.005 ? x.toFixed(2) : "under 0.01");
const pct = (x) => (x >= 0.0995 ? Math.round(100 * x) + "%" : x >= 0.0005 ? (100 * x).toFixed(1) + "%" : "under 0.1%");
const count = (n, word) => n + " " + (n === 1 ? word : word.replace(/y$/, "ie") + "s");
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const CM1 = "cm⁻¹";
const nThreads = D.tour.threads, nModes = V.frequencies.length;
const freqText = (f, d) => (f < 0 ? Math.abs(f).toFixed(d) + "i" : f.toFixed(d));
const atomLabel = (i) => M.symbols[i] + (i + 1);
const list = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);

const tip = $("tip");
function showTip(ev, strong, rest) {
  tip.replaceChildren(h("b", { text: strong }), h("br"), h("span", { text: rest }));
  tip.hidden = false;
  const r = tip.getBoundingClientRect(), pad = 12;
  let x = ev.clientX + 14, y = ev.clientY - r.height - 12;
  if (x + r.width > innerWidth - pad) x = ev.clientX - r.width - 14;
  if (x < pad) x = pad;
  if (y < pad) y = ev.clientY + 18;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function tipAt(el, strong, rest) {
  const r = el.getBoundingClientRect();
  showTip({ clientX: r.left + r.width / 2, clientY: r.top }, strong, rest);
}
const hideTip = () => { tip.hidden = true; };
addEventListener("scroll", hideTip, { passive: true });

// ---------------------------------------------------------------- header
$("eyebrow").textContent = "linus " + D.versions.linus + " · tour";
$("title").textContent = cap(M.name) + " at " + D.model.label;
put("lede", "`linus_tour.py` ran " + count(D.summary.steps.length, "calculation") + " on this machine in " + sec(D.tour.compute_s) +
  " s, on " + count(nThreads, "thread") + (D.machine.cpu_model ? " (" + D.machine.cpu_model + ")" : "") +
  ". Every number on this page comes from those runs. The data are embedded in this file and saved next to it as `linus_tour.json`.");

const strongest = V.strongest;
function tile(label, value, unit, sub, mono) {
  return h("div", { class: "tile" }, h("div", { class: "lab", text: label }),
    h("div", { class: "val" }, value, unit ? h("small", { text: " " + unit }) : null), h("div", { class: "sub" + (mono ? " mono" : ""), text: sub }));
}
const OR = D.orbitals, EV = (x) => fx(x, 2) + " eV";
const fmin = Math.min.apply(null, V.frequencies);
$("tiles").append(
  tile("Energy", fx(V.energy, 6), "Eh", M.formula + ", " + count(M.natoms, "atom") + ", " + V.nbf + " basis functions"),
  tile("Vibrational analysis", sec(V.wall_s), "s", "energy, gradient, analytic Hessian, " + count(nModes, "frequency") + (V.has_ir ? " and IR intensities" : "")),
  V.has_ir
    ? tile("Strongest IR band", Math.round(V.frequencies[strongest]), CM1, Math.round(V.ir_intensities[strongest]) + " km/mol; the lowest mode is at " + freqText(fmin, 0) + " " + CM1)
    : tile("Lowest mode", freqText(fmin, 0), CM1, "no IR intensities in this run"),
  OR && OR.gap_ev !== null ? tile("HOMO\u2013LUMO gap", OR.gap_ev.toFixed(2), "eV", "HOMO " + EV(OR.ladder.find((l) => l.index === OR.homo).energy_ev) + ", LUMO " + EV(OR.ladder.find((l) => l.index === OR.lumo).energy_ev) + (OR.spin ? " (" + OR.spin + " spin)" : ""))
    : tile("HOMO\u2013LUMO gap", "No result", "", "the orbitals are missing"),
  B ? tile("1 thread and " + count(B.threads_n, "thread"), B.identical ? "Same bits" : "Different bits", "", B.hex_n, true)
    : tile("Thread counts", "Not compared", "", nThreads === 1 ? "the tour ran on one thread" : "a step failed"),
  S ? tile("In water (C-PCM)", fx(S.delta_kcal_mol, 1), "kcal/mol", "relative to the gas phase")
    : tile("In water (C-PCM)", "No result", "", "the step failed")
);

function alertBox(text, bad) { const p = h("p", { class: "alert" + (bad ? " bad" : "") }); p.innerHTML = rich(text); $("alerts").append(p); }
if (V.n_imaginary > 0) {
  alertBox(count(V.n_imaginary, "frequency") + (V.n_imaginary === 1 ? " is" : " are") +
    " imaginary (written with an i, and stored as negative numbers). At this level of theory the structure is not a minimum. The tour does not optimize the geometry.");
}
if (V.max_gradient !== null && V.max_gradient > 1e-3) {
  alertBox("The geometry is not a stationary point at this level of theory: the largest gradient component is " + V.max_gradient.toExponential(1) +
    " Eh/bohr. Harmonic frequencies are defined at a stationary point, so read the low ones with care.");
}
for (const w of V.warnings || []) alertBox("linus warning: " + w);
for (const f of D.failures || []) alertBox("The step “" + f.step + "” failed: " + f.error + " Problems can be reported at [the linus issue tracker](" + K.issues + ").", true);

// ---------------------------------------------------------------- the molecule and its modes
const N = M.natoms, AX = M.display_axes, CEN = M.display_center;
const toView = (p, shift) => {
  const q = shift ? [p[0] - CEN[0], p[1] - CEN[1], p[2] - CEN[2]] : p;
  return [0, 1, 2].map((r) => AX[r][0] * q[0] + AX[r][1] * q[1] + AX[r][2] * q[2]);
};
const X0 = M.geometry_angstrom.map((p) => toView(p, true));
const MODES = V.normal_modes_cartesian.map((m) => m.map((v) => toView(v, false)));
const MMAX = MODES.map((m) => Math.max.apply(null, m.map((v) => Math.hypot(v[0], v[1], v[2]))) || 1);
const ELEMENTS = { H: ["#ffffff", .31], B: ["#ffb5b5", .84], C: ["#909090", .76], N: ["#3050f8", .71], O: ["#ff0d0d", .66], F: ["#90e050", .57],
  Si: ["#f0c8a0", 1.11], P: ["#ff8000", 1.07], S: ["#e6c62e", 1.05], Cl: ["#1ff01f", 1.02], Br: ["#a62929", 1.2], I: ["#940094", 1.39] };
const elem = (s) => ELEMENTS[s] || ["#d28ad2", 1.3];
const st = { mode: strongest, playing: !reduceMotion, amp: 0.35, fwhm: 20 };

function mix(hex, other, t) {
  const a = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)), b = [1, 3, 5].map((i) => parseInt(other.slice(i, i + 2), 16));
  return "rgb(" + a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",") + ")";
}

// The page's own drawing: an orthographic ball-and-stick projection in SVG, sorted by depth.
function SvgMol(host, opt) {
  const svg = sv("svg", { class: "mol", role: "img", "aria-label": "Ball-and-stick drawing of " + M.name });
  host.appendChild(svg);
  const ext = Math.max.apply(null, X0.map((p) => Math.hypot(p[0], p[1], p[2]))) + 1.25;
  svg.setAttribute("viewBox", [-ext, -ext * .88, 2 * ext, 2 * ext * .88].map((v) => v.toFixed(3)).join(" "));
  let defs = "<defs>";
  for (const s of new Set(M.symbols)) {
    const c = elem(s)[0], id = "lt-" + s;
    defs += '<radialGradient id="' + id + '" cx="34%" cy="30%" r="75%"><stop offset="0" stop-color="' + mix(c, "#ffffff", .62) +
      '"/><stop offset=".55" stop-color="' + c + '"/><stop offset="1" stop-color="' + mix(c, "#000000", .3) + '"/></radialGradient>';
  }
  defs += "</defs>";
  let R = [1, 0, 0, 0, 1, 0, 0, 0, 1], P = X0, arrows = null;
  const rot = (p) => [R[0] * p[0] + R[1] * p[1] + R[2] * p[2], R[3] * p[0] + R[4] * p[1] + R[5] * p[2], R[6] * p[0] + R[7] * p[1] + R[8] * p[2]];
  const f = (v) => v.toFixed(3);
  const radius = (i, z) => (.2 + .26 * Math.min(elem(M.symbols[i])[1], 1.3)) * (1 + .105 * z / ext);
  function draw() {
    const Q = P.map(rot), items = [];
    for (let i = 0; i < N; i++) items.push([Q[i][2], 0, i]);
    M.bonds.forEach((b, k) => items.push([(Q[b[0]][2] + Q[b[1]][2]) / 2, 1, k]));
    items.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    let s = defs;
    for (const it of items) {
      if (it[1]) {
        const ia = M.bonds[it[2]][0], ib = M.bonds[it[2]][1], a = Q[ia], b = Q[ib];
        const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1, ta = .85 * radius(ia, a[2]) / len, tb = .85 * radius(ib, b[2]) / len;
        if (ta + tb >= 1) continue;
        const xy = ' x1="' + f(a[0] + (b[0] - a[0]) * ta) + '" y1="' + f(-(a[1] + (b[1] - a[1]) * ta)) + '" x2="' + f(b[0] - (b[0] - a[0]) * tb) + '" y2="' + f(-(b[1] - (b[1] - a[1]) * tb)) + '"';
        s += '<line class="bo" stroke-width=".25"' + xy + '/><line class="bi" stroke-width=".15"' + xy + "/>";
      } else {
        const q = Q[it[2]], sym = M.symbols[it[2]], r = radius(it[2], q[2]);
        s += '<circle class="at" stroke-width=".03" cx="' + f(q[0]) + '" cy="' + f(-q[1]) + '" r="' + f(r) + '" fill="url(#lt-' + sym + ')"/>';
      }
    }
    for (const ar of arrows || []) {
      const a = rot(ar[0]), b = rot(ar[1]), dx = b[0] - a[0], dy = -(b[1] - a[1]), len = Math.hypot(dx, dy);
      if (len < .12) continue;
      const ux = dx / len, uy = dy / len, hx = b[0] - ux * .22, hy = -b[1] - uy * .22;
      s += '<line class="ar" stroke-width=".07" x1="' + f(a[0]) + '" y1="' + f(-a[1]) + '" x2="' + f(hx) + '" y2="' + f(hy) + '"/>' +
        '<polygon class="ar" stroke-width="0" points="' + [b[0], -b[1], hx - uy * .12, hy + ux * .12, hx + uy * .12, hy - ux * .12].map(f).join(" ") + '"/>';
    }
    svg.innerHTML = s;
  }
  function turn(ax, ay) {
    const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
    const m = [cy, sx * sy, cx * sy, 0, cx, -sx, -sy, sx * cy, cx * cy], o = new Array(9);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = m[3 * r] * R[c] + m[3 * r + 1] * R[3 + c] + m[3 * r + 2] * R[6 + c];
    R = o;
  }
  let drag = null;
  const down = (e) => { drag = [e.clientX, e.clientY]; try { svg.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ } };
  const move = (e) => {
    if (!drag) return;
    turn((e.clientY - drag[1]) * .011, (e.clientX - drag[0]) * .011);
    drag = [e.clientX, e.clientY];
    draw();
  };
  const up = () => { drag = null; };
  svg.addEventListener("pointerdown", down); svg.addEventListener("pointermove", move);
  svg.addEventListener("pointerup", up); svg.addEventListener("pointercancel", up);
  if (opt.tilt) turn(opt.tilt * Math.PI / 180, 0);
  draw();
  return {
    gl: false,
    set(p, a) { P = p; arrows = a; draw(); },
    surfaces() {},
    theme() {},
    destroy() { svg.remove(); },
  };
}

// The same molecule with 3Dmol.js (WebGL), used when the script loads. The page turns the view
// itself, so that the wheel and vertical swipes keep scrolling the page.
function GlMol(host, opt) {
  const thin = !!opt.thin;
  const box = h("div", { class: "glbox" });
  host.appendChild(box);
  try {
    const viewer = window.$3Dmol.createViewer(box, { backgroundColor: css("--card"), antialias: true, nomouse: true });
    if (!viewer) throw new Error("no WebGL");
    const pad = (s, n) => (" ".repeat(n) + s).slice(-n);
    let mb = String(M.name).replace(/\s+/g, " ") + "\n  linus_tour\n\n" + pad(String(N), 3) + pad(String(M.bonds.length), 3) + "  0  0  0  0  0  0  0  0999 V2000\n";
    X0.forEach((p, i) => { mb += pad(p[0].toFixed(4), 10) + pad(p[1].toFixed(4), 10) + pad(p[2].toFixed(4), 10) + " " + (M.symbols[i] + "   ").slice(0, 3) + " 0  0  0  0  0  0  0  0  0  0  0  0\n"; });
    M.bonds.forEach((b) => { mb += pad(String(b[0] + 1), 3) + pad(String(b[1] + 1), 3) + "  1  0  0  0  0\n"; });
    let model = N < 1000 ? viewer.addModel(mb + "M  END\n$$$$\n", "sdf") : null;
    if (!model || model.selectedAtoms({}).length !== N) {
      viewer.removeAllModels();
      model = viewer.addModel(N + "\n\n" + X0.map((p, i) => M.symbols[i] + " " + p.map((v) => v.toFixed(5)).join(" ")).join("\n") + "\n", "xyz");
    }
    const atoms = model.selectedAtoms({});
    if (atoms.length !== N) throw new Error("atom count");
    const STYLE = thin ? { stick: { radius: .09, colorscheme: "Jmol" }, sphere: { scale: .2, colorscheme: "Jmol" } }
      : { stick: { radius: .13, colorscheme: "Jmol" }, sphere: { scale: .27, colorscheme: "Jmol" } };
    model.setStyle({}, STYLE);
    viewer.zoomTo();
    if (opt.tilt) viewer.rotate(opt.tilt, "x");
    viewer.zoom(opt.zoom || .95); viewer.render();
    let drag = null;
    box.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; try { box.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ } });
    box.addEventListener("pointermove", (e) => {
      if (!drag) return;
      viewer.rotate((e.clientX - drag[0]) * .55, "vy"); viewer.rotate((e.clientY - drag[1]) * .55, "vx");
      drag = [e.clientX, e.clientY];
    });
    const up = () => { drag = null; };
    box.addEventListener("pointerup", up); box.addEventListener("pointercancel", up);
    box.addEventListener("wheel", (e) => { if (!e.ctrlKey) return; e.preventDefault(); viewer.zoom(e.deltaY < 0 ? 1.08 : 1 / 1.08); }, { passive: false });
    let arrowShapes = [], lobes = [];
    const drop = (shapes) => { for (const s of shapes) { try { viewer.removeShape(s); } catch (err) { /* already gone */ } } };
    return {
      gl: true,
      set(p, a) {
        for (let i = 0; i < N; i++) { atoms[i].x = p[i][0]; atoms[i].y = p[i][1]; atoms[i].z = p[i][2]; }
        model.setStyle({}, STYLE);
        if (arrowShapes.length) { drop(arrowShapes); arrowShapes = []; }
        if (a && a.length) {
          const col = css("--accent");
          arrowShapes = a.map((ar) => viewer.addArrow({ start: { x: ar[0][0], y: ar[0][1], z: ar[0][2] }, end: { x: ar[1][0], y: ar[1][1], z: ar[1][2] }, radius: .055, radiusRatio: 2.4, mid: .72, color: col }));
        }
        viewer.render();
      },
      // an orbital as two isosurfaces of a cube file's text: +iso and -iso
      surfaces(cube, iso) {
        drop(lobes); lobes = [];
        if (cube) {
          const vol = new window.$3Dmol.VolumeData(cube, "cube");
          lobes = [viewer.addIsosurface(vol, { isoval: iso, color: css("--orb-plus"), opacity: .84, smoothness: 3 }),
            viewer.addIsosurface(vol, { isoval: -iso, color: css("--orb-minus"), opacity: .84, smoothness: 3 })];
        }
        viewer.render();
      },
      theme() { viewer.setBackgroundColor(css("--card")); viewer.render(); },
      destroy() { box.remove(); },
    };
  } catch (err) {
    box.remove();
    throw err;
  }
}

// Every view starts as the page's own drawing and becomes a 3Dmol.js view when the script has loaded.
const VIEWS = [];
function addView(hostId, opt, refresh) {
  const v = { host: $(hostId), opt: opt, refresh: refresh, r: SvgMol($(hostId), opt) };
  VIEWS.push(v);
  return v;
}
function load3Dmol() {
  const s = document.createElement("script");
  s.src = "__3DMOL_SRC__"; s.integrity = "__3DMOL_SRI__"; s.crossOrigin = "anonymous"; s.referrerPolicy = "no-referrer";
  s.onload = () => {
    for (const v of VIEWS) {
      let state = "gl";
      try { const g = GlMol(v.host, v.opt); v.r.destroy(); v.r = g; } catch (err) { state = "nogl"; }
      v.refresh(state);
    }
  };
  s.onerror = () => { for (const v of VIEWS) v.refresh("offline"); };
  document.head.appendChild(s);
}
if (window.matchMedia) {
  const dark = window.matchMedia("(prefers-color-scheme: dark)"), again = () => { for (const v of VIEWS) v.r.theme(); };
  if (dark.addEventListener) dark.addEventListener("change", again); else if (dark.addListener) dark.addListener(again);
}
const WHY = {
  offline: "3Dmol.js could not be loaded (the page is offline, or the script was blocked)",
  nogl: "3Dmol.js could not start here (no WebGL)",
};

// ---------------------------------------------------------------- the vibrating molecule
function displaced(a) {
  const d = MODES[st.mode], k = a / MMAX[st.mode];
  return X0.map((p, i) => [p[0] + k * d[i][0], p[1] + k * d[i][1], p[2] + k * d[i][2]]);
}
function arrowsNow() {
  const d = MODES[st.mode], k = (.8 + 1.4 * st.amp) / MMAX[st.mode], out = [];
  for (let i = 0; i < N; i++) {
    if (Math.hypot(d[i][0], d[i][1], d[i][2]) < .14 * MMAX[st.mode]) continue;
    out.push([X0[i], [X0[i][0] + k * d[i][0], X0[i][1] + k * d[i][1], X0[i][2] + k * d[i][2]]]);
  }
  return out;
}
let phase = 0, lastT = 0, onScreen = true;
const vibView = addView("viewer", {}, (state) => {
  $("viewer-note").textContent = (state === "gl" ? HOWTO + " Drawn with 3Dmol.js."
    : state === "own" ? "Drag to rotate." : "Drag to rotate. " + WHY[state] + ", so this is the page's own drawing.") + " The amplitude is exaggerated.";
  rest();
});
function rest() { vibView.r.set(X0, st.playing ? null : arrowsNow()); }
function tick(ts) {
  requestAnimationFrame(tick);
  const dt = Math.min(.1, (ts - lastT) / 1000);
  lastT = ts;
  if (!st.playing || !onScreen) return;
  phase += dt * 2 * Math.PI / 1.25;
  vibView.r.set(displaced(st.amp * Math.sin(phase)), null);
}
if ("IntersectionObserver" in window) new IntersectionObserver((es) => { onScreen = es[0].isIntersecting; }).observe($("viewer"));

// ---------------------------------------------------------------- the spectrum
const FR = V.frequencies, IT = V.ir_intensities;
const REAL = []; FR.forEach((f, i) => { if (f > 0) REAL.push(i); });
function niceStep(x) { const p = Math.pow(10, Math.floor(Math.log10(x))), r = x / p; return (r <= 1 ? 1 : r <= 2 ? 2 : r <= 5 ? 5 : 10) * p; }
let spec = null;
function drawSpectrum() {
  const host = $("spectrum");
  const W = Math.max(280, Math.floor(host.clientWidth)), H = W < 520 ? 282 : 352;
  const m = { l: 52, r: 14, t: 46, b: 44 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const top = REAL.length ? Math.max.apply(null, REAL.map((i) => FR[i])) : 1000;
  const x1 = Math.max(1000, Math.ceil((top + 100) / 500) * 500);
  const X = (f) => m.l + (x1 - f) / x1 * pw;
  const g = st.fwhm / 2, KK = 100 / Math.LN10 / Math.PI;       // epsilon = (100 / ln 10) A L(x), L a unit-area Lorentzian
  const peak = (i) => (V.has_ir ? KK * IT[i] / g : 1);
  const xs = [], n = Math.max(240, pw * 2);
  for (let k = 0; k <= n; k++) xs.push(x1 * k / n);
  for (const i of REAL) xs.push(FR[i]);
  xs.sort((a, b) => a - b);
  const ys = xs.map((x) => { if (!V.has_ir) return 0; let y = 0; for (const i of REAL) { const d = x - FR[i]; y += KK * IT[i] * g / (d * d + g * g); } return y; });
  let ymax = V.has_ir ? Math.max.apply(null, ys) : 1;
  if (!(ymax > 0)) ymax = 1;
  const step = niceStep(ymax / 3.4), ytop = step * Math.ceil(ymax * 1.04 / step);
  const Y = (v) => m.t + ph - v / ytop * ph;
  const svg = sv("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
    "aria-label": "Infrared spectrum: " + count(REAL.length, "mode") + " between 0 and " + x1 + " wavenumbers. The table below the figure lists them." });
  for (let v = 0; v <= ytop + step / 2; v += step) {
    svg.append(sv("line", { class: v ? "grid" : "axis", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
    if (V.has_ir) svg.append(sv("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", text: Math.round(v).toLocaleString("en-US") }));
  }
  for (let f = 0; f <= x1; f += (pw < 380 ? 1000 : 500)) {
    svg.append(sv("line", { class: "axis", x1: X(f), x2: X(f), y1: m.t + ph, y2: m.t + ph + 5 }),
      sv("text", { x: X(f), y: m.t + ph + 19, "text-anchor": "middle", text: f }));
  }
  svg.append(sv("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", text: "wavenumber, " + CM1 }));
  if (V.has_ir) svg.append(sv("text", { x: 4, y: 12, text: "molar absorptivity, L mol⁻¹ cm⁻¹" }));
  if (V.has_ir) {
    let dl = "";
    xs.forEach((x, k) => { dl += (k ? "L" : "M") + X(x).toFixed(1) + " " + Y(ys[k]).toFixed(1); });
    svg.append(sv("path", { class: "area", d: dl + "L" + X(x1).toFixed(1) + " " + Y(0) + "L" + X(0).toFixed(1) + " " + Y(0) + "Z" }), sv("path", { class: "curve", d: dl }));
  }
  for (const i of REAL) svg.append(sv("line", { class: "stick", x1: X(FR[i]), x2: X(FR[i]), y1: Y(0), y2: Y(Math.min(peak(i), ytop)) }));
  // a few direct labels: the tallest separate peaks of the curve
  const tops = [];
  const perPx = x1 / pw;
  for (let k = 1; k < xs.length - 1; k++) {
    if (!(ys[k] > ys[k - 1] && ys[k] >= ys[k + 1] && ys[k] > .07 * ymax)) continue;
    let alone = true;                                   // no higher point of the curve within 26 px
    for (let j = k - 1; j >= 0 && xs[k] - xs[j] < 26 * perPx && alone; j--) alone = ys[j] <= ys[k];
    for (let j = k + 1; j < xs.length && xs[j] - xs[k] < 26 * perPx && alone; j++) alone = ys[j] <= ys[k];
    if (alone) tops.push(k);
  }
  tops.sort((a, b) => ys[b] - ys[a]);
  const placed = [X(FR[st.mode] > 0 ? FR[st.mode] : -1e9)];
  for (const k of tops) {
    const px = X(xs[k]);
    if (placed.length > 6 || placed.some((q) => Math.abs(q - px) < 46) || px < m.l + 16 || px > W - m.r - 16) continue;
    placed.push(px);
    svg.append(sv("text", { x: px, y: Y(ys[k]) - 7, "text-anchor": "middle", text: Math.round(xs[k]) }));
  }
  const gSel = sv("g", { class: "sel" }), gHov = sv("g", { class: "hov" });
  const hit = sv("rect", { class: "hit", x: m.l, y: m.t - 20, width: pw, height: ph + 20 });
  svg.append(gSel, gHov, hit);
  spec = { W, H, m, X, Y, peak, ytop, gSel, gHov, svg, curveAt: (i) => { let y = 0; for (const j of REAL) { const d = FR[i] - FR[j]; y += KK * IT[j] * g / (d * d + g * g); } return V.has_ir ? y : 1; } };
  const pick = (ev) => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * (W / r.width);
    let near = -1, nd = 1e9, strong = -1, si = -1;
    for (const i of REAL) {
      const d = Math.abs(X(FR[i]) - px);
      if (d < nd) { nd = d; near = i; }
      if (d <= 7 && IT[i] > si) { si = IT[i]; strong = i; }
    }
    return strong >= 0 ? strong : near;
  };
  hit.addEventListener("pointermove", (ev) => {
    const i = pick(ev);
    if (i < 0) return;
    gHov.replaceChildren(sv("line", { x1: X(FR[i]), x2: X(FR[i]), y1: Y(0), y2: m.t }), sv("circle", { cx: X(FR[i]), cy: Y(Math.min(peak(i), ytop)), r: 4 }));
    showTip(ev, FR[i].toFixed(1) + " " + CM1, (V.has_ir ? IT[i].toFixed(1) + " km/mol · " : "") + "mode " + (i + 1) + " · click to show it");
  });
  hit.addEventListener("pointerleave", () => { gHov.replaceChildren(); hideTip(); });
  hit.addEventListener("click", (ev) => { const i = pick(ev); if (i >= 0) select(i); });
  host.replaceChildren(svg);
  markSelection();
}
function markSelection() {
  if (!spec) return;
  const i = st.mode, s = spec;
  s.gSel.replaceChildren();
  if (!(FR[i] > 0)) return;
  const x = s.X(FR[i]), label = FR[i].toFixed(0) + " " + CM1, w = label.length * 7 + 10;
  const lx = Math.min(Math.max(x, s.m.l + w / 2), s.W - s.m.r - w / 2);
  s.gSel.append(sv("line", { x1: x, x2: x, y1: s.Y(0), y2: s.m.t - 4 }),
    sv("rect", { x: lx - w / 2, y: s.m.t - 21, width: w, height: 16, rx: 4 }),
    sv("text", { x: lx, y: s.m.t - 9, "text-anchor": "middle", text: label }),
    sv("circle", { cx: x, cy: s.Y(Math.min(s.peak(i), s.ytop)), r: 5 }));
}
$("spectrum").addEventListener("keydown", (ev) => {
  const k = ev.key;
  if (k === "ArrowLeft" || k === "ArrowUp") { select(Math.min(nModes - 1, st.mode + 1)); ev.preventDefault(); }
  if (k === "ArrowRight" || k === "ArrowDown") { select(Math.max(0, st.mode - 1)); ev.preventDefault(); }
});
$("spectrum").setAttribute("aria-label", "Infrared spectrum. The arrow keys move through the modes.");

// ---------------------------------------------------------------- choosing a mode
const sel = $("mode-select");
FR.forEach((f, i) => sel.append(h("option", { value: i, text: (i + 1) + ": " + freqText(f, 1) + " " + CM1 + (V.has_ir ? " (" + IT[i].toFixed(IT[i] < 10 ? 1 : 0) + " km/mol)" : "") })));
function select(i) {
  st.mode = i; phase = 0;
  sel.value = String(i);
  const mn = V.mode_notes[i] || { atoms: [] };
  let text = "Mode " + (i + 1) + " of " + nModes + ": " + freqText(FR[i], 1) + " " + CM1;
  if (V.has_ir) text += ", IR intensity " + IT[i].toFixed(1) + " km/mol";
  if (V.reduced_masses) text += ", reduced mass " + V.reduced_masses[i].toFixed(2) + " u";
  text += ". ";
  if (mn.atoms.length) text += (mn.atoms.length === 1 ? "The atom that moves most is " : "The atoms that move most are ") + list(mn.atoms.map(atomLabel)) + ". ";
  if (mn.bond) text += "The " + atomLabel(mn.bond[0]) + "–" + atomLabel(mn.bond[1]) + " distance changes most.";
  $("mode-caption").textContent = text;
  document.querySelectorAll("#mode-table tr.on").forEach((r) => r.classList.remove("on"));
  const row = $("mode-row-" + i);
  if (row) row.classList.add("on");
  drawSpectrum();
  rest();
}
$("prev").addEventListener("click", () => select(Math.max(0, st.mode - 1)));
$("next").addEventListener("click", () => select(Math.min(nModes - 1, st.mode + 1)));
sel.addEventListener("change", () => select(+sel.value));
const playBtn = $("play");
const setPlay = (p) => { st.playing = p; playBtn.textContent = p ? "Pause" : "Play"; playBtn.setAttribute("aria-pressed", String(p)); rest(); };
playBtn.addEventListener("click", () => setPlay(!st.playing));
$("amp").addEventListener("input", (e) => { st.amp = +e.target.value; if (!st.playing) rest(); });
$("fwhm").addEventListener("input", (e) => { st.fwhm = +e.target.value; $("fwhm-out").textContent = st.fwhm + " " + CM1; drawSpectrum(); });
$("fwhm-out").textContent = st.fwhm + " " + CM1;

put("vib-intro", "One call to `linus.compute` returned the energy, the gradient, the analytic Hessian and, from it, " +
  count(nModes, "harmonic frequency") + (V.has_ir ? " with " + (nModes === 1 ? "its IR intensity" : "their IR intensities") : "") +
  ". Click a peak of the spectrum, or use the arrows, to see the atoms move in that normal mode.");
$("spec-title").textContent = V.has_ir ? "Infrared spectrum of " + M.name + ", " + D.model.label : "Vibrational frequencies of " + M.name;
put("spec-caption", V.has_ir
  ? "Each thin line is one normal mode. The curve is their sum, each mode broadened by a Lorentzian of the chosen full width at half maximum. The frequencies are harmonic and not scaled."
  : "Each line is one normal mode. This run has no IR intensities, so all lines have the same height.");
$("modes-summary").textContent = "All " + count(nModes, "mode") + " as a table";
{
  const tb = h("tbody");
  FR.forEach((f, i) => {
    const nt = V.mode_notes[i] || { atoms: [] };
    tb.append(h("tr", { id: "mode-row-" + i },
      h("td", null, h("button", { type: "button", text: String(i + 1), "aria-label": "Show mode " + (i + 1), onclick: () => { select(i); $("viewer").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" }); } })),
      h("td", { class: "n", text: freqText(f, 1) }), h("td", { class: "n", text: V.has_ir ? IT[i].toFixed(2) : "" }),
      h("td", { class: "n", text: V.reduced_masses ? V.reduced_masses[i].toFixed(3) : "" }),
      h("td", { text: nt.atoms.map(atomLabel).join(", ") + (nt.bond ? "; " + atomLabel(nt.bond[0]) + "–" + atomLabel(nt.bond[1]) + " distance" : "") })));
  });
  $("mode-table").append(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Mode" }), h("th", { class: "n", text: "Wavenumber, " + CM1 }),
    h("th", { class: "n", text: "IR intensity, km/mol" }), h("th", { class: "n", text: "Reduced mass, u" }), h("th", { text: "Moves most" }))), tb));
}
{
  const rows = [];
  const add = (what, value, where) => { if (value !== null && value !== undefined) rows.push([what, value, where]); };
  add("Zero-point energy", V.zero_point_energy === null ? null : V.zero_point_energy.toFixed(6) + " Eh", "out.results.thermochemistry[0].zero_point_energy");
  add("Gibbs energy at " + V.temperature + " K", V.gibbs_energy === null ? null : fx(V.gibbs_energy, 6) + " Eh", "out.results.thermochemistry[0].total.gibbs");
  add("Dipole moment", V.dipole_debye.toFixed(2) + " D", "out.results.dipole_moment (e·bohr)");
  add("Isotropic polarizability", V.polarizability_iso_au === null ? null : V.polarizability_iso_au.toFixed(1) + " a.u.", "out.results.polarizability");
  add("Point group", V.point_group, "vib.point_group");
  add("Largest gradient component", V.max_gradient === null ? null : V.max_gradient.toExponential(1) + " Eh/bohr", "out.results.gradient");
  add("SCF iterations", V.scf_iterations, "out.results.scf_iterations");
  add("Peak memory", V.peak_memory_gib === null ? null : V.peak_memory_gib.toFixed(2) + " GiB", "out.execution.peak_memory_gib");
  add("Grid and auxiliary basis that linus chose", (V.settings.grid || "none") + ", " + (V.settings.aux || "none"), "out.resolved.settings");
  const tb = h("tbody");
  for (const r of rows) tb.append(h("tr", null, h("td", { text: r[0] }), h("td", { class: "n", text: String(r[1]) }), h("td", null, h("code", { text: r[2] }))));
  $("also").append(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Quantity" }), h("th", { class: "n", text: "Value" }), h("th", { text: "Where it is" }))), tb));
  put("also-intro", "The result of that one call holds more than the page draws. `out` and `vib` are the names used in the code further down.");
}

// ---------------------------------------------------------------- the orbitals
if (OR) {
  const G = OR.grid, shown = OR.shown, BOHR = 0.529177;        // 3Dmol.js reads cube files in bohr with this factor
  const ost = { k: Math.max(0, shown.findIndex((o) => o.index === OR.homo)), share: 75, state: "own" };
  const electrons = (o) => (o.occupation > 0 ? "occupied by " + count(Math.round(o.occupation), "electron") : "empty");
  // the values on the grid (int16 times a scale), the cube file 3Dmol.js reads, and the sorted densities
  function prepare(o) {
    if (o.vals) return;
    const raw = atob(o.values_b64_int16), n = raw.length / 2, vals = new Float32Array(n), dens = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
      if (v & 0x8000) v -= 0x10000;
      vals[i] = v * o.scale; dens[i] = vals[i] * vals[i];
    }
    dens.sort();
    let total = 0;
    for (let i = 0; i < n; i++) total += dens[i];
    o.vals = vals; o.dens = dens; o.total = total;
    const f6 = (x) => x.toFixed(6), lines = ["linus tour: " + o.name, "orbital values on a grid, bohr",
      N + " " + G.origin_bohr.map(f6).join(" "), G.n[0] + " " + f6(G.spacing_bohr) + " 0 0", G.n[1] + " 0 " + f6(G.spacing_bohr) + " 0", G.n[2] + " 0 0 " + f6(G.spacing_bohr)];
    X0.forEach((q, i) => lines.push("6 0 " + q.map((x) => f6(x / BOHR)).join(" ")));
    const row = G.n[2], parts = new Array(Math.ceil(n / row));
    for (let r = 0; r < parts.length; r++) { let t = ""; for (let i = r * row; i < Math.min(n, (r + 1) * row); i++) t += vals[i].toExponential(3) + " "; parts[r] = t; }
    o.cube = lines.join("\n") + "\n" + parts.join("\n") + "\n";
  }
  // |psi| on the surface that encloses `share` percent of the orbital's density on the grid
  function isoFor(o, share) {
    const want = share / 100 * o.total;
    let acc = 0;
    for (let i = o.dens.length - 1; i >= 0; i--) { acc += o.dens[i]; if (acc >= want) return Math.sqrt(o.dens[i]); }
    return Math.sqrt(o.dens[0]);
  }
  const orbView = addView("orb-viewer", { thin: true, tilt: -58, zoom: 1.3 }, (state) => { ost.state = state; showOrbital(); });
  function showOrbital() {
    const o = shown[ost.k];
    document.querySelectorAll("#orb-buttons button").forEach((b, k) => b.setAttribute("aria-pressed", String(k === ost.k)));
    let text = o.name + ": orbital " + (o.index + 1) + " of " + OR.n_orbitals + (OR.spin ? " (" + OR.spin + " spin)" : "") + ", " + EV(o.energy_ev) + ", " + electrons(o) + ". ";
    if (orbView.r.gl && o.values_b64_int16) {
      prepare(o);
      orbView.r.surfaces(o.cube, isoFor(o, ost.share));
      text += "The surface encloses " + ost.share + "% of the orbital’s density. Blue is where the wave function is positive, red where it is negative.";
      if (Math.abs(o.norm_on_grid - 1) > .05) text += " On this grid the density sums to " + o.norm_on_grid.toFixed(2) + ", not 1: the box or the grid is too coarse for this orbital, and the surface may be cut off.";
      $("orb-note").textContent = HOWTO + " Drawn with 3Dmol.js.";
    } else {
      $("orb-note").textContent = !o.values_b64_int16 ? "This page was written without the orbital values on the grid, so the surfaces are not drawn."
        : ost.state === "own" ? "The surfaces appear when 3Dmol.js has loaded."
        : "The orbital surfaces need 3Dmol.js: " + WHY[ost.state] + ". The energies and the ladder do not need it.";
    }
    $("orb-caption").textContent = text;
    drawLadder();
  }
  shown.forEach((o, k) => $("orb-buttons").append(h("button", { type: "button", text: o.name, "aria-pressed": "false", onclick: () => { ost.k = k; showOrbital(); } })));
  $("orb-share").addEventListener("change", (e) => { ost.share = +e.target.value; showOrbital(); });
  $("orb-share").addEventListener("input", (e) => { $("orb-share-out").textContent = e.target.value + "%"; });
  $("orb-share-out").textContent = ost.share + "%";

  function drawLadder() {
    const host = $("ladder"), W = Math.max(250, Math.floor(host.clientWidth)), H = 360, m = { l: 46, r: 8, t: 14, b: 14 };
    const L = OR.ladder, es = L.map((l) => l.energy_ev), lo = Math.min.apply(null, es), hi = Math.max.apply(null, es), span = (hi - lo) || 1;
    const Y = (e) => m.t + (hi - e) / span * (H - m.t - m.b);
    const x0 = m.l + 14, x1 = x0 + Math.min(92, (W - m.l) * .3), xl = x1 + 26;
    const svg = sv("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": "Orbital energies near the gap, in eV: " + L.map((l) => l.name + " " + l.energy_ev.toFixed(2)).join(", ") });
    svg.append(sv("line", { class: "axis", x1: m.l, x2: m.l, y1: m.t - 6, y2: H - m.b + 6 }));
    const step = niceStep(span / 5);
    for (let e = Math.ceil(lo / step) * step; e <= hi + 1e-9; e += step) {
      svg.append(sv("line", { class: "axis", x1: m.l - 4, x2: m.l, y1: Y(e), y2: Y(e) }), sv("text", { x: m.l - 8, y: Y(e) + 4, "text-anchor": "end", text: fx(e, step < 1 ? 1 : 0) }));
    }
    // labels to the right of the levels, moved apart where levels are close
    const order = L.map((l, i) => i).sort((a, b) => Y(es[a]) - Y(es[b])), ly = {};
    let prev = -1e9;
    for (const i of order) { ly[i] = Math.max(Y(es[i]), prev + 16); prev = ly[i]; }
    let over = prev - (H - 4);
    if (over > 0) for (let k = order.length - 1; k >= 0 && over > 0; k--) { const i = order[k], room = k ? ly[i] - ly[order[k - 1]] - 16 : ly[i] - 10; ly[i] -= over; over -= Math.max(0, Math.min(room, over)); }
    if (OR.gap_ev !== null) {
      const ya = Y(es[L.findIndex((l) => l.index === OR.lumo)]) + 5, yb = Y(es[L.findIndex((l) => l.index === OR.homo)]) - 5, xm = (x0 + x1) / 2;
      if (yb - ya > 26) {
        svg.append(sv("line", { class: "gap", x1: xm, x2: xm, y1: ya, y2: (ya + yb) / 2 - 10 }), sv("line", { class: "gap", x1: xm, x2: xm, y1: (ya + yb) / 2 + 8, y2: yb }),
          sv("path", { class: "gap", fill: "none", d: "M" + (xm - 3.5) + " " + (ya + 5) + "L" + xm + " " + ya + "L" + (xm + 3.5) + " " + (ya + 5) + "M" + (xm - 3.5) + " " + (yb - 5) + "L" + xm + " " + yb + "L" + (xm + 3.5) + " " + (yb - 5) }),
          sv("text", { class: "gaptext", x: xm, y: (ya + yb) / 2 + 4, "text-anchor": "middle", text: OR.gap_ev.toFixed(2) + " eV" }));
      }
    }
    L.forEach((l, i) => {
      const k = shown.findIndex((o) => o.index === l.index), y = Y(l.energy_ev);
      const g = sv("g", { class: (k >= 0 ? "can" : "") + (k === ost.k ? " on" : "") });
      g.append(sv("line", { class: "lvl" + (l.occupation > 0 ? "" : " empty"), x1: x0, x2: x1, y1: y, y2: y }));
      const ne = Math.round(l.occupation);
      for (let j = 0; j < ne; j++) g.append(sv("circle", { class: "el", cx: (x0 + x1) / 2 + (j - (ne - 1) / 2) * 11, cy: y, r: 3.6 }));
      g.append(sv("path", { class: "lead", fill: "none", d: "M" + (x1 + 5) + " " + y + "L" + (xl - 14) + " " + ly[i] + "L" + (xl - 4) + " " + ly[i] }),
        sv("text", { class: "name", x: xl, y: ly[i] + 4, text: l.name }), sv("text", { class: "name", x: W - m.r, y: ly[i] + 4, "text-anchor": "end", text: fx(l.energy_ev, 2) }));
      const hit = sv("rect", { class: "hit", x: x0 - 8, y: Math.min(y, ly[i]) - 8, width: W - x0, height: Math.abs(ly[i] - y) + 16, tabindex: k >= 0 ? "0" : null,
        role: k >= 0 ? "button" : null, "aria-label": k >= 0 ? "Show " + l.name : null });
      const say = (ev) => showTip(ev, EV(l.energy_ev), l.name + " · " + electrons(l) + (k >= 0 ? " · click to draw it" : " · not among the orbitals the page can draw"));
      hit.addEventListener("pointermove", say); hit.addEventListener("pointerleave", hideTip);
      if (k >= 0) {
        hit.addEventListener("click", () => { ost.k = k; showOrbital(); });
        hit.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); ost.k = k; showOrbital(); } });
      }
      g.append(hit);
      svg.append(g);
    });
    host.replaceChildren(svg);
  }
  put("orb-intro", "The same call returned the molecular orbitals: their energies and occupations and, because the keywords asked for it with `\"output\": {\"molden\": \"cartesian\"}`, a Molden file with their coefficients. " +
    "The tour evaluated the " + count(shown.length, "orbital") + " around the HOMO–LUMO gap on a grid of " + G.n.join(" × ") + " points to draw them. Pick one below or on the energy ladder.");
  $("ladder-title").textContent = "Orbital energies near the gap, in eV" + (OR.spin ? " (" + OR.spin + " spin)" : "");
  const ck = OR.checks;
  put("ladder-caption", "Kohn–Sham orbital energies, to scale; each dot is an electron." + (OR.gap_ev !== null ? " The HOMO–LUMO gap is " + OR.gap_ev.toFixed(2) + " eV." : "") +
    " In the result, the energies are `out.results.wavefunction.orbitals.energies_a` and the gap is `out.record[\"homo_lumo_gap\"]`, both in Eh. As a check of the drawing: on the grid, the density of each drawn orbital sums to between " +
    Math.min.apply(null, ck.norms_on_grid).toFixed(3) + " and " + Math.max.apply(null, ck.norms_on_grid).toFixed(3) + " (exactly 1 in the limit of a fine grid)" +
    (ck.homo_lumo_overlap_on_grid !== null ? ", and the overlap of HOMO and LUMO is " + fx(ck.homo_lumo_overlap_on_grid, 4) + " (exactly 0)" : "") + ".");
  orbView.refresh("own");
  let lw = $("ladder").clientWidth;
  const again = () => { const w = $("ladder").clientWidth; if (w !== lw) { lw = w; drawLadder(); } };
  if ("ResizeObserver" in window) new ResizeObserver(again).observe($("ladder")); else addEventListener("resize", again);
} else {
  put("orb-intro", "The orbitals are missing from this run (see the message at the top of the page).");
  $("orb-split").remove();
}

// ---------------------------------------------------------------- where the time went
{
  const total = T.kinds.reduce((a, k) => a + k.seconds, 0) || 1;
  const kinds = T.kinds.filter((k) => k.seconds > 0);
  const IW = T.kinds.find((k) => k.id === "integrals"), IP = (IW && IW.parts) || [];  // the integral work and its parts: J, K, both together, one-electron
  const keysOf = (stage, kind, part) => T.rows.filter((r) => (stage === null || r.stage === stage) && r.kind === kind && (!part || r.part === part)).sort((a, b) => b.seconds - a.seconds);
  const keyText = (rows) => rows.slice(0, 4).map((r) => r.key + " " + sec(r.seconds)).join(", ") + (rows.length > 4 ? ", and " + (rows.length - 4) + " more" : "");
  const partsText = (of) => IP.filter((p) => of(p) > 0).map((p) => p.name + " " + sec(of(p)) + " s").join(", ");
  put("time-intro", "The vibrational analysis took " + sec(T.total) + " s. linus returns the seconds of " + T.n_keys +
    " named phases in `out.execution.timings` ([the documentation lists every key](" + K.timings + ")). Here they are grouped by the kind of work that every SCF program does and, below that, by the stage of the calculation. " +
    "The integral work is one kind in up to four colors: Coulomb (J), exact exchange (K), the time the two share (striped), and one-electron integrals. linus times J and K separately; where one pass makes both, it reports the time as shared, and this page does not split it. " +
    "Time that no named phase covers is shown as not attributed.");
  $("time-title").textContent = sec(T.total) + " s of the vibrational analysis, by kind of work";
  const grow = (seconds) => (1000 * seconds).toFixed(1);  // flex-grow in milliseconds: factors that sum to less than 1 would not fill the bar
  const segment = (cls, seconds, label, strong, rest) => {
    const seg = h("div", { class: "seg " + cls, style: "flex:" + grow(seconds) + " 1 0", tabindex: "0" }, label);
    const say = (ev, at) => (at ? tipAt : showTip)(ev, strong, rest);
    seg.addEventListener("pointermove", (ev) => say(ev, false)); seg.addEventListener("pointerleave", hideTip);
    seg.addEventListener("focus", () => say(seg, true)); seg.addEventListener("blur", hideTip);
    return seg;
  };
  // One bar: a segment per kind of work, and the integral work as a group of segments, one per part.
  // `stage` is one of T.stages, or null for the whole calculation (the tall bar, which carries labels).
  const fillBar = (bar, stage) => {
    for (const k of T.kinds) {
      const v = stage ? stage.kinds[k.id] : k.seconds, where = stage ? stage.label + " · " : "";
      if (!(v > 0)) continue;
      if (k.id === "integrals" && IP.length) {
        const grp = h("div", { class: "grp", style: "flex:" + grow(v) + " 1 0" });
        for (const p of IP) {
          const pv = stage ? (stage.integral_parts || {})[p.id] : p.seconds;
          if (!(pv > 0)) continue;
          const rows = keysOf(stage ? stage.id : null, "integrals", p.id), share = pv / total;
          const label = stage || share < .04 ? null : h("span", { text: p.short + (share >= .09 ? " " + pct(share) : "") });
          grp.append(segment("k-int-" + p.id + (label ? " lab" : ""), pv, label, sec(pv) + " s" + (stage ? "" : " · " + pct(share)),
            where + k.label + ", " + p.label + (rows.length ? ": " + keyText(rows) : "")));
        }
        bar.append(grp);
        continue;
      }
      const rows = k.id === "unattributed" ? [] : keysOf(stage ? stage.id : null, k.id), share = v / total, lab = !stage && share >= .075;
      bar.append(segment("k-" + k.id + (lab ? " lab" : ""), v, lab ? h("span", { text: pct(share) }) : null, sec(v) + " s" + (stage ? "" : " · " + pct(share)),
        where + k.label + (rows.length ? ": " + keyText(rows) : stage ? "" : ": " + k.what)));
    }
  };
  const bar = h("div", { class: "tbar tall", role: "img", "aria-label": "Seconds by kind of work: " +
    kinds.map((k) => k.label + " " + sec(k.seconds) + " s" + (k.parts ? " (" + partsText((p) => p.seconds) + ")" : "")).join("; ") });
  fillBar(bar, null);
  $("kindbar").append(bar);
  // a label that does not fit its segment (a narrow screen) is left out: the legend has the numbers
  const fitLabels = () => { for (const sp of bar.querySelectorAll(".seg.lab > span")) { sp.hidden = false; sp.hidden = sp.parentNode.scrollWidth > sp.parentNode.clientWidth + 1; } };
  fitLabels();
  if ("ResizeObserver" in window) new ResizeObserver(fitLabels).observe(bar); else addEventListener("resize", fitLabels);
  for (const k of T.kinds) {
    if (!(k.seconds > 0) && k.id === "unattributed") continue;
    const item = h("div", { class: "item" }, h("span", { class: "sw k-" + (k.parts ? "int-all" : k.id) }), h("span", { text: k.label }),
      h("span", { class: "v", text: sec(k.seconds) + " s" }), h("span", { class: "p", text: pct(k.seconds / total) }), h("span", { class: "w", text: cap(k.what) + "." }));
    if (k.parts && k.seconds > 0) {  // the colors inside the integral work
      const list = h("div", { class: "parts" });
      for (const p of k.parts) {
        if (!(p.seconds > 0)) continue;
        list.append(h("span", { class: "sw k-int-" + p.id }), h("span", { text: p.label }), h("span", { class: "v", text: sec(p.seconds) + " s" }), h("span", { class: "p", text: pct(p.seconds / total) }));
        if (p.id === "shared") list.append(h("span", { class: "w", text: cap(p.what) + "." }));
      }
      item.append(list);
    }
    $("legend").append(item);
  }
  const smax = Math.max.apply(null, T.stages.map((s) => s.seconds)) || 1;
  for (const s of T.stages) {
    if (!(s.seconds > 0)) continue;
    const b = h("div", { class: "tbar", style: "width:" + Math.max(.6, 100 * s.seconds / smax).toFixed(2) + "%" });
    fillBar(b, s);
    $("stagebars").append(h("div", { class: "stage" }, h("div", { class: "name", text: s.label }), h("div", null, b), h("div", { class: "s", text: sec(s.seconds) + " s" })));
  }
  const f = T.groups, big = kinds.filter((k) => k.id !== "unattributed").sort((a, b) => b.seconds - a.seconds)[0];
  put("time-groups", "In the SCF itself, set-up took " + sec(f.setup) + " s, J " + sec(f.j) + " s, K " + sec(f.k) + " s, " + (f.j_and_k_together >= 0.005 ? "work that J and K share " + sec(f.j_and_k_together) + " s, " : "") + "XC " + sec(f.xc) +
    " s, and linear algebra with SCF control " + sec(f.linear_algebra_and_scf_control) + " s. The derivative work (gradient, Hessian, response" + (V.has_ir ? ", IR intensities" : "") + ") took " +
    sec(f.derivative_work) + " s, and " + sec(f.not_attributed) + " s is not attributed." + (big ? " Over the whole calculation the largest share is " + big.label.toLowerCase().replace("xc", "XC") + " (" + pct(big.seconds / total) + ")." : "") +
    (IW && IW.seconds > 0 ? " The integral work of the whole calculation, " + sec(IW.seconds) + " s, is " + partsText((p) => p.seconds).replace(/, ([^,]+)$/, " and $1") + "." : "") +
    (T.notes.length ? " Note: " + T.notes.join("; ") + "." : ""));
  $("keys-summary").textContent = "All " + T.n_keys + " timing keys and how they were counted";
  const tb = h("tbody"), stageName = {}, kindName = {}, partName = {};
  T.stages.forEach((s) => { stageName[s.id] = s.label; }); T.kinds.forEach((k) => { kindName[k.id] = k.label; }); IP.forEach((p) => { partName[p.id] = p.label; });
  const order = T.stages.map((s) => s.id);
  const rowsSorted = T.rows.slice().sort((a, b) => order.indexOf(a.stage) - order.indexOf(b.stage) || (a.kind === null) - (b.kind === null) || b.seconds - a.seconds);
  for (const r of rowsSorted) {
    tb.append(h("tr", null, h("td", null, h("code", { text: r.key })), h("td", { class: "n", text: r.seconds.toFixed(3) }),
      h("td", null, r.kind ? h("span", { class: "sw k-" + (r.part ? "int-" + r.part : r.kind) }) : null,
        r.kind ? kindName[r.kind] + (r.part ? ": " + partName[r.part] : "") : r.sum_of === "jk" ? "Sum of its J, K and shared parts" + (r.unsplit >= 0.0005 ? " (" + r.unsplit.toFixed(3) + " s not timed apart)" : "")
          : "Sum of its parts; the rest (" + r.unattributed.toFixed(3) + " s) is not attributed"),
      h("td", { text: stageName[r.stage] }), h("td", { text: cap(r.what) })));
  }
  for (const r of T.uncounted.slice().sort((a, b) => b.seconds - a.seconds)) {
    const cell = h("td"); cell.innerHTML = rich(cap(r.why));
    tb.append(h("tr", null, h("td", null, h("code", { text: r.key })), h("td", { class: "n", text: r.seconds.toFixed(3) }), h("td", { text: "Not added" }), h("td"), cell));
  }
  tb.append(h("tr", null, h("td", null, h("code", { text: "total" })), h("td", { class: "n", text: T.total.toFixed(3) }), h("td", { text: "The whole call" }), h("td"), h("td")));
  $("keys-table").append(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Key" }), h("th", { class: "n", text: "Seconds" }), h("th", { text: "Counted as" }), h("th", { text: "Stage" }), h("th", { text: "What it is" }))), tb));
}

// ---------------------------------------------------------------- same bits
if (B) {
  put("bits-intro", "The tour computed the same single-point energy twice, on 1 thread and on " + count(B.threads_n, "thread") +
    ". A float64 has 64 bits, and its hexadecimal form shows every one of them.");
  const bitsOf = (x) => { const v = new DataView(new ArrayBuffer(8)); v.setFloat64(0, x); let s = ""; for (let i = 0; i < 8; i++) s += ("00000000" + v.getUint8(i).toString(2)).slice(-8); return s; };
  const b1 = bitsOf(B.energy_1), bn = bitsOf(B.energy_n), drawBits = (b1 === bn) === B.identical;
  const strip = (b, other) => { const e = h("div", { class: "bits", "aria-hidden": "true" }); for (let i = 0; i < 64; i++) e.append(h("i", { class: (b[i] === "1" ? "one" : "") + (b[i] !== other[i] ? " diff" : "") + (i === 0 || i === 11 ? " gap" : "") })); return e; };
  const row = (who, hex, e, t, b, other) => h("div", { class: "bitrow" }, h("div", { class: "who", text: who }), h("div", { class: "hex", text: hex }), h("div", { class: "t", text: sec(t) + " s" }),
    h("div", { class: "dec", text: fx(e, 12) + " Eh" }), drawBits ? strip(b, other) : null);
  const ok = B.identical;
  const icon = sv("svg", { width: 20, height: 20, viewBox: "0 0 20 20", "aria-hidden": "true" }, sv("circle", { cx: 10, cy: 10, r: 10, fill: ok ? css("--good") : css("--bad") }),
    sv("path", { d: ok ? "M5.5 10.4l3 3 6-6.6" : "M6.5 6.5l7 7M13.5 6.5l-7 7", fill: "none", stroke: "#fff", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }));
  const verdict = h("p", { class: "verdict" }, icon, h("span", { text: ok
    ? "Identical: all 64 bits of the two energies agree." + (B.orbital_energies_identical && B.dipole_identical ? " So do the " + B.n_orbital_energies + " orbital energies and the three components of the dipole moment." : " (The orbital energies or the dipole moment differ in some bit, which the tour did not expect: please report it.)")
    : "Different: the two energies differ by " + B.difference_eh.toExponential(2) + " Eh. linus documents identical bits at any thread count, so this is worth reporting, with linus_tour.json attached." }));
  $("bits-card").append(row("1 thread", B.hex_1, B.energy_1, B.wall_1_s, b1, bn), row(count(B.threads_n, "thread"), B.hex_n, B.energy_n, B.wall_n_s, bn, b1),
    drawBits ? h("div", { class: "bitrow" }, h("div"), h("div", { class: "bitkey", text: "Each row of squares is the 64 bits of the number above it: 1 sign bit, 11 exponent bits, 52 fraction bits. A dark square is a 1." })) : null, verdict);
  put("bits-note", "linus documents this for one build on one C math library: the same input gives the same bits at any thread count, from run to run, and on different x86-64 CPUs. " +
    "The cases in which the last bits can change (another glibc, another build of linus, some memory settings) are listed in the [reproducibility section of the documentation](" + K.reproducibility + ").");
  // The energy at the top of the page is the Hessian run's; these two are energy runs.
  const diff = Math.abs(B.energy_n - V.energy), es = V.energy_settings, hs = V.settings;
  const tol = typeof es.scf_e_tol === "number" && typeof hs.scf_e_tol === "number" && es.scf_e_tol !== hs.scf_e_tol
    ? "the SCF energy threshold `scf.e_tol` is " + es.scf_e_tol.toExponential() + " for an energy and " + hs.scf_e_tol.toExponential() + " for a Hessian" : "";
  if (diff > 1e-9) {
    const other = [es.grid !== hs.grid ? "the grid `" + es.grid + "` against `" + hs.grid + "`" : "", es.aux !== hs.aux ? "the auxiliary basis `" + es.aux + "` against `" + hs.aux + "`" : "", tol].filter(Boolean);
    put("bits-note2", "These single-point energies differ from the energy at the top of the page, which comes from the Hessian run, by " + diff.toExponential(1) + " Eh" +
      (other.length ? ", because the two runs resolved different settings: " + other.join(", ") : "") +
      ". `out.resolved.settings` records what each run used. Energies should be subtracted only between runs with the same settings, as in the solvation energy below.");
  } else {
    put("bits-note2", "These single-point energies and the energy at the top of the page, which comes from the Hessian run, agree to " + (diff > 0 ? diff.toExponential(1) + " Eh" : "the last bit") +
      ": an energy, a gradient and a Hessian use the same grid (`" + hs.grid + "`) and the same auxiliary basis (`" + hs.aux + "`)." +
      (diff > 0 && tol ? " They do not agree to the last bit because " + tol + ". `out.resolved.settings` records what each run used." : ""));
  }
} else {
  put("bits-intro", nThreads === 1
    ? "The tour ran on one thread, so it had no second thread count to compare with. On a machine with more cores it computes the same energy on 1 thread and on N threads and compares the two float64 values bit for bit."
    : "This comparison did not run because one of its two energy calculations failed (see the message at the top of the page).");
  $("bits-card").remove();
}

// ---------------------------------------------------------------- in water
if (S) {
  put("water-intro", "The same energy calculation with the molecule in water, described by the C-PCM implicit solvent model: the molecule sits in a cavity inside a dielectric continuum" +
    (S.eps ? " with a relative permittivity of " + S.eps.toFixed(2) : "") + ".");
  const cell = (cls, text) => h("div", { class: cls, text: text });
  $("water-card").append(h("div", { class: "kv" },
    cell("", "Gas phase"), cell("n", fx(S.gas_energy, 6) + " Eh"), cell("n t", sec(S.gas_wall_s) + " s"),
    cell("", "In water (C-PCM)"), cell("n", fx(S.energy, 6) + " Eh"), cell("n t", sec(S.wall_s) + " s"),
    cell("big", "Difference"), cell("n big", fx(S.delta_kcal_mol, 2) + " kcal/mol"), cell("n t", "")));
  put("water-note", (S.npoints ? "The cavity surface has " + S.npoints + " points" + (S.area_angstrom2 ? " and an area of " + S.area_angstrom2.toFixed(1) + " Å²" : "") + ". " : "") +
    "Both are energy runs with the same settings; the gas-phase one is the energy of the bit comparison above, not the Hessian run's energy at the top of the page. " +
    "The difference is between two electronic energies at the same geometry: the electrostatic response of the solvent. It is not a complete solvation free energy. " +
    "linus also has COSMO, IEF-PCM, SS(V)PE and SMD, which adds the non-electrostatic terms: [solvation in the documentation](" + K.solvation + ").");
} else {
  put("water-intro", "The energy in water (C-PCM implicit solvent) is missing because that step, or the gas-phase energy it is compared with, failed (see the message at the top of the page).");
  $("water-card").remove();
}

// ---------------------------------------------------------------- the code
function showCode(el, text) {
  el.replaceChildren();
  for (const line of text.replace(/\n+$/, "").split("\n")) {
    const k = line.search(/(^|\s)#/);
    if (k < 0) el.append(line + "\n");
    else { el.append(line.slice(0, k)); el.append(h("span", { class: "c", text: line.slice(k) })); el.append("\n"); }
  }
}
showCode($("code-main"), D.code);
put("code-intro", "These are the lines the tour ran for the vibrational analysis. They run as they are in the folder that contains `" + M.xyz_file + "`.");
put("code-more", "The other calculations of the tour are energies with other keywords. These lines continue the ones above:");
showCode($("code-rest"), D.code_more);
$("copy").addEventListener("click", () => {
  const done = () => { $("copy").textContent = "Copied"; setTimeout(() => { $("copy").textContent = "Copy"; }, 1500); };
  const fallback = () => { const r = document.createRange(); r.selectNodeContents($("code-main")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); try { document.execCommand("copy"); done(); } catch (e) { /* the text is selected */ } };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(D.code).then(done, fallback); else fallback();
});

// ---------------------------------------------------------------- what next
{
  const items = [
    "Run the tour on your own molecule: `python linus_tour.py --xyz molecule.xyz`, with `--charge` and `--multiplicity` for ions and radicals. Frequencies mean something only at a geometry that is a minimum at the same level of theory.",
    "Change one thing in the code above: a larger basis set (`def2-tzvp`), another functional (`pbe0`, `wb97x-d3bj`, `r2scan`), a `gradient` instead of a `hessian`, or a solvent.",
    "Optimize a geometry or look for a transition state: the package qcopt drives linus for that (`pip install qcopt`), as described in [the recipes](" + K.optimizations + ").",
  ];
  const g = D.machine.gpus && D.machine.gpus[0];
  if (g) {
    items.push("This machine has an NVIDIA GPU (" + g.name + ", driver " + g.driver + "), and the tour ran on the CPU. linus has a GPU build, the package `afh-linus-cuda13`, which is installed in place of `afh-linus`, not next to it. " +
      "With `\"backend\": \"gpu\"` in the keywords, the J and K builds, the XC integration and the response equations run on the GPU. It needs a driver with CUDA 13 support (580 or newer" +
      (g.driver_major ? "; this one " + (g.driver_major >= 580 ? "qualifies" : "is older") : "") + ") and the CUDA 13 libraries NVRTC, cuBLAS and cuSOLVER at run time" +
      (D.machine.cuda13_runtime_found === null ? "" : D.machine.cuda13_runtime_found ? " (NVRTC 13 was found on this machine)" : " (NVRTC 13 was not found on this machine's library path)") +
      ", and its first run of each kind compiles its kernels. The tour does not install it: [GPU documentation](" + K.gpu + ").");
  } else {
    items.push("With an NVIDIA GPU and CUDA 13, the package `afh-linus-cuda13` is linus with a GPU backend: [GPU documentation](" + K.gpu + ").");
  }
  items.push("Read [the recipes](" + K.usage + ") and [the Python guide](" + K.python + ").");
  items.push("If something does not work, or you need a method or a feature, [open an issue](" + K.issues + "); questions go to [the discussions](" + K.discussions + ").");
  items.push("If you need a dataset computed, [tell Atoms for Humanity what would help](" + K.datasets + ").");
  for (const t of items) { const li = h("li"); li.innerHTML = rich(t); $("next-list").append(li); }
  put("limits", "What linus does not do today: restricted open-shell SCF (ROHF; open shells run as UHF or UKS), post-Hartree-Fock methods such as MP2 and coupled cluster, excited states, and periodic systems. The [list of limitations](" + K.limitations + ") says more.");
}

// ---------------------------------------------------------------- footer
{
  const v = D.versions, mc = D.machine;
  const p1 = h("p"), p2 = h("p");
  p1.innerHTML = rich("Written by `linus_tour.py` " + D.tour.version + " on " + D.tour.generated + " with linus " + v.linus + " (" + (v.gpu_build ? "GPU" : "CPU") + " build" +
    (v.numerics_epoch !== null ? ", numerics epoch " + v.numerics_epoch : "") + "), qcdata " + v.qcdata + ", numpy " + v.numpy + " and Python " + v.python + ", on " + mc.os + " " + mc.machine + (mc.libc ? " (" + mc.libc + ")" : "") +
    ", with " + (mc.physical_cores_of_both_kinds ? count(mc.physical_cores_available, "performance core") + " of " + mc.physical_cores_of_both_kinds + " physical cores"
      : count(mc.physical_cores_available, "physical core")) + " available. Command: `" + D.tour.command + "`.");
  p2.innerHTML = rich("linus is open source: [github.com/atomsforhumanity/linus](" + K.repo + ").");
  $("footer").append(p1, p2);
}

// ---------------------------------------------------------------- start
select(st.mode);
setPlay(st.playing);
vibView.refresh("own");
load3Dmol();
requestAnimationFrame((t) => { lastT = t; requestAnimationFrame(tick); });
let lastW = $("spectrum").clientWidth;
const resized = () => { const w = $("spectrum").clientWidth; if (w !== lastW) { lastW = w; drawSpectrum(); } };
if ("ResizeObserver" in window) new ResizeObserver(resized).observe($("spectrum")); else addEventListener("resize", resized);
})();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    sys.exit(main())
