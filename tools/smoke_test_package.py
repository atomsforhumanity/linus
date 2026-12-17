#!/usr/bin/env python3
"""Smoke test of an installed linus package: a release wheel, or a build from the source
distribution. Run it with the Python of a fresh virtual environment that has the package and
qcdata, outside the source checkout (so that `import linus` finds the installed package):

    python -I tools/smoke_test_package.py

It checks that the package reads only its own basis sets (a release build carries no path of
the machine that built it, crates/linus-ints/build.rs), that the basis sets and the type
information (py.typed, the stub of the compiled module) are inside, that the Hartree-Fock
energy and gradient of water agree with linus 0.1.4's on x86-64 Linux within round-off (other
platforms and instruction sets differ in the last digits), and that on Linux and macOS linus
knows the machine's memory (the limit of an unset `memory_gib`). Exit status 0 if so.
"""

import pathlib
import platform
import sys

import linus
import qcdata

# HF/6-311+G(2d,p) water, the geometry below (bohr): afh-linus 0.1.4, manylinux x86-64
ENERGY = -76.05365737079546
GRADIENT_Z = [0.02371828208426985, -0.011859141042135368, -0.011859141042133592]
GRADIENT_Y_H = 0.011680473444546813


def main() -> int:
    package = pathlib.Path(linus.__file__).resolve().parent
    if package.parent.name != "site-packages":
        print(f"linus imported from {package}, not an installed package", file=sys.stderr)
        return 1
    path = linus.basis_search_path()
    assert path == [package / "basis"], f"basis search path {path}: a build path is compiled in"
    assert "6-311+g(2d,p)" in linus.available_basis_sets(), "the basis sets are missing"
    for f in ("py.typed", "_linus.pyi"):
        assert (package / f).is_file(), f"the type information {f} is missing"

    water = qcdata.Structure(
        symbols=["O", "H", "H"],
        geometry=[[0, 0, 0.2217], [0, 1.4309, -0.8867], [0, -1.4309, -0.8867]],
    )
    model = {"method": "hf", "basis": "6-311+G(2d,p)"}
    energy = linus.compute(
        qcdata.ProgramInput(program="linus", calctype="energy", structure=water, model=model)
    ).results.energy
    out = linus.compute(
        qcdata.ProgramInput(program="linus", calctype="gradient", structure=water, model=model)
    )
    gradient = out.results.gradient
    memory = out.record["memory"]
    if sys.platform in ("linux", "darwin"):
        assert memory["source"] in ("total RAM", "cgroup limit") and memory["limit_gib"] > 1, (
            f"the machine's memory is unknown: {memory!r}"
        )
    assert abs(energy - ENERGY) < 1e-8, f"energy {energy!r}, expected {ENERGY!r}"
    for atom, gz in enumerate(GRADIENT_Z):
        assert abs(gradient[atom][2] - gz) < 1e-7, f"gradient {gradient!r}"
        assert abs(gradient[atom][0]) < 1e-9, f"gradient {gradient!r}"
    assert abs(gradient[1][1] - GRADIENT_Y_H) < 1e-7 and abs(gradient[2][1] + GRADIENT_Y_H) < 1e-7

    print(
        f"linus {linus.__version__} (GPU build: {linus.GPU_BUILD}) on {platform.platform()} "
        f"{platform.machine()}, Python {platform.python_version()}: energy {energy!r}, "
        f"basis sets in {path[0]}, memory {memory['limit_gib'] or 0:.1f} GiB ({memory['source']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
