# linus

linus is an open-source program for Hartree–Fock and Kohn–Sham density functional theory (DFT) calculations on molecules. It computes energies, analytic gradients and analytic Hessians (frequencies, infrared intensities, thermochemistry) on CPUs and NVIDIA GPUs, has a Rust core and a Python interface that reads and writes [qcdata](<https://qcdata.docs.afh.org/>) objects, and is validated against PySCF, Psi4 and ORCA. It is developed at Atoms for Humanity under the MIT licence.

## Install

```
pip install afh-linus             # CPUs: Linux (x86-64, aarch64), macOS (Apple silicon, Intel)
pip install afh-linus-cuda13      # the same with the NVIDIA GPU backend (Linux x86-64, CUDA 13)
```

Install one of the two; both are imported as `linus`. [Python](<https://linus.docs.afh.org/0.1/python/index.md#installing>) lists the platforms, the source build and the command-line program.

## A first calculation

```
import linus
from qcdata import ProgramInput, Structure

water = Structure(
    symbols=["O", "H", "H"],
    geometry=[  # bohr
        [0.0, 0.0, -0.1294],
        [0.0, -1.4941, 1.0274],
        [0.0, 1.4941, 1.0274],
    ],
)
inp = ProgramInput(
    program="linus",
    calctype="gradient",
    structure=water,
    model={"method": "wb97x-d3bj", "basis": "def2-tzvp"},
)
out = linus.compute(inp)

print(f"energy   {out.results.energy:.8f} Eh")
print("gradient (Eh/bohr)")
print(out.results.gradient)
```

```
energy   -76.47159465 Eh
gradient (Eh/bohr)
[[-4.23590997e-15 -2.51825508e-15 -4.02171135e-02]
 [ 1.40195149e-16 -2.80423715e-02  2.01085567e-02]
 [ 8.94506145e-17  2.80423715e-02  2.01085567e-02]]
```

The method and basis set go in `model`, every other setting in `keywords` ([Settings](<https://linus.docs.afh.org/0.1/reference/settings/index.md>)). The result is a qcdata `ProgramOutput`: the results, the settings the calculation resolved and why, and a run record with timings.

## Where to go next

| You want to | Read |
| --- | --- |
| run a common calculation (solvent, frequencies, transition states, a hard SCF, a GPU) | [Recipes](<https://linus.docs.afh.org/0.1/usage/index.md>) |
| use linus from Python: one calculation, sessions for optimizations, many calculations | [Python](<https://linus.docs.afh.org/0.1/python/index.md>) |
| look up a setting, its default and when it applies | [Settings](<https://linus.docs.afh.org/0.1/reference/settings/index.md>) |
| choose a DFT grid | [Grids](<https://linus.docs.afh.org/0.1/grids/index.md>) |
| run on an NVIDIA GPU | [GPU](<https://linus.docs.afh.org/0.1/gpu/index.md>) |
| use the command line or JSON requests | [Command line](<https://linus.docs.afh.org/0.1/cli/index.md>) |
| let an AI assistant use linus | [For AI agents](<https://linus.docs.afh.org/0.1/agents/index.md>) |

## How linus is validated

Every release is checked against the stored results of PySCF 2.15, Psi4 1.11 and ORCA 6.0.0. The validation, its data and the speed comparisons are published on The Stacks: [the program](<https://thestacks.org/publications/linus-electronic-structure-program>), [the validation](<https://thestacks.org/publications/linus-validation>), [speed on CPUs](<https://thestacks.org/publications/linus-cpu-speed>), [speed on GPUs](<https://thestacks.org/publications/linus-gpu-speed>) and [the data](<https://thestacks.org/publications/hf-dft-reference-data-linus-pyscf-psi4-orca>).

## Cite

If you use linus, please cite it together with the methods, functionals, basis sets and libxc you use:

> Colton Hicks. linus: a fast, open source electronic structure program for CPUs and GPUs, written in Rust. The Stacks, 2026. [doi:10.82153/zqeh-s710](<https://doi.org/10.82153/zqeh-s710>)

The source is at [github.com/atomsforhumanity/linus](<https://github.com/atomsforhumanity/linus>); questions, bugs and feature requests go to its [issues](<https://github.com/atomsforhumanity/linus/issues>).
