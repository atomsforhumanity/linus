"""What a first run meets: one set of defaults for energies, gradients
and Hessians, linus's own grid by default, the thread default, errors that say "not
implemented" with a code, and a record without machine-local paths."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import linus
import numpy as np
import pytest
from helpers import program_input


def run(structure, calctype="energy", **kw):
    """`linus.compute`'s output (a ProgramOutput: with `resolved`)."""
    return linus.compute(program_input(structure, calctype, **kw))


def _settings(frame) -> dict[str, Any]:
    s = frame.resolved.settings
    return {"grid.xc": s["grid"]["xc"], "jk.aux": s["jk"]["aux"], "jk.kind": s["jk"]["kind"]}


def test_one_default_for_every_calctype(water):
    """An energy, a gradient and a Hessian of one molecule resolve the same grid and auxiliary
    basis, from linus's own grid family; the SCF thresholds stay the calctype's (the energy's
    are looser, so that a default energy costs no more than before), and the energies agree to
    far below the thresholds (the energy's error is quadratic in the orbital gradient)."""
    frames = {ct: run(water, ct, method="b3lyp") for ct in ("energy", "gradient", "hessian")}
    settings = {ct: _settings(f) for ct, f in frames.items()}
    assert settings["energy"] == settings["gradient"] == settings["hessian"], settings
    assert settings["energy"] == {"grid.xc": "linus:3", "jk.aux": "def2-universal-jkfit", "jk.kind": "df"}
    tol = {ct: (f.resolved.settings["scf"]["e_tol"], f.resolved.settings["scf"]["g_tol"]) for ct, f in frames.items()}
    assert tol == {"energy": (1e-8, 5e-7), "gradient": (1e-9, 1e-7), "hessian": (1e-9, 1e-9)}
    e = [f.results.energy for f in frames.values()]
    assert max(e) - min(e) < 1e-10, e
    for f in frames.values():
        assert "every calctype" in f.resolved.reasons["grid.xc"] and "every calctype" in f.resolved.reasons["jk.aux"]


@pytest.mark.parametrize("calctype", ["energy", "gradient", "hessian"])
def test_default_grid_is_linus_own(water, calctype):
    """`grid: auto` never resolves to another program's grid; an explicit one is kept."""
    assert run(water, calctype, method="pbe").resolved.settings["grid"]["xc"].startswith("linus:")
    f = run(water, calctype, method="pbe", grid="pyscf:3")
    assert f.resolved.settings["grid"]["xc"] == "pyscf:3"


def _physical_cores(cpus: set[int]) -> int:
    """The distinct (package, core) pairs of `cpus` from sysfs."""
    topo = Path("/sys/devices/system/cpu")
    return len({((topo / f"cpu{c}/topology/physical_package_id").read_text().strip(),
                 (topo / f"cpu{c}/topology/core_id").read_text().strip()) for c in cpus})


def test_threads_default(water):
    """`threads` defaults to auto: the physical cores the process may use, at most 8, reported in
    resolved.settings (its reason names the probe) and execution.threads; a number is exact."""
    assert linus.default_options()["threads"] == "auto"
    f = run(water)
    n = f.resolved.settings["threads"]
    assert 1 <= n <= 8 and f.execution.threads == n
    assert "physical cores" in f.resolved.reasons["threads"]
    f3 = run(water, threads=3)
    assert f3.resolved.settings["threads"] == 3 and f3.execution.threads == 3 and "threads" not in f3.resolved.reasons


@pytest.mark.skipif(not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity")
                    or not Path("/sys/devices/system/cpu/cpu0/topology/core_id").exists(),
                    reason="the affinity mask and sysfs core topology are Linux's")
def test_threads_default_follows_the_affinity_mask(water, cli):
    """Under an affinity mask the default counts its physical cores (SMT siblings once), here
    through the command line pinned to the first two CPUs of this process; and the result is
    bitwise the one-thread result."""
    allowed = sorted(os.sched_getaffinity(0))
    mask = set(allowed[:2])
    req = json.dumps({"structure": {"xyz": "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"},
                      "method": "b3lyp", "basis": "def2-svp", "calctype": "gradient"})

    def cli_run(extra: list[str], cpus: set[int] | None) -> dict[str, Any]:
        p = subprocess.run([str(cli), "--json", *extra], input=req, capture_output=True, text=True,
                           preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout)

    pinned = cli_run([], mask)
    assert pinned["resolved"]["settings"]["threads"] == _physical_cores(mask)
    assert "affinity mask" in pinned["resolved"]["reasons"]["threads"]
    one = cli_run(["--threads", "1"], None)
    auto = cli_run([], None)
    for r in (pinned, auto):
        assert r["energy"] == one["energy"] and r["gradient"] == one["gradient"]


def test_threads_far_above_the_machine_is_an_input_error(water):
    """A thread count far above the CPUs fails as an input error about threads, not memory."""
    with pytest.raises(linus.InputError) as e:
        run(water, threads=100_000)
    assert e.value.code == "out_of_range" and "threads" in str(e.value)
    with pytest.raises(linus.InputError) as e:
        run(water, threads=0)
    assert e.value.code == "out_of_range"


def test_threads_under_a_runner():
    """A runner's calculation without the keyword runs on its grant (at most 8), or on 1 without
    a threads grant: linus's own default never applies under a runner."""
    from linus.session import apply_grant

    class Ctx:
        def __init__(self, threads):
            self.threads, self.memory_gib, self.device_memory_gib, self.gpus = threads, None, None, ()

    assert apply_grant({}, Ctx(None), [])["threads"] == 1
    assert apply_grant({"threads": "auto"}, Ctx(None), [])["threads"] == 1
    assert apply_grant({}, Ctx(4), [])["threads"] == 4
    assert apply_grant({}, Ctx(32), [])["threads"] == 8
    assert apply_grant({"threads": 2}, Ctx(None), [])["threads"] == 2
    assert "threads" not in apply_grant({}, None, [])


@pytest.mark.parametrize("method", ["mp2", "RI-MP2", "ccsd(t)", "dlpno-ccsd(t)", "tddft", "casscf",
                                    "b2plyp-d3bj", "r2scan-3c", "gfn2-xtb"])
def test_unimplemented_methods_say_so(water, method):
    """Well-known methods linus lacks are `unsupported`, `not_implemented`, with the method and
    the feature-request form, not an unknown functional with a did-you-mean."""
    with pytest.raises(linus.UnsupportedError) as e:
        linus.Session(program_input(water, method=method))
    assert e.value.code == "not_implemented" and e.value.kind == "unsupported"
    msg = str(e.value)
    assert "not implemented" in msg and "issues/new/choose" in msg and "Did you mean" not in msg


def test_excited_state_keywords_say_so(water):
    with pytest.raises(linus.UnsupportedError) as e:
        linus.Session(program_input(water, method="b3lyp", tddft={"nroots": 5}))
    assert e.value.code == "not_implemented" and "excited states" in str(e.value)


def test_every_error_has_a_code(water):
    """Errors that had no code: bare d3, an unknown functional, an input error."""
    with pytest.raises(linus.InputError) as e:
        linus.Session(program_input(water, method="b3lyp-d3"))
    assert e.value.code == "ambiguous_value" and "d3bj" in str(e.value)
    with pytest.raises(linus.InputError) as e:
        linus.Session(program_input(water, method="b3lpy"))
    assert e.value.code == "invalid_value" and "linus.available_functionals()" in str(e.value)
    with pytest.raises(linus.InputError) as e:
        linus.Session(program_input(water, basis="def2-nonesuch"))
    assert e.value.code and "linus.available_basis_sets()" in str(e.value)
    with pytest.raises(linus.InputError) as e:
        linus.Session(program_input(water, scf={"max_iters": 3}))
    assert e.value.code == "unknown_key" and "linus.default_options()" in str(e.value)


def _strings(x: Any, path: str = ""):
    """Every string leaf of a JSON tree, with its path (keys included)."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield f"{path}.{k}", str(k)
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(x, str):
        yield path, x


def test_no_machine_paths_in_results(water, monkeypatch, tmp_path):
    """With an unrelated LINUS_* path variable and a path-valued switch of the library set, no
    absolute path appears anywhere in an energy's, a gradient's or a session frame's output; the
    record keeps only the library's switches, a path switch as a digest of what it holds."""
    basis_dir = tmp_path / "basis"
    basis_dir.mkdir()
    (basis_dir / "sto-3g.json").write_bytes(Path(linus.basis_file("sto-3g")).read_bytes())
    monkeypatch.setenv("LINUS_SOMETHING", "/abs/path/of/a/harness")
    monkeypatch.setenv("LINUS_BASIS_DIR", str(basis_dir))
    paths = [str(basis_dir), str(tmp_path), "/abs/path"]
    outs = [linus.compute(program_input(water, "energy", basis="sto-3g")),
            linus.compute(program_input(water, "gradient", basis="sto-3g"))]
    with linus.Session(program_input(water, "gradient", basis="sto-3g")) as s:
        outs.append(s.compute())
    for out in outs:
        tree = json.loads(out.model_dump_json())
        for where, v in _strings(tree):
            assert not any(p in v for p in paths), (where, v)
            assert not (v.startswith("/") and len(v) > 1), (where, v)
        env = out.record["debug_env"]
        assert set(env) == {"LINUS_BASIS_DIR"}, env
        assert env["LINUS_BASIS_DIR"].startswith("sha256:")
        assert out.results.provenance.extras["build"] in ("cpu", "cuda13")


def test_cli_record_keeps_only_the_library_switches(cli, tmp_path):
    req = json.dumps({"structure": {"xyz": "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"},
                      "basis": "sto-3g"})
    env = {**os.environ, "LINUS_IMAGE": "registry.example.internal/linus:1", "LINUS_CLI": "/opt/x/linus",
           "LINUS_ISA": "generic", "LINUS_SCF_TRACE": str(tmp_path / "trace.jsonl")}
    p = subprocess.run([str(cli), "--json"], input=req, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    assert str(tmp_path) not in p.stdout and "registry.example" not in p.stdout and "/opt/x" not in p.stdout
    env_rec = json.loads(p.stdout)["resolved"]["record"]["debug_env"]
    assert env_rec == {"LINUS_ISA": "generic", "LINUS_SCF_TRACE": "set"} | (
        {"LINUS_BASIS_DIR": env_rec["LINUS_BASIS_DIR"]} if "LINUS_BASIS_DIR" in os.environ else {})


def test_energy_matches_hessian_energy(molecules):
    """Caffeine's case of issue 7 in small: a Hessian's energy is the energy run's, to far below
    1e-8 Eh (before, the grid and auxiliary basis differed: 1e-4 Eh on caffeine)."""
    nh3 = molecules("nh3")
    e = run(nh3, "energy", method="b3lyp", dispersion="d3bj").results.energy
    h = run(nh3, "hessian", method="b3lyp", dispersion="d3bj")
    assert abs(h.results.energy - e) < 1e-10
    assert np.isfinite(h.results.hessian).all()
