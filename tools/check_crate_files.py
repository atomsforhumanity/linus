#!/usr/bin/env python3
"""Check that each crate's library and build script compile in only files inside the crate.

afh-linus's source distribution (maturin sdist) packs the workspace's crate directories, not the
rest of the repository, so an `include_str!`, `include_bytes!` or `include!` of a path outside its
crate builds in a checkout and fails from the sdist. A data file kept elsewhere (data/orca/) is
reached through a symlink inside the crate, which the sdist stores as a file. Tests, examples and
benchmarks are not built from the sdist and may read the whole tree.

    python3 tools/check_crate_files.py      # exit status 1 if a path leaves its crate
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?!\(\s*"([^"]+)"')


def library_sources(crate: Path):
    if (crate / "build.rs").is_file():
        yield crate / "build.rs"
    for path in sorted((crate / "src").rglob("*.rs")):
        # src/tests/: the crate's #[cfg(test)] modules, built by cargo test only
        if "tests" not in path.relative_to(crate / "src").parts[:-1]:
            yield path


def main() -> int:
    bad = []
    for crate in sorted(p.parent for p in (ROOT / "crates").glob("*/Cargo.toml")):
        for src in library_sources(crate):
            for n, line in enumerate(src.read_text().splitlines(), 1):
                for rel in INCLUDE.findall(line):
                    # lexical: a symlink inside the crate counts as inside
                    target = Path(os.path.normpath(src.parent / rel))
                    if not target.is_relative_to(crate):
                        bad.append(f"{src.relative_to(ROOT)}:{n}: {rel} is outside {crate.relative_to(ROOT)}")
    for b in bad:
        print(b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
