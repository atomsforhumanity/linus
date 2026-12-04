//! Build script for `linus-ints`: a build from the Python source distribution is a distributed
//! build.
//!
//! [`basis::dev_source_dir`](src/basis.rs) names the source checkout's `data/basis` only in
//! development builds, which leave `LINUS_DIST` unset; release builds set it and so carry no
//! path of the machine that built them. A build from afh-linus's source distribution (`pip
//! install` of the sdist, which maturin writes with `PKG-INFO` beside the workspace's
//! Cargo.toml) has no `data/basis` and runs in a temporary directory: it sets `LINUS_DIST` for
//! this crate, as a release build does, and the package's own basis sets are the only ones.

use std::path::Path;

fn main() {
    // No rerun-if-changed for PKG-INFO: a tree is a source distribution or it is not, and Cargo
    // would rerun the script at every build of a checkout, where the file is missing.
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    if Path::new(&manifest).join("../../PKG-INFO").is_file() {
        println!("cargo:rustc-env=LINUS_DIST=1");
    }
}
