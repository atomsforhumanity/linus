//! Degenerate groups of a spectrum: runs of eigenvalues close enough that two eigensolvers may
//! return their eigenvectors in different bases of the same subspace.
//!
//! An eigensolver returns the eigenvectors of a degenerate eigenvalue in an arbitrary orthonormal
//! basis of their subspace, and two eigensolvers (the CPU's, the device's) return different ones.
//! The SCF's orthonormal basis X = U s^-1/2 is built from the overlap's eigenvectors U, so wherever
//! the overlap has degenerate eigenvalues (a linear molecule, an atom, any point group with
//! degenerate irreps) the device's X and the host's differ by a rotation within each group, and
//! with them the largest element of the orbital gradient X^T (F D S - S D F) X that the SCF's
//! switches compare (N2O r2SCAN/def2-SVP: 1.029e-1 on the CPU, 1.005e-1 on the device at the
//! same density). The device loop detects such groups with [`groups`] and then takes the host's X
//! (linus-gpu's `scf::ScfInput::host_orthogonalizer`).

/// Consecutive eigenvalues (ascending) at most this fraction of the largest apart are one group
/// ([`groups`], chained).
///
/// Exact degeneracies of the overlap computed in double precision lie within ~3e-16 of the
/// largest eigenvalue; the built geometries of the ROBUST sets, symmetric only to their digits,
/// split them anywhere from 1e-14 to 1e-6. Two eigensolvers' vectors (LAPACK syevd against syevr,
/// def2-SVP overlaps of the 1430 ROBUST tier-1 molecules) differ by angles up to 90 degrees below
/// 1e-14, 2.2e-3 rad at gaps of 1e-12 to 1e-11, 1.8e-5 at 1e-10 to 1e-9 and 2.2e-6 at 1e-9 to
/// 1e-8: past this bound a pair the rule leaves apart moves the orbital gradient's elements by
/// about 2e-6 relative between the device's basis and the host's, so a threshold decision on them
/// can differ between the two only within ~2e-6 of the threshold. 461 of the 1430 molecules have
/// such a group (403 at 1e-12, 608 at 1e-6).
pub const GROUP_GAP: f64 = 1e-9;

/// The degenerate groups of the ascending eigenvalues `w`: runs of consecutive eigenvalues whose
/// gaps are at most [`GROUP_GAP`] times the largest |w|, as boundaries `[0, b_1, ..., w.len()]`
/// (group g is `b[g]..b[g + 1]`). None when every group is a single eigenvalue.
pub fn groups(w: &[f64]) -> Option<Vec<usize>> {
    let scale = w.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let tol = GROUP_GAP * scale;
    let mut bounds = vec![0];
    for k in 1..w.len() {
        // a gap above the bound (or NaN) ends a group
        let gap = w[k] - w[k - 1];
        if gap.is_nan() || gap > tol {
            bounds.push(k);
        }
    }
    bounds.push(w.len());
    (bounds.len() <= w.len()).then_some(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_chain_close_eigenvalues() {
        assert_eq!(groups(&[]), None);
        assert_eq!(groups(&[0.5]), None);
        assert_eq!(groups(&[0.1, 0.2, 0.3, 4.0]), None);
        // a pair split at round-off, a triple chained by two gaps below the bound, and a pair split
        // just above it (4.0 x 1e-9 = 4e-9)
        let w = [
            0.1,
            0.2,
            0.2 + 1e-16,
            0.5,
            0.5 + 3e-9,
            0.5 + 6e-9,
            1.0,
            1.0 + 5e-9,
            4.0,
        ];
        assert_eq!(groups(&w), Some(vec![0, 1, 3, 6, 7, 8, 9]));
        // a NaN ends a group on both sides
        assert_eq!(groups(&[1.0, 1.0, f64::NAN, 2.0]), Some(vec![0, 2, 3, 4]));
    }
}
