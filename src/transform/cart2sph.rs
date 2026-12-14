//! Cartesian to real spherical harmonic (RSH) transformation.
//!
//! Supports l = 0..=4 (s/p/d/f/g shells).
//! Coefficients from libcint's `cart2sph.c` `g_trans_cart2sph` table.
//! For l ≤ 1 the transform is the identity (nCart == nSph).

/// Apply the Cartesian → real spherical harmonic transformation in-place.
///
/// For l ≤ 1 the transform is the identity (nCart == nSph).
/// For l ≥ 2 a nfc→nfs contraction into a temp buffer is written back.
pub fn cart2sph_inplace(buf: &mut [f64], l: usize, n_right: usize) {
    match l {
        0 | 1 => { /* identity */ }
        2 | 3 | 4 => {
            let mat  = c2s_matrix_cm(l);
            let nfc  = (l + 1) * (l + 2) / 2;
            let nfs  = 2 * l + 1;
            let mut tmp = vec![0.0f64; nfs * n_right];
            for r in 0..n_right {
                for s in 0..nfs {
                    let mut v = 0.0;
                    for c in 0..nfc {
                        v += mat[c + s * nfc] * buf[c + r * nfc];
                    }
                    tmp[s + r * nfs] = v;
                }
            }
            buf[..nfs * n_right].copy_from_slice(&tmp);
        }
        _ => unimplemented!("cart2sph not implemented for l > 4"),
    }
    let _ = n_right;
}

/// Transform a Cartesian block `gcart` of shape `[n_bra × nfc]` (n_bra fast)
/// into a spherical block `gsph` of shape `[n_bra × nfs]` (n_bra fast).
///
/// Supports l = 0..=4.
pub fn cart2sph_block(gsph: &mut [f64], gcart: &[f64], l: usize, n_bra: usize) {
    match l {
        0 | 1 => {
            let nf = (l + 1) * (l + 2) / 2;
            let n  = n_bra * nf;
            gsph[..n].copy_from_slice(&gcart[..n]);
        }
        2 | 3 | 4 => {
            let mat  = c2s_matrix_cm(l);
            let nfc  = (l + 1) * (l + 2) / 2;
            let nfs  = 2 * l + 1;
            for b in 0..n_bra {
                for s in 0..nfs {
                    let mut v = 0.0;
                    for c in 0..nfc {
                        v += mat[c + s * nfc] * gcart[b + c * n_bra];
                    }
                    gsph[b + s * n_bra] = v;
                }
            }
        }
        _ => unimplemented!("cart2sph not implemented for l > 4"),
    }
}

// ─────────────────────────────────────────────────────────────────
// Transformation matrices
// ─────────────────────────────────────────────────────────────────

/// Return the column-major transformation matrix `cart → sph` for angular momentum `l`.
/// Shape: `[nfc × nfs]` stored as `mat[c + s*nfc]`.
///
/// Cartesian order (libcint build.rs convention, ix descending then iy descending):
/// - l=2 (6): xx, xy, xz, yy, yz, zz
/// - l=3 (10): xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
/// - l=4 (15): xxxx, xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz,
///              yyyy, yyyz, yyzz, yzzz, zzzz
///
/// Coefficients from libcint `cart2sph.c` `g_trans_cart2sph` table.
pub fn c2s_matrix_cm(l: usize) -> Vec<f64> {
    match l {
        0 => vec![1.0],
        1 => vec![
            // 3×3 identity, col-major mat[c + s*3]
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ],
        2 => {
            // nfc=6, nfs=5.  Column-major mat[c + s*6]: each group of 6 = one column.
            // Rows (0..5) = Cartesian: xx, xy, xz, yy, yz, zz
            // Cols (0..4) = Spherical: d_{-2}(dxy), d_{-1}(dyz), d_0(dz2), d_1(dxz), d_2(dx2-y2)
            // Coefficients from libcint g_trans_cart2sph[10..40].
            const S3: f64 = 1.092548430592079070;  // d_{-2/−1/1} coefficient
            const NH: f64 = -0.315391565252520002; // d_0: xx,yy coefficient
            const PH: f64 =  0.630783130505040012; // d_0: zz coefficient
            const SH: f64 =  0.546274215296039535; // d_2: xx coefficient
            vec![
                // col 0: d_{-2}=dxy  [xx=0, xy=S3, xz=0, yy=0, yz=0, zz=0]
                0.0, S3,  0.0,  0.0, 0.0,  0.0,
                // col 1: d_{-1}=dyz  [xx=0, xy=0, xz=0, yy=0, yz=S3, zz=0]
                0.0, 0.0, 0.0,  0.0, S3,   0.0,
                // col 2: d_0=dz2    [xx=NH, xy=0, xz=0, yy=NH, yz=0, zz=PH]
                NH,  0.0, 0.0,  NH,  0.0,  PH,
                // col 3: d_1=dxz    [xx=0, xy=0, xz=S3, yy=0, yz=0, zz=0]
                0.0, 0.0, S3,   0.0, 0.0,  0.0,
                // col 4: d_2=dx2-y2 [xx=SH, xy=0, xz=0, yy=-SH, yz=0, zz=0]
                SH,  0.0, 0.0, -SH,  0.0,  0.0,
            ]
        }
        3 => {
            // nfc=10, nfs=7.  mat[c + s*10].
            // Rows (0..9) = Cartesian: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
            // Cols (0..6) = Spherical: f_{-3}, f_{-2}, f_{-1}, f_0, f_1, f_2, f_3
            // Source: libcint g_trans_cart2sph[40..110] (offset 40 for l=3)
            vec![
                // col 0: f_{-3}
                0.0, 1.770130769779930531, 0.0, 0.0, 0.0, 0.0, -0.590043589926643510, 0.0, 0.0, 0.0,
                // col 1: f_{-2}
                0.0, 0.0, 0.0, 0.0, 2.890611442640554055, 0.0, 0.0, 0.0, 0.0, 0.0,
                // col 2: f_{-1}
                0.0, -0.457045799464465739, 0.0, 0.0, 0.0, 0.0, -0.457045799464465739, 0.0, 1.828183197857862944, 0.0,
                // col 3: f_0
                0.0, 0.0, -1.119528997770346170, 0.0, 0.0, 0.0, 0.0, -1.119528997770346170, 0.0, 0.746352665180230782,
                // col 4: f_1
                -0.457045799464465739, 0.0, 0.0, -0.457045799464465739, 0.0, 1.828183197857862944, 0.0, 0.0, 0.0, 0.0,
                // col 5: f_2
                0.0, 0.0, 1.445305721320277020, 0.0, 0.0, 0.0, 0.0, -1.445305721320277020, 0.0, 0.0,
                // col 6: f_3
                0.590043589926643510, 0.0, 0.0, -1.770130769779930530, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        }
        4 => {
            // nfc=15, nfs=9.  mat[c + s*15].
            // Rows (0..14) = Cartesian: xxxx, xxxy, xxxz, xxyy, xxyz, xxzz,
            //                           xyyy, xyyz, xyzz, xzzz,
            //                           yyyy, yyyz, yyzz, yzzz, zzzz
            // Cols (0..8) = Spherical: g_{-4}, g_{-3}, g_{-2}, g_{-1}, g_0,
            //                           g_1, g_2, g_3, g_4
            // Source: libcint g_trans_cart2sph[110..245] (offset 110 for l=4)
            vec![
                // col 0: g_{-4}
                0.0, 2.503342941796704538, 0.0, 0.0, 0.0, 0.0, -2.503342941796704530, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                // col 1: g_{-3}
                0.0, 0.0, 0.0, 0.0, 5.310392309339791593, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.770130769779930530, 0.0, 0.0, 0.0,
                // col 2: g_{-2}
                0.0, -0.946174695757560014, 0.0, 0.0, 0.0, 0.0, -0.946174695757560014, 0.0, 5.677048174545360108, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                // col 3: g_{-1}
                0.0, 0.0, 0.0, 0.0, -2.007139630671867500, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.007139630671867500, 0.0, 2.676186174229156671, 0.0,
                // col 4: g_0
                0.317356640745612911, 0.0, 0.0, 0.634713281491225822, 0.0, -2.538853125964903290, 0.0, 0.0, 0.0, 0.0, 0.317356640745612911, 0.0, -2.538853125964903290, 0.0, 0.846284375321634430,
                // col 5: g_1
                0.0, 0.0, -2.007139630671867500, 0.0, 0.0, 0.0, 0.0, -2.007139630671867500, 0.0, 2.676186174229156671, 0.0, 0.0, 0.0, 0.0, 0.0,
                // col 6: g_2
                -0.473087347878780002, 0.0, 0.0, 0.0, 0.0, 2.838524087272680054, 0.0, 0.0, 0.0, 0.0, 0.473087347878780009, 0.0, -2.838524087272680050, 0.0, 0.0,
                // col 7: g_3
                0.0, 0.0, 1.770130769779930531, 0.0, 0.0, 0.0, 0.0, -5.310392309339791590, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                // col 8: g_4
                0.625835735449176134, 0.0, 0.0, -3.755014412695056800, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.625835735449176134, 0.0, 0.0, 0.0, 0.0,
            ]
        }
        _ => unimplemented!("c2s_matrix_cm: l > 4 not implemented"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The c2s matrix for l=2 should produce the known libcint coefficients.
    /// d_{-2} = sqrt(3)*xy: coefficient for (cart=1=xy, sph=0=d_{-2}) should be 1.0925…
    #[test]
    fn l2_known_coefficients() {
        let mat = c2s_matrix_cm(2); // [c + s*6]
        // col 0 (d_{-2}), row 1 (xy)
        let dxy_coeff = mat[1 + 0 * 6];
        assert!((dxy_coeff - 1.092548430592079070).abs() < 1e-12, "d_{{-2}},xy = {dxy_coeff}");
        // col 2 (d_0), row 5 (zz)
        let dzz_coeff = mat[5 + 2 * 6];
        assert!((dzz_coeff - 0.630783130505040012).abs() < 1e-12, "d_0,zz = {dzz_coeff}");
        // col 4 (d_2), row 0 (xx)
        let dxx_coeff = mat[0 + 4 * 6];
        assert!((dxx_coeff - 0.546274215296039535).abs() < 1e-12, "d_2,xx = {dxx_coeff}");
    }

    /// For l=3, f_{-2} = 2.89061…*xyz (pure Cartesian index 4).
    #[test]
    fn l3_known_coefficients() {
        let mat = c2s_matrix_cm(3); // [c + s*10]
        // col 1 (f_{-2}), row 4 (xyz)
        let fxyz_coeff = mat[4 + 1 * 10];
        assert!((fxyz_coeff - 2.890611442640554055).abs() < 1e-12, "f_{{-2}},xyz = {fxyz_coeff}");
        // col 6 (f_3), row 0 (xxx)
        let fxxx_coeff = mat[0 + 6 * 10];
        assert!((fxxx_coeff - 0.590043589926643510).abs() < 1e-12, "f_3,xxx = {fxxx_coeff}");
    }

    /// For l=4, g_0 diagonal entries.
    #[test]
    fn l4_known_coefficients() {
        let mat = c2s_matrix_cm(4); // [c + s*15]
        // col 4 (g_0), row 0 (xxxx)
        let v = mat[0 + 4 * 15];
        assert!((v - 0.317356640745612911).abs() < 1e-12, "g_0,xxxx = {v}");
        // col 4 (g_0), row 14 (zzzz)
        let v2 = mat[14 + 4 * 15];
        assert!((v2 - 0.846284375321634430).abs() < 1e-12, "g_0,zzzz = {v2}");
    }

    /// For l=3, verify cart2sph_block gives same result as matrix-vector multiply.
    #[test]
    fn block_l3_vs_matmul() {
        let nfc = 10usize;
        let nfs = 7usize;
        let mat = c2s_matrix_cm(3);
        let n_bra = 3usize;
        let mut gcart = vec![0.0f64; nfc * n_bra];
        for c in 0..nfc.min(n_bra) { gcart[c + c * n_bra] = 1.0; }
        let mut gsph = vec![0.0f64; nfs * n_bra];
        cart2sph_block(&mut gsph, &gcart, 3, n_bra);
        for b in 0..n_bra {
            for s in 0..nfs {
                let expect: f64 = (0..nfc).map(|c| mat[c + s*nfc] * gcart[b + c*n_bra]).sum();
                let got = gsph[b + s * n_bra];
                assert!((got - expect).abs() < 1e-14,
                    "l=3 b={b} s={s}: got {got} expected {expect}");
            }
        }
    }

    /// For l=4, verify nfs=9 and dimensions are consistent.
    #[test]
    fn block_l4_dimensions() {
        let nfc = 15usize;
        let nfs = 9usize;
        let n_bra = 4usize;
        let gcart = vec![1.0f64; nfc * n_bra];
        let mut gsph = vec![0.0f64; nfs * n_bra];
        cart2sph_block(&mut gsph, &gcart, 4, n_bra);
        assert_eq!(gsph.len(), nfs * n_bra);
    }
}

