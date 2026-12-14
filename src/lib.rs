//! libcint-rs: A Rust reimplementation of libcint with C-ABI compatibility.
//!
//! This crate exposes C-compatible integral functions that can be used as a
//! drop-in replacement for libcint by PySCF (via ctypes) for s and p shells.
//!
//! # ABI
//! All functions follow the libcint signature:
//! ```c
//! CACHE_SIZE_T int{1,2}e_*_cart(double *out, int *dims, int *shls,
//!     int *atm, int natm, int *bas, int nbas, double *env,
//!     CINTOpt *opt, double *cache);
//! ```
//! `opt` and `cache` are ignored (pass NULL from Python).

#![allow(non_snake_case)]
#![allow(clippy::missing_safety_doc)]

pub mod types;
pub mod rys;
pub mod recur;
pub mod transform;
pub mod int1e;
pub mod int2e;
pub mod optimizer;

// Re-export commonly used types
pub use types::{AtmSlot, BasSlot, Env, EnvVars};
pub use optimizer::CINTOpt;

// ─────────────────────────────────────────────────────────────────
// Helper: turn opaque opt pointer into Option<&CINTOpt>
// ─────────────────────────────────────────────────────────────────
#[inline]
unsafe fn opt_ref(opt: *const std::ffi::c_void) -> Option<&'static CINTOpt> {
    if opt.is_null() { None } else { Some(&*(opt as *const CINTOpt)) }
}

// ─────────────────────────────────────────────────────────────────
// C-ABI exports
// ─────────────────────────────────────────────────────────────────

/// Overlap integral <i|j> (Cartesian basis).
#[no_mangle]
pub unsafe extern "C" fn int1e_ovlp_cart(
    out:   *mut f64,
    dims:  *const i32,
    shls:  *const i32,
    atm:   *const i32,
    natm:  i32,
    bas:   *const i32,
    nbas:  i32,
    env:   *const f64,
    _opt:  *const std::ffi::c_void,
    _cache: *mut f64,
) -> i32 {
    int1e::int1e_ovlp_cart(out, dims, shls, atm, natm, bas, nbas, env)
}

/// Kinetic energy integral <i|−½∇²|j> (Cartesian basis).
#[no_mangle]
pub unsafe extern "C" fn int1e_kin_cart(
    out:   *mut f64,
    dims:  *const i32,
    shls:  *const i32,
    atm:   *const i32,
    natm:  i32,
    bas:   *const i32,
    nbas:  i32,
    env:   *const f64,
    _opt:  *const std::ffi::c_void,
    _cache: *mut f64,
) -> i32 {
    int1e::int1e_kin_cart(out, dims, shls, atm, natm, bas, nbas, env)
}

/// Nuclear attraction integral <i|V_nuc|j> (Cartesian basis).
#[no_mangle]
pub unsafe extern "C" fn int1e_nuc_cart(
    out:   *mut f64,
    dims:  *const i32,
    shls:  *const i32,
    atm:   *const i32,
    natm:  i32,
    bas:   *const i32,
    nbas:  i32,
    env:   *const f64,
    _opt:  *const std::ffi::c_void,
    _cache: *mut f64,
) -> i32 {
    int1e::int1e_nuc_cart(out, dims, shls, atm, natm, bas, nbas, env)
}

/// Two-electron repulsion integral (ij|kl) in Cartesian basis, with optional CS screening.
#[no_mangle]
pub unsafe extern "C" fn int2e_cart(
    out:   *mut f64,
    dims:  *const i32,
    shls:  *const i32,
    atm:   *const i32,
    natm:  i32,
    bas:   *const i32,
    nbas:  i32,
    env:   *const f64,
    opt:   *const std::ffi::c_void,
    _cache: *mut f64,
) -> i32 {
    int2e::int2e_cart(out, dims, shls, atm, natm, bas, nbas, env, opt_ref(opt))
}

/// Overlap optimizer stub (libcint compat — sets opt to NULL).
#[no_mangle]
pub unsafe extern "C" fn int1e_ovlp_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

/// Nuclear optimizer stub.
#[no_mangle]
pub unsafe extern "C" fn int1e_nuc_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

/// Build Cauchy-Schwarz screening table for the given molecular system.
///
/// Allocates a `CINTOpt` on the heap and stores its pointer at `*opt`.
#[no_mangle]
pub unsafe extern "C" fn int2e_optimizer(
    opt:  *mut *mut CINTOpt,
    atm:  *const i32, natm: i32,
    bas:  *const i32, nbas: i32,
    env:  *const f64,
) {
    if opt.is_null() { return; }
    let new_opt = CINTOpt::build(atm, natm, bas, nbas, env);
    *opt = Box::into_raw(new_opt);
}

/// Free a `CINTOpt` previously allocated by `int2e_optimizer`.
#[no_mangle]
pub unsafe extern "C" fn CINTdel_optimizer(opt: *mut *mut CINTOpt) {
    if opt.is_null() || (*opt).is_null() { return; }
    let _ = Box::from_raw(*opt);
    *opt = std::ptr::null_mut();
}

// ─────────────────────────────────────────────────────────────────
// Cart → spherical transform helpers (supports l = 0..=4)
// ─────────────────────────────────────────────────────────────────

/// Number of spherical functions for angular momentum `l`.
#[inline] fn nsph(l: usize) -> usize { 2 * l + 1 }

/// Transform one contracted leg of a column-major tensor from nfc Cartesian to nfs spherical.
///
/// Layout convention:
///   Input  [n_before, nfc, nci, n_after]  flat = a + n_before*(c + nfc*(ic + nci*b))
///   Output [n_before, nfs, nci, n_after]  flat = a + n_before*(s + nfs*(ic + nci*b))
/// `mat`: [nfc × nfs] column-major, `mat[c + s*nfc]`.
fn c2s_leg(input: &[f64], mat: &[f64],
           nfc: usize, nfs: usize, nci: usize,
           n_before: usize, n_after: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_before * nfs * nci * n_after];
    for b in 0..n_after {
        for ic in 0..nci {
            for s in 0..nfs {
                for c in 0..nfc {
                    let coeff = mat[c + s * nfc];
                    if coeff == 0.0 { continue; }
                    let in_off  = n_before * (c + nfc * (ic + nci * b));
                    let out_off = n_before * (s + nfs * (ic + nci * b));
                    for a in 0..n_before {
                        out[out_off + a] += coeff * input[in_off + a];
                    }
                }
            }
        }
    }
    out
}

/// Apply 2-leg Cartesian→spherical transform and write result into `out`.
/// Cart shape: [nfi_c*nci × nfj_c*ncj]  Sph shape: [nfi_s*nci × nfj_s*ncj].
unsafe fn apply_c2s_1e(out: *mut f64, cart: &[f64],
                        i_l: usize, nci: usize,
                        j_l: usize, ncj: usize) {
    use crate::transform::c2s_matrix_cm;
    use crate::types::ncart;
    let nfi_c = ncart(i_l); let nfj_c = ncart(j_l);
    let nfi_s = nsph(i_l);  let nfj_s = nsph(j_l);

    // Step 1: transform ket (j).  n_before = nfi_c*nci, n_after = 1.
    let s1: Vec<f64> = if j_l <= 1 {
        cart.to_vec()
    } else {
        c2s_leg(cart, &c2s_matrix_cm(j_l), nfj_c, nfj_s, ncj, nfi_c * nci, 1)
    };

    // Step 2: transform bra (i).  n_before = 1, n_after = nfj_s*ncj.
    let s2: Vec<f64> = if i_l <= 1 {
        s1
    } else {
        c2s_leg(&s1, &c2s_matrix_cm(i_l), nfi_c, nfi_s, nci, 1, nfj_s * ncj)
    };

    let n_out = nfi_s * nci * nfj_s * ncj;
    std::slice::from_raw_parts_mut(out, n_out).copy_from_slice(&s2);
}

/// Apply 4-leg Cartesian→spherical transform and write result into `out`.
unsafe fn apply_c2s_2e(out: *mut f64, cart: &[f64],
                        i_l: usize, nci: usize,
                        j_l: usize, ncj: usize,
                        k_l: usize, nck: usize,
                        l_l: usize, ncl: usize) {
    use crate::transform::c2s_matrix_cm;
    use crate::types::ncart;
    let nfi_c=ncart(i_l); let nfj_c=ncart(j_l); let nfk_c=ncart(k_l); let nfl_c=ncart(l_l);
    let nfi_s=nsph(i_l);  let nfj_s=nsph(j_l);  let nfk_s=nsph(k_l);  let nfl_s=nsph(l_l);
    let nj=nfj_c*ncj; let nk=nfk_c*nck; let nl=nfl_c*ncl;

    // leg i: n_before=1, n_after=nj*nk*nl
    let s1 = if i_l<=1 { cart.to_vec() } else {
        c2s_leg(cart,  &c2s_matrix_cm(i_l), nfi_c, nfi_s, nci, 1, nj*nk*nl)
    };
    let si = nfi_s*nci;

    // leg j: n_before=si, n_after=nk*nl
    let s2 = if j_l<=1 { s1 } else {
        c2s_leg(&s1,   &c2s_matrix_cm(j_l), nfj_c, nfj_s, ncj, si, nk*nl)
    };
    let sj = nfj_s*ncj;

    // leg k: n_before=si*sj, n_after=nl
    let s3 = if k_l<=1 { s2 } else {
        c2s_leg(&s2,   &c2s_matrix_cm(k_l), nfk_c, nfk_s, nck, si*sj, nl)
    };
    let sk = nfk_s*nck;

    // leg l: n_before=si*sj*sk, n_after=1
    let s4 = if l_l<=1 { s3 } else {
        c2s_leg(&s3,   &c2s_matrix_cm(l_l), nfl_c, nfl_s, ncl, si*sj*sk, 1)
    };

    let n_out = si * sj * sk * nfl_s * ncl;
    std::slice::from_raw_parts_mut(out, n_out).copy_from_slice(&s4);
}

// ─────────────────────────────────────────────────────────────────
// Spherical-harmonic variants (l = 0..=4 fully supported)
// ─────────────────────────────────────────────────────────────────

/// Overlap integral (spherical basis).  Supports l = 0..=4.
#[no_mangle]
pub unsafe extern "C" fn int1e_ovlp_sph(
    out: *mut f64, dims: *const i32, shls: *const i32,
    atm: *const i32, natm: i32, bas: *const i32, nbas: i32,
    env: *const f64, _opt: *const std::ffi::c_void, _cache: *mut f64,
) -> i32 {
    let s = std::slice::from_raw_parts(shls, 2);
    let bi = BasSlot::from_raw(bas, s[0] as usize);
    let bj = BasSlot::from_raw(bas, s[1] as usize);
    let (i_l, nci) = (bi.ang_of(), bi.nctr_of());
    let (j_l, ncj) = (bj.ang_of(), bj.nctr_of());
    if i_l <= 1 && j_l <= 1 {
        return int1e::int1e_ovlp_cart(out, dims, shls, atm, natm, bas, nbas, env);
    }
    let nfi_c = types::ncart(i_l); let nfj_c = types::ncart(j_l);
    let mut cart = vec![0.0f64; nfi_c * nci * nfj_c * ncj];
    let ok = int1e::int1e_ovlp_cart(cart.as_mut_ptr(), std::ptr::null(), shls, atm, natm, bas, nbas, env);
    if ok == 0 { std::slice::from_raw_parts_mut(out, nsph(i_l)*nci*nsph(j_l)*ncj).fill(0.0); return 0; }
    apply_c2s_1e(out, &cart, i_l, nci, j_l, ncj); 1
}

/// Kinetic energy integral (spherical basis).  Supports l = 0..=4.
#[no_mangle]
pub unsafe extern "C" fn int1e_kin_sph(
    out: *mut f64, dims: *const i32, shls: *const i32,
    atm: *const i32, natm: i32, bas: *const i32, nbas: i32,
    env: *const f64, _opt: *const std::ffi::c_void, _cache: *mut f64,
) -> i32 {
    let s = std::slice::from_raw_parts(shls, 2);
    let bi = BasSlot::from_raw(bas, s[0] as usize);
    let bj = BasSlot::from_raw(bas, s[1] as usize);
    let (i_l, nci) = (bi.ang_of(), bi.nctr_of());
    let (j_l, ncj) = (bj.ang_of(), bj.nctr_of());
    if i_l <= 1 && j_l <= 1 {
        return int1e::int1e_kin_cart(out, dims, shls, atm, natm, bas, nbas, env);
    }
    let nfi_c = types::ncart(i_l); let nfj_c = types::ncart(j_l);
    let mut cart = vec![0.0f64; nfi_c * nci * nfj_c * ncj];
    let ok = int1e::int1e_kin_cart(cart.as_mut_ptr(), std::ptr::null(), shls, atm, natm, bas, nbas, env);
    if ok == 0 { std::slice::from_raw_parts_mut(out, nsph(i_l)*nci*nsph(j_l)*ncj).fill(0.0); return 0; }
    apply_c2s_1e(out, &cart, i_l, nci, j_l, ncj); 1
}

/// Nuclear attraction integral (spherical basis).  Supports l = 0..=4.
#[no_mangle]
pub unsafe extern "C" fn int1e_nuc_sph(
    out: *mut f64, dims: *const i32, shls: *const i32,
    atm: *const i32, natm: i32, bas: *const i32, nbas: i32,
    env: *const f64, _opt: *const std::ffi::c_void, _cache: *mut f64,
) -> i32 {
    let s = std::slice::from_raw_parts(shls, 2);
    let bi = BasSlot::from_raw(bas, s[0] as usize);
    let bj = BasSlot::from_raw(bas, s[1] as usize);
    let (i_l, nci) = (bi.ang_of(), bi.nctr_of());
    let (j_l, ncj) = (bj.ang_of(), bj.nctr_of());
    if i_l <= 1 && j_l <= 1 {
        return int1e::int1e_nuc_cart(out, dims, shls, atm, natm, bas, nbas, env);
    }
    let nfi_c = types::ncart(i_l); let nfj_c = types::ncart(j_l);
    let mut cart = vec![0.0f64; nfi_c * nci * nfj_c * ncj];
    let ok = int1e::int1e_nuc_cart(cart.as_mut_ptr(), std::ptr::null(), shls, atm, natm, bas, nbas, env);
    if ok == 0 { std::slice::from_raw_parts_mut(out, nsph(i_l)*nci*nsph(j_l)*ncj).fill(0.0); return 0; }
    apply_c2s_1e(out, &cart, i_l, nci, j_l, ncj); 1
}

/// ERI (spherical basis), with optional CS screening.  Supports l = 0..=4.
#[no_mangle]
pub unsafe extern "C" fn int2e_sph(
    out: *mut f64, dims: *const i32, shls: *const i32,
    atm: *const i32, natm: i32, bas: *const i32, nbas: i32,
    env: *const f64, opt: *const std::ffi::c_void, _cache: *mut f64,
) -> i32 {
    let s = std::slice::from_raw_parts(shls, 4);
    let bi = BasSlot::from_raw(bas, s[0] as usize);
    let bj = BasSlot::from_raw(bas, s[1] as usize);
    let bk = BasSlot::from_raw(bas, s[2] as usize);
    let bl = BasSlot::from_raw(bas, s[3] as usize);
    let (i_l,nci)=(bi.ang_of(),bi.nctr_of()); let (j_l,ncj)=(bj.ang_of(),bj.nctr_of());
    let (k_l,nck)=(bk.ang_of(),bk.nctr_of()); let (l_l,ncl)=(bl.ang_of(),bl.nctr_of());
    if i_l<=1 && j_l<=1 && k_l<=1 && l_l<=1 {
        return int2e::int2e_cart(out, dims, shls, atm, natm, bas, nbas, env, opt_ref(opt));
    }
    let nfi_c=types::ncart(i_l); let nfj_c=types::ncart(j_l);
    let nfk_c=types::ncart(k_l); let nfl_c=types::ncart(l_l);
    let mut cart = vec![0.0f64; nfi_c*nci * nfj_c*ncj * nfk_c*nck * nfl_c*ncl];
    let ok = int2e::int2e_cart(cart.as_mut_ptr(), std::ptr::null(), shls, atm, natm, bas, nbas, env, opt_ref(opt));
    if ok == 0 {
        let n = nsph(i_l)*nci * nsph(j_l)*ncj * nsph(k_l)*nck * nsph(l_l)*ncl;
        std::slice::from_raw_parts_mut(out, n).fill(0.0); return 0;
    }
    apply_c2s_2e(out, &cart, i_l, nci, j_l, ncj, k_l, nck, l_l, ncl); 1
}

// ─── Optimizer stubs for sph/kin variants ───────────────────────────────────

#[no_mangle]
pub unsafe extern "C" fn int1e_kin_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

#[no_mangle]
pub unsafe extern "C" fn int1e_ovlp_sph_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

#[no_mangle]
pub unsafe extern "C" fn int1e_kin_sph_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

#[no_mangle]
pub unsafe extern "C" fn int1e_nuc_sph_optimizer(
    opt: *mut *mut std::ffi::c_void,
    _atm: *const i32, _natm: i32,
    _bas: *const i32, _nbas: i32,
    _env: *const f64,
) {
    if !opt.is_null() { *opt = std::ptr::null_mut(); }
}

#[no_mangle]
pub unsafe extern "C" fn int2e_sph_optimizer(
    opt:  *mut *mut CINTOpt,
    atm:  *const i32, natm: i32,
    bas:  *const i32, nbas: i32,
    env:  *const f64,
) {
    int2e_optimizer(opt, atm, natm, bas, nbas, env);
}

// ─────────────────────────────────────────────────────────────────
// Batch ERI fill (Phase 2 — rayon parallel)
// ─────────────────────────────────────────────────────────────────

/// Fill the full `nao⁴` ERI tensor in F-order using all CPU cores.
///
/// `out` must be pre-allocated (`nao*nao*nao*nao` f64s) and zeroed.
/// Pass `opt` from `int2e_optimizer` to enable CS screening, or NULL.
#[no_mangle]
pub unsafe extern "C" fn int2e_fill_cart(
    out:  *mut f64,
    atm:  *const i32, natm: i32,
    bas:  *const i32, nbas: i32,
    env:  *const f64,
    opt:  *const CINTOpt,
) {
    int2e::int2e_fill_cart(out, atm, natm, bas, nbas, env, opt)
}
